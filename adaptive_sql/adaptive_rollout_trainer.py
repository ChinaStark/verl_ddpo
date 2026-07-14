# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stage-1 Adaptive Rollout + Online Dynamic Data Filtering trainer for text-to-SQL RL.

This trainer overrides the standard PPO/GRPO rollout stage. Instead of generating a
*fixed* number ``K`` of rollouts per prompt and sending the whole group to GRPO, it:

1. Samples rollouts for each prompt **incrementally** (in micro-chunks), and immediately
   scores every generated SQL by executing it against the DB and comparing with the gold
   result set (via the external reward function passed through
   ``reward.custom_reward_function.path``).

2. Maintains two per-prompt counters ``c`` (#correct) and ``w`` (#wrong) and keeps sampling
   until ``c >= n_correct`` **and** ``w >= n_wrong``. It then keeps exactly
   ``n_correct`` correct + ``n_wrong`` wrong trajectories -> a strictly balanced training
   group of fixed size ``group_size = n_correct + n_wrong`` for GRPO.

3. Caps the per-prompt rollout budget at ``b_max``. When the budget is hit before a balanced
   group is formed, the prompt is routed by online difficulty:
       - too_easy : c >= n_correct but w < n_wrong  -> dropped (no learnable negatives)
       - too_hard : w >= n_wrong but c < n_correct  -> dropped (optionally logged for Stage 2)
       - no_signal: neither side reached target      -> dropped
   Because filtering is per-step and *non-destructive* to the dataset, a prompt filtered as
   "too hard" naturally re-enters sampling in later epochs once the policy improves
   (Recyclable Curriculum).

The reward function itself stays an external ``.py`` file (see ``sql_reward.py``); only the
sampling strategy is implemented here in the trainer source.
"""

import os
import uuid
from collections import defaultdict
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.metric import reduce_metrics
from verl.utils.profiler import marked_timer
from verl.utils.rollout_skip import RolloutSkip


class RayAdaptiveSQLTrainer(RayPPOTrainer):
    """PPO/GRPO trainer with Stage-1 adaptive rollout + online dynamic data filtering."""

    # ------------------------------------------------------------------ #
    # setup helpers
    # ------------------------------------------------------------------ #
    def _adaptive_cfg(self):
        """Return the adaptive-rollout sub-config with defaults."""
        cfg = self.config.algorithm.get("adaptive_rollout", None)
        # Provide sensible defaults so the recipe also works if the block is missing.
        defaults = dict(
            enable=True,
            n_correct=4,
            n_wrong=4,
            b_max=32,
            micro_rollout_n=8,
            correct_threshold=1.0,
            max_num_gen_batches=0,
            stage2_dump_path=None,
        )
        if cfg is None:
            return defaults
        merged = dict(defaults)
        for k in defaults:
            v = cfg.get(k, None)
            if v is not None:
                merged[k] = v
        merged["group_size"] = int(merged["n_correct"]) + int(merged["n_wrong"])
        return merged

    def _load_scoring_fn(self):
        """Load the external reward function used to judge correct/wrong during rollout.

        We reuse the exact same ``reward.custom_reward_function`` py file so the online
        difficulty judgement is consistent with the reward that GRPO optimizes.
        """
        if getattr(self, "_scoring_fn", None) is not None:
            return self._scoring_fn
        fn = get_custom_reward_fn(self.config)
        assert fn is not None, (
            "adaptive_sql requires reward.custom_reward_function.path/name to be set "
            "(the SQL execution reward used both for judging and for GRPO)."
        )
        self._scoring_fn = fn
        return fn

    # ------------------------------------------------------------------ #
    # scoring: decode + execute SQL + compare with gold
    # ------------------------------------------------------------------ #
    def _score_rollouts(self, gen_out: DataProto) -> np.ndarray:
        """Decode responses of ``gen_out`` and score each with the external SQL reward fn.

        Returns a float ``np.ndarray`` of per-trajectory scalar rewards.
        """
        scoring_fn = self._load_scoring_fn()
        tokenizer = self.tokenizer

        prompts = gen_out.batch["prompts"]
        responses = gen_out.batch["responses"]
        attention_mask = gen_out.batch["attention_mask"]
        prompt_len = prompts.shape[-1]

        scores = np.zeros(len(gen_out), dtype=np.float32)
        for i in range(len(gen_out)):
            valid_resp_len = int(attention_mask[i, prompt_len:].sum().item())
            resp_ids = responses[i, :valid_resp_len]
            response_str = tokenizer.decode(resp_ids, skip_special_tokens=True)

            gt = gen_out.non_tensor_batch["reward_model"][i].get("ground_truth", None)
            data_source = gen_out.non_tensor_batch.get("data_source", ["sql"] * len(gen_out))[i]
            extra_info = gen_out.non_tensor_batch.get("extra_info", [{}] * len(gen_out))[i]

            try:
                out = scoring_fn(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=gt,
                    extra_info=extra_info,
                )
            except Exception as e:  # noqa: BLE001 - a bad SQL must not kill the training loop
                print(f"[adaptive_sql] scoring error (treated as wrong): {e}")
                out = 0.0

            scores[i] = float(out["score"]) if isinstance(out, dict) else float(out)
        return scores

    def _attach_meta(self, gen_out: DataProto, gen_in: DataProto) -> DataProto:
        """Make sure the reward-related non-tensor keys survive the rollout call."""
        for k in ("data_source", "reward_model", "extra_info", "uid"):
            if k in gen_in.non_tensor_batch and k not in gen_out.non_tensor_batch:
                gen_out.non_tensor_batch[k] = gen_in.non_tensor_batch[k]
        return gen_out

    # ------------------------------------------------------------------ #
    # the core adaptive rollout for a single generation batch of prompts
    # ------------------------------------------------------------------ #
    def _adaptive_rollout_one_gen_batch(self, gen_batch: DataProto, timing_raw: dict):
        """Run per-prompt incremental sampling + online filtering for one gen batch.

        Args:
            gen_batch: DataProto of *distinct* prompts (one row per prompt). Must carry the
                reward non-tensor keys (uid/reward_model/data_source/extra_info).

        Returns:
            (batch, scores, stats):
                batch  : DataProto of the kept, balanced groups (group_size rows per kept
                         prompt), or None if nothing was kept.
                scores : list[float] aligned with ``batch`` rows (the cached SQL rewards).
                stats  : dict of counters for logging.
        """
        acfg = self._adaptive_cfg()
        n_correct = int(acfg["n_correct"])
        n_wrong = int(acfg["n_wrong"])
        b_max = int(acfg["b_max"])
        micro_n = int(acfg["micro_rollout_n"])
        thr = float(acfg["correct_threshold"])

        n_prompts = len(gen_batch)
        # per-prompt collected trajectories (each a size-1 DataProto) and their scores
        correct_rows = [[] for _ in range(n_prompts)]
        correct_scores = [[] for _ in range(n_prompts)]
        wrong_rows = [[] for _ in range(n_prompts)]
        wrong_scores = [[] for _ in range(n_prompts)]
        num_gen = [0 for _ in range(n_prompts)]
        status = ["active" for _ in range(n_prompts)]  # active/done/too_easy/too_hard/no_signal

        active = list(range(n_prompts))
        round_idx = 0
        while active:
            round_idx += 1
            # ---- build the round input: each active prompt repeated micro_n times ----
            round_in = gen_batch.select_idxs(active)
            round_in = round_in.repeat(repeat_times=micro_n, interleave=True)
            round_in.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            round_in.meta_info["global_steps"] = self.global_steps

            # ---- generate ----
            with marked_timer("gen", timing_raw, "red"):
                round_out = self.async_rollout_manager.generate_sequences(round_in)
                round_out.meta_info.pop("timing", None)
            round_out = self._attach_meta(round_out, round_in)

            # ---- score every generated SQL immediately (execute + compare gold) ----
            with marked_timer("adaptive_score", timing_raw, "yellow"):
                round_scores = self._score_rollouts(round_out)

            # ---- fan the micro_n results back to their prompts, update c/w ----
            new_active = []
            for a_pos, p_idx in enumerate(active):
                base = a_pos * micro_n
                for j in range(micro_n):
                    row = round_out.slice(base + j, base + j + 1)
                    sc = float(round_scores[base + j])
                    if sc >= thr:
                        correct_rows[p_idx].append(row)
                        correct_scores[p_idx].append(sc)
                    else:
                        wrong_rows[p_idx].append(row)
                        wrong_scores[p_idx].append(sc)
                num_gen[p_idx] += micro_n

                c = len(correct_rows[p_idx])
                w = len(wrong_rows[p_idx])

                # ---- dynamic stopping / online difficulty routing ----
                if c >= n_correct and w >= n_wrong:
                    status[p_idx] = "done"
                elif num_gen[p_idx] >= b_max:
                    if c >= n_correct and w < n_wrong:
                        status[p_idx] = "too_easy"
                    elif w >= n_wrong and c < n_correct:
                        status[p_idx] = "too_hard"
                    else:
                        status[p_idx] = "no_signal"
                else:
                    # still learnable and within budget -> keep sampling
                    new_active.append(p_idx)
            active = new_active

        # ---- assemble kept balanced groups ----
        kept_group_rows = []
        kept_scores = []
        n_done = 0
        for p_idx in range(n_prompts):
            if status[p_idx] != "done":
                continue
            n_done += 1
            # keep exactly n_correct + n_wrong (first-come; already scored)
            for r, s in zip(correct_rows[p_idx][:n_correct], correct_scores[p_idx][:n_correct], strict=True):
                kept_group_rows.append(r)
                kept_scores.append(s)
            for r, s in zip(wrong_rows[p_idx][:n_wrong], wrong_scores[p_idx][:n_wrong], strict=True):
                kept_group_rows.append(r)
                kept_scores.append(s)

        # ---- optionally dump too-hard prompts for Stage-2 hard-sample mining ----
        stage2_path = acfg.get("stage2_dump_path", None)
        if stage2_path:
            self._dump_stage2(gen_batch, status, stage2_path)

        stats = {
            "adaptive/num_prompts": n_prompts,
            "adaptive/num_kept": n_done,
            "adaptive/num_too_easy": sum(1 for s in status if s == "too_easy"),
            "adaptive/num_too_hard": sum(1 for s in status if s == "too_hard"),
            "adaptive/num_no_signal": sum(1 for s in status if s == "no_signal"),
            "adaptive/avg_rollouts_per_prompt": float(np.mean(num_gen)) if num_gen else 0.0,
            "adaptive/max_rollouts_per_prompt": int(np.max(num_gen)) if num_gen else 0,
        }

        if not kept_group_rows:
            return None, [], stats

        batch = DataProto.concat(kept_group_rows)
        return batch, kept_scores, stats

    def _dump_stage2(self, gen_batch: DataProto, status: list, path: str):
        """Append prompts routed as 'too_hard' to a jsonl file for Stage-2 attack."""
        import json

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for i, st in enumerate(status):
                if st != "too_hard":
                    continue
                rec = {
                    "uid": str(gen_batch.non_tensor_batch["uid"][i]),
                    "global_steps": self.global_steps,
                    "ground_truth": gen_batch.non_tensor_batch["reward_model"][i].get("ground_truth", None),
                    "extra_info": gen_batch.non_tensor_batch.get("extra_info", [{}] * len(gen_batch))[i],
                }
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def _set_cached_token_level_scores(self, batch: DataProto, scores: list):
        """Write the cached per-trajectory SQL reward into a token-level score tensor.

        This avoids re-executing every SQL a second time in the reward stage. The scalar
        reward is placed on the last valid response token (outcome reward), matching the
        NaiveRewardManager convention that GRPO consumes.
        """
        prompt_len = batch.batch["prompts"].shape[-1]
        reward_tensor = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
        attention_mask = batch.batch["attention_mask"]
        for i, sc in enumerate(scores):
            valid_resp_len = int(attention_mask[i, prompt_len:].sum().item())
            if valid_resp_len > 0:
                reward_tensor[i, valid_resp_len - 1] = float(sc)
        batch.batch["token_level_scores"] = reward_tensor
        # seq-level reward for logging / GRPO metric compatibility
        batch.non_tensor_batch["seq_reward"] = reward_tensor.sum(dim=-1).numpy()
        return batch

    # ------------------------------------------------------------------ #
    # KL / ref logprob helper (same as DAPO recipe)
    # ------------------------------------------------------------------ #
    def _compute_logprob_related(self, batch: DataProto, metrics: dict, timing_raw: dict):
        from verl.trainer.ppo.core_algos import agg_loss

        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)

        with marked_timer("old_log_prob", timing_raw, "blue"):
            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
            entropys = old_log_prob.batch["entropys"]
            response_masks = batch.batch["response_mask"]
            actor_config = self.config.actor_rollout_ref.actor
            entropy_agg = agg_loss(
                loss_mat=entropys,
                loss_mask=response_masks,
                loss_agg_mode=actor_config.loss_agg_mode,
                loss_scale_factor=actor_config.loss_scale_factor,
            )
            metrics.update(
                {
                    "actor/entropy": entropy_agg.detach().item(),
                    "perf/mfu/actor_infer": old_log_prob_mfu,
                }
            )
            old_log_prob.batch.pop("entropys")
            batch = batch.union(old_log_prob)

        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, "olive"):
                ref_log_prob = self._compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)
        return batch

    # ------------------------------------------------------------------ #
    # main training loop
    # ------------------------------------------------------------------ #
    def fit(self):
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0
        self.max_steps_duration = 0

        self._load_checkpoint()
        self.checkpoint_manager.update_weights()

        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        acfg = self._adaptive_cfg()
        group_size = int(acfg["group_size"])
        max_num_gen_batches = int(acfg["max_num_gen_batches"])

        timing_raw = defaultdict(float)
        batch = None
        cached_scores: list = []
        num_prompt_in_batch = 0
        num_gen_batches = 0
        agg_stats = defaultdict(float)
        current_epoch = self.global_steps // len(self.train_dataloader)

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                new_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                )
                num_gen_batches += 1
                gen_batch = self._get_gen_batch(new_batch)

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # ===== Stage-1 adaptive rollout + online dynamic filtering =====
                    kept_batch, kept_scores, stats = self._adaptive_rollout_one_gen_batch(gen_batch, timing_raw)
                    for k, v in stats.items():
                        agg_stats[k] += v

                    if kept_batch is not None:
                        num_prompt_in_batch += stats["adaptive/num_kept"]
                        if batch is None:
                            batch = kept_batch
                            cached_scores = list(kept_scores)
                        else:
                            batch = DataProto.concat([batch, kept_batch])
                            cached_scores = cached_scores + list(kept_scores)

                    prompt_bsz = self.config.data.train_batch_size
                    if num_prompt_in_batch < prompt_bsz:
                        print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                        if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                            print(f"{num_gen_batches=}. Keep generating more prompts...")
                            self.gen_steps += 1
                            continue
                        else:
                            raise ValueError(
                                f"{num_gen_batches=} >= {max_num_gen_batches=}. Could not collect enough "
                                "learnable prompts. Consider raising b_max, lowering train_batch_size, "
                                "or checking data difficulty. Set max_num_gen_batches=0 for endless trials."
                            )

                    # ---- trim to exactly train_batch_size prompts (group-aligned) ----
                    traj_bsz = prompt_bsz * group_size
                    batch = batch[:traj_bsz]
                    cached_scores = cached_scores[:traj_bsz]

                    self.checkpoint_manager.sleep_replicas()

                    # ---- attach cached SQL reward (avoid re-executing every SQL) ----
                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    batch = self._set_cached_token_level_scores(batch, cached_scores)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # ---- old/ref log prob ----
                    batch = self._compute_logprob_related(batch, metrics, timing_raw)

                    # ---- token_level_rewards (+ optional KL in reward) ----
                    if self.config.algorithm.use_kl_in_reward:
                        batch, kl_metrics = apply_kl_penalty(
                            batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                        )
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # ---- values (only if critic; GRPO has none) ----
                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    # ---- advantage (GRPO groups by uid; each group is a balanced 4:4) ----
                    with marked_timer("adv", timing_raw, "brown"):
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=group_size,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # ---- critic update ----
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self._update_critic(batch)
                        metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))

                    # ---- actor update ----
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self._update_actor(batch)
                        metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            with marked_timer("save_checkpoint", timing_raw, "green"):
                                self._save_checkpoint()

                        with marked_timer("update_weights", timing_raw, "red"):
                            self.checkpoint_manager.update_weights()

                # ---- validation ----
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, "green"):
                        val_metrics = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                steps_duration = timing_raw.get("step", 0)
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # ---- metrics ----
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics["train/num_gen_batches"] = num_gen_batches
                for k, v in agg_stats.items():
                    metrics[k] = v
                timing_raw = defaultdict(float)

                # reset per-step accumulators
                batch = None
                cached_scores = []
                num_prompt_in_batch = 0
                num_gen_batches = 0
                agg_stats = defaultdict(float)

                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
                self.gen_steps += 1

        checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if not os.path.exists(checkpoint_dir):
            timing_raw = defaultdict(float)
            with marked_timer("save_checkpoint", timing_raw, "green"):
                self._save_checkpoint()
            metrics = {f"timing/{k}": v for k, v in timing_raw.items()}
            logger.log(data=metrics, step=self.global_steps)
