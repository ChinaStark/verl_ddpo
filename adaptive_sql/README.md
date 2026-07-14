# Stage-1: Adaptive Rollout + Online Dynamic Data Filtering (text-to-SQL, GRPO)

This recipe modifies verl's **rollout / sampling strategy in the trainer source** to implement
Stage-1 adaptive rollout with online dynamic data filtering, while keeping the **reward as an
external `.py` file** (`sql_reward.py`) passed through `reward.custom_reward_function`.

## Motivation

Vanilla text-to-SQL RL fixes `K` rollouts per prompt (e.g. 8 or 16) and feeds the whole group to
GRPO. Two problems:

1. **Wasted compute / vanishing advantage** — if a group is all-correct or all-wrong, the intra-group
   reward variance → 0, the advantage vanishes, and the group produces almost no gradient.
2. **Unstable signal** — the correct/wrong ratio jitters across prompts, so the advantage scale is
   inconsistent.

## Mechanism (what this recipe does)

Per training prompt, we sample **incrementally** and build a strictly balanced group online:

- **Incremental sampling + immediate judging**: generate SQL rollouts a few at a time; every SQL is
  executed against the DB and compared with the gold result set, incrementing counters `c`
  (correct) and `w` (wrong).
- **Dynamic stop**: keep sampling until `c ≥ n_correct` **and** `w ≥ n_wrong`, then keep exactly
  `n_correct` correct + `n_wrong` wrong → a fixed group of size `group_size = n_correct + n_wrong`
  (default **4+4=8**) for GRPO.
- **Budget `b_max`**: cap total rollouts per prompt (default **32**) so no single prompt burns
  unbounded compute.
- **Online difficulty routing** when the budget is hit before the group is filled:
  - **too easy** (`c ≥ n_correct` but `w < n_wrong`) → drop (no learnable negatives).
  - **too hard** (`w ≥ n_wrong` but `c < n_correct`) → drop, optionally logged for Stage-2.
  - **no signal** (neither side reached its target) → drop.
  - **learnable** (still has both some-correct and some-wrong, budget left) → keep sampling.

### Benefits
1. Every GRPO group has a strictly balanced 4:4 ratio → stable advantage scale, controllable signal.
2. All-correct / all-wrong (zero-gradient) groups are automatically skipped; budget concentrates on
   truly learnable prompts.
3. **Recyclable Curriculum**: difficulty is judged online against the *current* policy, and filtering
   is **per-step and non-destructive** to the dataset. A prompt filtered as "too hard" naturally
   re-enters sampling in later epochs once the policy improves — unlike a one-shot offline static
   filter that deletes it forever.

## Files

| File | Role |
|------|------|
| `adaptive_rollout_trainer.py` | **Source-code change**: `RayAdaptiveSQLTrainer` overrides `fit()` with the per-prompt adaptive rollout + online filtering loop and balanced group assembly. |
| `main_adaptive_sql.py` | Entry point (mirrors `main_dapo.py`), wires the custom trainer. |
| `config/adaptive_sql_trainer.yaml` | Config; adds the `algorithm.adaptive_rollout` block. |
| `sql_reward.py` | **External reward `.py`**: text-to-SQL execution accuracy (EX). Used both for online judging and as the GRPO reward. |
| `run_adaptive_sql_qwen2.5_7b.sh` | Example launch script. |

## Key config (`algorithm.adaptive_rollout`)

```yaml
algorithm:
  adv_estimator: grpo
  adaptive_rollout:
    enable: True
    n_correct: 4           # correct rollouts per group
    n_wrong: 4             # wrong rollouts per group
    b_max: 32              # per-prompt rollout budget
    micro_rollout_n: 8     # rollouts per active prompt per round (GPU-efficiency knob; 1 == strict one-by-one)
    correct_threshold: 1.0 # reward >= threshold => correct
    max_num_gen_batches: 0 # keep pulling gen batches until train_batch_size learnable prompts collected
    stage2_dump_path: null # optional jsonl of "too_hard" prompts for Stage-2
```

> Set `actor_rollout_ref.rollout.n == n_correct + n_wrong` (the group size). The adaptive loop builds
> groups of this size and mini-batch scaling uses `rollout.n`.

## Data format

Standard verl RL parquet, with per row:
- `prompt` — the text-to-SQL instruction (chat messages / prompt).
- `data_source` — e.g. `"spider"`.
- `reward_model.ground_truth` — either a dict `{"db_id": "...", "sql": "<gold sql>"}` or the gold SQL
  string (put `db_id` in `extra_info` in that case).

Databases: `<DB_ROOT>/<db_id>/<db_id>.sqlite` (or `<DB_ROOT>/<db_id>.sqlite`, or an explicit
`db_path` in `ground_truth`/`extra_info`). `DB_ROOT` is passed via
`reward.custom_reward_function.reward_kwargs.db_root`.

## Run

```bash
cd verl
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct \
TRAIN_FILE=~/data/spider/train.parquet \
VAL_FILE=~/data/spider/dev.parquet \
DB_ROOT=~/data/spider/database \
bash adaptive_sql/run_adaptive_sql_qwen2.5_7b.sh
```

## Logged metrics
- `adaptive/num_kept`, `adaptive/num_too_easy`, `adaptive/num_too_hard`, `adaptive/num_no_signal`
- `adaptive/avg_rollouts_per_prompt`, `adaptive/max_rollouts_per_prompt`
- `train/num_gen_batches`

## Notes / trade-offs
- `micro_rollout_n` trades faithfulness to strict "one-by-one" sampling for GPU utilization. `=1` is
  literally one-at-a-time; the default `8` batches a round of rollouts per active prompt (much faster
  on vLLM) while preserving the same stop/route decisions.
- SQL rewards computed during rollout are **cached** and reused as GRPO's `token_level_scores`, so
  each SQL is executed only once per rollout (no double execution in a separate reward stage).
- Stage-2 hard-sample attack is out of scope here; enable `stage2_dump_path` to collect the
  too-hard prompts for a later stage.
