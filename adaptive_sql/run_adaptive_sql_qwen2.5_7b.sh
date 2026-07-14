#!/usr/bin/env bash
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Example launch script for Stage-1 Adaptive Rollout + Online Dynamic Data Filtering
# on a text-to-SQL dataset (Spider/BIRD style), with GRPO.
#
# Prerequisites:
#   * A parquet dataset whose rows contain:
#       - prompt          : chat/messages or prompt tokens (standard verl RL dataset)
#       - data_source     : e.g. "spider"
#       - reward_model    : {"ground_truth": {"db_id": "...", "sql": "<gold sql>"}}
#         (or reward_model.ground_truth can be the gold SQL string, with db_id in extra_info)
#   * The SQLite databases laid out as <DB_ROOT>/<db_id>/<db_id>.sqlite
set -xeuo pipefail

PROJECT_DIR="$(cd "$(dirname -- "$0")/../.."; pwd)"

MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-Coder-7B-Instruct"}
TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/spider/train.parquet"}
VAL_FILE=${VAL_FILE:-"$HOME/data/spider/dev.parquet"}
DB_ROOT=${DB_ROOT:-"$HOME/data/spider/database"}

# adaptive rollout knobs
N_CORRECT=${N_CORRECT:-4}
N_WRONG=${N_WRONG:-4}
B_MAX=${B_MAX:-32}
MICRO_N=${MICRO_N:-8}
GROUP_SIZE=$((N_CORRECT + N_WRONG))

python3 -m adaptive_sql.main_adaptive_sql \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=64 \
    data.gen_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${GROUP_SIZE}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.filter_groups.enable=False \
    algorithm.adaptive_rollout.enable=True \
    algorithm.adaptive_rollout.n_correct="${N_CORRECT}" \
    algorithm.adaptive_rollout.n_wrong="${N_WRONG}" \
    algorithm.adaptive_rollout.b_max="${B_MAX}" \
    algorithm.adaptive_rollout.micro_rollout_n="${MICRO_N}" \
    algorithm.adaptive_rollout.correct_threshold=1.0 \
    algorithm.adaptive_rollout.max_num_gen_batches=0 \
    algorithm.adaptive_rollout.stage2_dump_path="${PROJECT_DIR}/outputs/stage2_hard.jsonl" \
    reward.custom_reward_function.path="adaptive_sql/sql_reward.py" \
    reward.custom_reward_function.name=compute_score \
    reward.custom_reward_function.reward_kwargs.db_root="${DB_ROOT}" \
    reward.custom_reward_function.reward_kwargs.exec_timeout=30.0 \
    trainer.logger='["console"]' \
    trainer.project_name='verl-adaptive-sql' \
    trainer.experiment_name='adaptive_rollout_grpo' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=25 \
    trainer.total_epochs=3 "$@"
