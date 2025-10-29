#!/bin/bash
set -x

# ================= Tree Search Retool DAPO =================
# 基于 tree rollout 的 retool 训练脚本
# 
# 主要变化：
# 1. 使用 tree_agent 而非 tool_agent
# 2. 配置树搜索参数（n_branches, max_tree_depth）
# 3. 使用 tree-aware advantage 计算
# 4. 添加 batch size 管理和深度感知 reward shaping

# ================= Logging 设置 =================
# 控制 verl 日志级别：DEBUG, INFO, WARN, ERROR
export VERL_LOGGING_LEVEL=DEBUG

# ================= data/model/tool =================
CURRENT_DATE=$(date +"%m%d-%H%M")

DATA_ROOT=$(pwd)
HDFS_ROOT="$(dirname ${DATA_ROOT})"

# runtime_env
CONFIG_PATH=$DATA_ROOT/retool
# tool
tool_config_path=$DATA_ROOT/retool/sandbox_fusion_tool_config.yaml

dapo_math_17k=$DATA_ROOT/dataset/BytedTsinghua-SIA/DAPO-Math-17k
aime_2024=$DATA_ROOT/dataset/BytedTsinghua-SIA/AIME_2024

# model_path=$HDFS_ROOT/checkpoint/retool-sft-qwen3-8b/global_step_186/huggingface
model_path=$HDFS_ROOT/models/Qwen3-0.6B

train_files="['$dapo_math_17k']"
test_files="['$aime_2024']"

# swanlab
project_name=retool
experiment_name=qwen3-8b_dapo_tree_$CURRENT_DATE
default_local_dir=$HDFS_ROOT/checkpoint/$project_name/$experiment_name

# ================= algorithm =================
adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

max_turns=8
max_prompt_length=2048
max_response_length=2048
actor_lr=1e-6

# ================= Tree Search 参数 =================
# 树搜索核心参数
n_branches=2                    # 每个节点的分支数（建议 2-4）
max_tree_depth=2               # 树的最大深度（建议 2-3）
tree_mode="full"                # 'full' 或 'best_only'（未实现）

# Tree advantage 参数
tree_advantage_mode="hierarchical_grpo"      # 'grpo' | 'hierarchical_grpo' | 'standard'
tree_temperature=1.0            # 用于 relative mode
tree_prune_ratio=0.5            # 用于 pruned/hybrid mode（未启用）

# Reward shaping 参数
tree_reward_shaping="normalize" # 'normalize' | 'penalty' | 'bonus' | null

# Batch size 管理
# 预期 batch size: train_batch_size * n_branches^max_tree_depth
# 32 * 3^2 = 288 (可控)
train_batch_size=16             # 减小以容纳树展开
ppo_mini_batch_size=4
n_resp_per_prompt=1             # 树搜索本身产生多个样本，无需重复采样
n_resp_per_prompt_val=1

# Tree batch size 限制（使用 + 前缀）
tree_max_batch_size=16         # 最大允许的 batch size

# Visualization
tree_save_visualization=True
tree_visualization_dir=$default_local_dir/tree_viz
tree_viz_max_trees=5
tree_viz_trigger="after_advantage"  # 'after_rollout' | 'after_reward' | 'after_advantage' | 'all'

# SGLang prefix sharing 配置
max_load_threshold=50           # Server 负载阈值
sibling_threshold=2             # 兄弟分配阈值

# ================= performance =================
infer_tp=4 # vllm
train_sp=4 # train
offload=True

actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

GPUS=8
ray start --head --node-ip-address 127.0.0.1 --num-gpus $GPUS

ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env="$CONFIG_PATH/runtime_env.yaml" \
    -- \
    python3 -m tree_search.main_tree_ppo \
    +tree_search.enabled=true \
    +tree_search.n_branches=$n_branches \
    +tree_search.max_tree_depth=$max_tree_depth \
    +tree_search.tree_mode=$tree_mode \
    +tree_search.max_load_threshold=$max_load_threshold \
    +tree_search.sibling_threshold=$sibling_threshold \
    +tree_search.advantage_mode=$tree_advantage_mode \
    +tree_search.temperature=$tree_temperature \
    +tree_search.prune_ratio=$tree_prune_ratio \
    +tree_search.reward_shaping=$tree_reward_shaping \
    +tree_search.max_batch_size=$tree_max_batch_size \
    +tree_search.save_visualization=$tree_save_visualization \
    +tree_search.visualization_dir=$tree_visualization_dir \
    +tree_search.viz_max_trees=$tree_viz_max_trees \
    +tree_search.viz_trigger=$tree_viz_trigger \
    algorithm.adv_estimator=$adv_estimator \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.return_raw_chat=True \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path=tree_search/retool_tree_dataset.py \
    data.custom_cls.name=TreeRetoolDataset \
    custom_reward_function.path=tree_search/retool_tree_reward.py \
    custom_reward_function.name=compute_tree_score \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
    actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    trainer.logger=['console','swanlab'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=True \
    trainer.log_val_generations=20 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.default_local_dir=$default_local_dir \
    trainer.test_freq=10 \
    trainer.total_epochs=1 $@
