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
"""
Tree Trainer Wrapper - 包装标准 trainer 以支持 tree rollout

不修改 verl 原代码，而是通过 wrapper 模式注入 tree-specific 逻辑。
"""
import logging
import os

from omegaconf import DictConfig
import ray

from .tree_worker import TreeAgentLoopWorker
from .tree_advantage import compute_tree_aware_advantage, tree_advantage_stats
from .tree_utils import apply_depth_aware_reward_shaping, is_tree_search_batch
from .tree_visualization import save_tree_batch_visualization, log_tree_statistics

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def create_tree_agent_loop_worker(
    config: DictConfig,
    server_handles: list[ray.actor.ActorHandle],
    rm_executor=None,
) -> TreeAgentLoopWorker:
    """
    创建 TreeAgentLoopWorker 的工厂函数
    
    可以被外部脚本调用来替换标准的 AgentLoopWorker
    """
    return TreeAgentLoopWorker(config, server_handles, rm_executor)


def compute_tree_advantage_wrapper(
    batch,
    adv_estimator: str,
    gamma: float,
    lam: float,
    config: DictConfig = None,
    **kwargs
):
    """
    Advantage 计算包装函数
    
    检测是否是 tree search batch，如果是则使用 tree-aware advantage
    """
    # 检查是否启用 tree advantage
    if config and hasattr(config, 'algorithm'):
        tree_adv_mode = config.algorithm.get('+tree_advantage_mode', None)
        
        if tree_adv_mode and is_tree_search_batch(batch):
            logger.info(f"Using tree-aware advantage with mode: {tree_adv_mode}")
            
            # 应用深度感知的 reward shaping（如果启用）
            reward_shaping_mode = config.algorithm.get('+tree_reward_shaping', None)
            if reward_shaping_mode:
                logger.info(f"Applying depth-aware reward shaping: {reward_shaping_mode}")
                batch = apply_depth_aware_reward_shaping(
                    batch,
                    mode=reward_shaping_mode,
                )
            
            # 计算 tree-aware advantage
            norm_by_std = config.algorithm.get('norm_adv_by_std_in_grpo', True)
            batch = compute_tree_aware_advantage(
                batch,
                gamma=gamma,
                lam=lam,
                mode=tree_adv_mode,
                norm_adv_by_std_in_grpo=norm_by_std,
                temperature=config.algorithm.get('+tree_temperature', 1.0),
                prune_ratio=config.algorithm.get('+tree_prune_ratio', 0.5),
            )
            
            return batch
    
    # 标准 advantage 计算（fallback）
    from verl.trainer.ppo import core_algos
    
    advantages, returns = core_algos.compute_gae_advantage_return(
        token_level_rewards=batch.batch["token_level_rewards"],
        values=batch.batch.get("values", batch.batch["token_level_rewards"]),
        response_mask=batch.batch["response_mask"],
        gamma=gamma,
        lam=lam,
    )
    
    batch.batch["advantages"] = advantages
    batch.batch["returns"] = returns
    
    return batch


def log_tree_metrics_wrapper(
    batch,
    metrics: dict,
    step: int,
    config: DictConfig = None,
):
    """
    记录 tree-specific 指标的包装函数
    
    Args:
        batch: DataProto batch
        metrics: 现有的指标字典（将被更新）
        step: 当前训练步数
        config: 配置
    """
    if not is_tree_search_batch(batch):
        return metrics
    
    # 添加树统计信息
    tree_stats = log_tree_statistics(batch, prefix="train")
    metrics.update(tree_stats)
    
    # 添加 advantage 统计
    adv_stats = tree_advantage_stats(batch)
    metrics.update(adv_stats)
    
    # 保存可视化（如果启用）
    if config and config.get('+tree_save_visualization', False):
        viz_dir = config.get('+tree_visualization_dir', './tree_visualizations')
        save_tree_batch_visualization(
            batch,
            output_dir=viz_dir,
            step=step,
            max_trees=config.get('+tree_viz_max_trees', 5),
        )
    
    return metrics

