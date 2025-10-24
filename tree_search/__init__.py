"""
Tree Search Rollout for TSRPO

This module provides tree-structured rollout capabilities for RL training,
supporting multi-branch exploration with prefix caching and tree-aware advantages.
"""

from .tree_agent_loop import TreeAgentLoop
from .tree_server_manager import TreeAwareLLMServerManager
# Note: TreeAgentLoopWorker 不导入，因为不能继承 Ray actor
# 使用 monkey patching 或直接使用 TreeAgentLoop
from .tree_advantage import (
    compute_tree_aware_advantage,
    compute_tree_grpo_advantage,
    tree_advantage_stats,
)
from .tree_utils import (
    is_tree_search_batch,
    get_sibling_groups,
    get_tree_depths,
    apply_depth_aware_reward_shaping,
    get_tree_statistics,
)
from .tree_visualization import (
    visualize_tree_structure,
    save_tree_batch_visualization,
    log_tree_statistics,
    create_tree_summary_html,
)
from .retool_tree_dataset import TreeRetoolDataset
from .retool_tree_reward import compute_tree_score

# TreeAgentLoop is registered via @register("tree_agent") decorator
_ = [TreeAgentLoop]


def inject_tree_config_support():
    """
    注入树搜索配置支持，无需修改 verl 代码
    
    通过 monkey patching OmegaConf 的行为，让 MultiTurnConfig 能够接受额外的树搜索字段。
    这个函数应该在训练脚本的最开始调用。
    """
    from omegaconf import OmegaConf
    from verl.workers.config.rollout import MultiTurnConfig
    
    # 保存原始的 to_object 方法
    original_to_object = OmegaConf.to_object
    
    def patched_to_object(cfg, resolve=True, throw_on_missing=False, enum_to_str=False, structured_config_mode=None):
        """
        修补的 to_object 方法，允许 MultiTurnConfig 接受额外字段
        """
        result = original_to_object(cfg, resolve, throw_on_missing, enum_to_str, structured_config_mode)
        
        # 如果结果是 MultiTurnConfig 实例，手动添加树搜索字段
        if isinstance(result, MultiTurnConfig) and OmegaConf.is_config(cfg):
            tree_fields = ['n_branches', 'max_tree_depth', 'tree_mode', 'max_load_threshold', 'sibling_threshold']
            for field in tree_fields:
                if field in cfg and not hasattr(result, field):
                    # 直接设置属性，绕过 frozen 检查
                    object.__setattr__(result, field, cfg[field])
        
        return result
    
    # 替换 OmegaConf.to_object
    OmegaConf.to_object = patched_to_object
    print("✓ Tree config support injected successfully")

__all__ = [
    # Core components
    "TreeAgentLoop",
    "TreeAwareLLMServerManager",
    # Configuration injection
    "inject_tree_config_support",
    # Advantage computation
    "compute_tree_aware_advantage",
    "compute_tree_grpo_advantage",
    "tree_advantage_stats",
    # Utilities
    "is_tree_search_batch",
    "get_sibling_groups",
    "get_tree_depths",
    "apply_depth_aware_reward_shaping",
    "get_tree_statistics",
    # Visualization
    "visualize_tree_structure",
    "save_tree_batch_visualization",
    "log_tree_statistics",
    "create_tree_summary_html",
    # Dataset and reward
    "TreeRetoolDataset",
    "compute_tree_score",
]
