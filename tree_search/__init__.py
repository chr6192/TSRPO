"""
Tree Search Rollout for TSRPO

This module provides tree-structured rollout capabilities for RL training,
supporting multi-branch exploration with prefix caching and tree-aware advantages.

Configuration is managed independently through TreeConfigManager, without
modifying verl's configuration system.
"""

# ========== Configuration Management ==========
from .config import (
    TreeSearchConfig,
    TreeConfigManager,
    get_tree_config,
)

# ========== Core Components ==========
from .tree_agent_loop import TreeAgentLoop
from .tree_server_manager import TreeAwareLLMServerManager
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


# ========== Public API ==========
__all__ = [
    # Configuration
    "TreeSearchConfig",
    "TreeConfigManager",
    "get_tree_config",
    # Core components
    "TreeAgentLoop",
    "TreeAwareLLMServerManager",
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
