"""
Tree Search Rollout for TSRPO

This module provides tree-structured rollout capabilities for RL training,
supporting multi-branch exploration with prefix caching and tree-aware advantages.

IMPORTANT: This module patches verl's omega_conf_to_dataclass on import to support
additional tree search configuration fields without modifying verl source code.
"""

from omegaconf import OmegaConf


# ========== Configuration Patching ==========
def _setup_tree_config_support():
    """
    Patch verl's omega_conf_to_dataclass to support extra tree search fields.
    
    This is more stable than patching Hydra internals, as omega_conf_to_dataclass
    is a public API in verl that's unlikely to change.
    """
    from verl.utils import config as config_module
    
    # Save original function
    _original_omega_conf_to_dataclass = config_module.omega_conf_to_dataclass
    
    def patched_omega_conf_to_dataclass(config, dataclass_type=None):
        """Enhanced omega_conf_to_dataclass that supports extra fields for MultiTurnConfig"""
        
        # Tree search fields that need special handling
        tree_fields = [
            'n_branches',
            'max_tree_depth', 
            'tree_mode',
            'max_load_threshold',
            'sibling_threshold'
        ]
        
        # Recursively clean tree fields from nested configs
        def clean_tree_fields_recursive(cfg):
            """Recursively remove tree fields from config and nested configs"""
            if cfg is None:
                return cfg, {}
            
            # Convert to dict
            if OmegaConf.is_config(cfg):
                cfg_dict = OmegaConf.to_container(cfg, resolve=False)
            elif isinstance(cfg, dict):
                cfg_dict = dict(cfg)
            else:
                return cfg, {}
            
            # Check if this is a MultiTurnConfig
            is_multiturn = "MultiTurnConfig" in str(cfg_dict.get("_target_", ""))
            
            tree_data = {}
            if is_multiturn:
                # Extract tree fields from this level
                for field in tree_fields:
                    if field in cfg_dict:
                        tree_data[field] = cfg_dict.pop(field)
            
            # Recursively process nested configs
            for key, value in list(cfg_dict.items()):
                if isinstance(value, (dict, OmegaConf)):
                    cleaned_value, nested_tree_data = clean_tree_fields_recursive(value)
                    cfg_dict[key] = cleaned_value
                    # Store nested tree data with path
                    if nested_tree_data:
                        tree_data[key] = nested_tree_data
            
            return cfg_dict, tree_data
        
        # Clean the config
        cleaned_dict, tree_data = clean_tree_fields_recursive(config)
        cleaned_config = OmegaConf.create(cleaned_dict) if cleaned_dict else config
        
        # Call original function with cleaned config
        result = _original_omega_conf_to_dataclass(cleaned_config, dataclass_type)
        
        # Restore tree fields
        def restore_tree_fields(obj, data):
            """Recursively restore tree fields to object"""
            for field, value in data.items():
                if isinstance(value, dict) and field in tree_fields:
                    # This is a tree field value
                    object.__setattr__(obj, field, value)
                elif isinstance(value, dict):
                    # This is nested config data
                    if hasattr(obj, field):
                        nested_obj = getattr(obj, field)
                        restore_tree_fields(nested_obj, value)
                else:
                    # Direct tree field
                    object.__setattr__(obj, field, value)
        
        if tree_data:
            restore_tree_fields(result, tree_data)
        
        return result
    
    # Replace the function
    config_module.omega_conf_to_dataclass = patched_omega_conf_to_dataclass


# Apply patching on module import
_setup_tree_config_support()


# ========== Import Components ==========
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


# ========== Public API ==========
__all__ = [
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
