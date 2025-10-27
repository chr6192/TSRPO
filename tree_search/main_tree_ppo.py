"""
Main Tree PPO Trainer - Wrapper for verl.trainer.main_ppo with tree search support

This module initializes the tree search configuration system, then delegates to verl's
standard PPO trainer. Tree search parameters are managed independently through
TreeConfigManager.

Usage:
    python -m tree_search.main_tree_ppo \
        +tree_search.enabled=true \
        +tree_search.n_branches=3 \
        +tree_search.max_tree_depth=3 \
        [other verl arguments...]
"""

import hydra
from omegaconf import DictConfig, OmegaConf

import os
import importlib.util
from tree_search import TreeConfigManager

@hydra.main(config_path="../verl/verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config: DictConfig):
    """
    Main entry point with tree search configuration initialization
    
    Args:
        config: Hydra configuration containing both verl and tree_search configs
    """
    # Initialize tree search configuration if present
    if 'tree_search' in config:
        tree_config_dict = OmegaConf.to_container(config.tree_search, resolve=True)
        TreeConfigManager.initialize(tree_config_dict)
    else:
        TreeConfigManager.initialize()
    
    # Set agent_loop_config_path to register tree_agent
    # This is the official verl way to register custom agent loops
    # Each AgentLoopWorker will load this config on initialization
    
    # Use importlib to get the tree_search package path (works in Ray environment)
    spec = importlib.util.find_spec("tree_search")
    if spec and spec.origin:
        tree_search_dir = os.path.dirname(spec.origin)
        tree_agent_config_path = os.path.join(tree_search_dir, "tree_agent_loop_config.yaml")
    else:
        # Fallback to __file__
        tree_agent_config_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 
            "tree_agent_loop_config.yaml"
        ))
    
    print(f"[Tree Search] Setting agent_loop_config_path to: {tree_agent_config_path}")
    if not os.path.exists(tree_agent_config_path):
        print(f"[Tree Search] WARNING: Config file not found at {tree_agent_config_path}")
    
    config.actor_rollout_ref.rollout.agent.agent_loop_config_path = tree_agent_config_path
    
    # Patch AgentLoopManager to use TreeAgentLoopManager
    # This is NECESSARY to enable:
    # 1. TreeAwareLLMServerManager for intelligent server scheduling
    # 2. Tree output expansion (N trajectories -> N samples)
    import verl.experimental.agent_loop
    from tree_search.tree_rollout_manager import TreeAgentLoopManager
    verl.experimental.agent_loop.AgentLoopManager = TreeAgentLoopManager
    print(f"[Tree Search] Patched AgentLoopManager with TreeAgentLoopManager")
    
    # Import and run verl's standard PPO trainer
    from verl.trainer.main_ppo import run_ppo
    run_ppo(config)


if __name__ == "__main__":
    main()

