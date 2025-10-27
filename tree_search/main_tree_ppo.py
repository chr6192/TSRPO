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
    
    # Monkey patch AgentLoopManager to use TreeAgentLoopManager
    # This allows TreeAgentLoop to be registered in Ray worker processes
    import verl.experimental.agent_loop
    from tree_search.tree_rollout_manager import TreeAgentLoopManager
    verl.experimental.agent_loop.AgentLoopManager = TreeAgentLoopManager
    
    # Import and run verl's standard PPO trainer
    from verl.trainer.main_ppo import run_ppo
    run_ppo(config)


if __name__ == "__main__":
    main()

