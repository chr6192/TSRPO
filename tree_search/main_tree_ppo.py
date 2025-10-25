"""
Main Tree PPO Trainer - Wrapper for verl.trainer.main_ppo with tree search support

This module imports tree_search to enable config patching, then delegates to verl's
standard PPO trainer. The config patching happens automatically on import.

Usage:
    python -m tree_search.main_tree_ppo [standard verl arguments...]
"""

# Import tree_search first to apply config patching
import tree_search  # noqa: F401

# Import and delegate to verl's main_ppo
from verl.trainer.main_ppo import main, hydra_main

# Re-export for direct execution
__all__ = ['main', 'hydra_main']

if __name__ == "__main__":
    hydra_main()

