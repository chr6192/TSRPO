"""
Main Tree PPO Trainer - Custom PPO training with tree search support

This module provides a complete tree search training pipeline without patching.
Uses TreePPOTrainer (inherits RayPPOTrainer) for tree-aware training.

Usage:
    python -m tree_search.main_tree_ppo \
        +tree_search.enabled=true \
        +tree_search.n_branches=3 \
        +tree_search.max_tree_depth=3 \
        [other verl arguments...]
"""

import os
import importlib.util
import ray
from pprint import pprint

import hydra
from omegaconf import DictConfig, OmegaConf

from tree_search import TreeConfigManager


def run_tree_ppo(config: DictConfig):
    """
    Run tree-aware PPO training.
    
    Similar to verl.trainer.main_ppo.run_ppo but uses TreePPOTrainer.
    No patching required - uses inheritance and composition.
    """
    # Initialize Ray if not already initialized
    if not ray.is_initialized():
        from verl.trainer.main_ppo import get_ppo_ray_runtime_env
        
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        
        print(f"[TreePPO] Initializing Ray with kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))
    
    # Create remote TaskRunner for tree PPO
    @ray.remote(num_cpus=1)
    class TreeTaskRunner:
        """Task runner for tree-aware PPO training."""
        
        def run(self, config):
            """Execute tree PPO training workflow."""
            from verl.trainer.main_ppo import get_role_worker_mapping, RayResourcePoolManager
            from verl.utils import hf_tokenizer, hf_processor
            from verl.utils.fs import copy_to_local
            from verl.trainer.ppo.reward import load_reward_manager
            from verl.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler, collate_fn
            from verl.workers import RayWorkerGroup
            
            # Import TreePPOTrainer
            from tree_search.tree_ppo_trainer import TreePPOTrainer
            
            print("[TreeTaskRunner] Starting tree-aware PPO training")
            pprint(OmegaConf.to_container(config, resolve=True))
            
            # Get role worker mapping
            role_worker_mapping = get_role_worker_mapping(config)
            
            # Determine Ray worker group class
            if config.trainer.get("ray_worker_group_cls") == "vllm":
                from verl.workers.shm import RayWorkerGroupWithSHM as ray_worker_group_cls
            else:
                ray_worker_group_cls = RayWorkerGroup
            
            # Copy model to local and load tokenizer/processor
            local_path = copy_to_local(
                config.actor_rollout_ref.model.path,
                use_shm=config.actor_rollout_ref.model.get("use_shm", False)
            )
            
            trust_remote_code = config.data.get("trust_remote_code", False)
            tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
            processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
            
            # Load reward managers
            reward_fn = load_reward_manager(
                config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {})
            )
            val_reward_fn = load_reward_manager(
                config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {})
            )
            
            # Initialize resource pool manager
            resource_pool_manager = RayResourcePoolManager(config)
            
            # Create datasets
            train_dataset = create_rl_dataset(
                config.data.train_files, config.data, tokenizer, processor, is_train=True
            )
            val_dataset = create_rl_dataset(
                config.data.val_files, config.data, tokenizer, processor, is_train=False
            )
            train_sampler = create_rl_sampler(config.data, train_dataset)
            
            # Create TreePPOTrainer (inherits RayPPOTrainer)
            print("[TreeTaskRunner] Creating TreePPOTrainer...")
            trainer = TreePPOTrainer(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                role_worker_mapping=role_worker_mapping,
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                reward_fn=reward_fn,
                val_reward_fn=val_reward_fn,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                collate_fn=collate_fn,
                train_sampler=train_sampler,
            )
            
            # Initialize workers (this will set up TreeAgentLoopManager)
            print("[TreeTaskRunner] Initializing workers...")
            trainer.init_workers()
            
            # Start training
            print("[TreeTaskRunner] Starting training loop...")
            trainer.fit()
            
            print("[TreeTaskRunner] Training completed")
    
    # Create and run task runner
    runner = TreeTaskRunner.remote()
    ray.get(runner.run.remote(config))


@hydra.main(config_path="../verl/verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config: DictConfig):
    """
    Main entry point with tree search configuration initialization.
    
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
    
    # NO PATCHING REQUIRED!
    # TreePPOTrainer.init_workers() will create TreeAgentLoopManager directly
    print("[Tree Search] No patching required - using TreePPOTrainer with inheritance")
    
    # Run tree-aware PPO training
    run_tree_ppo(config)


if __name__ == "__main__":
    main()

