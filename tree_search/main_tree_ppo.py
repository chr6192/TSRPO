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
import socket
import importlib.util
import ray
from pprint import pprint

import hydra
from omegaconf import DictConfig, OmegaConf

from tree_search import TreeConfigManager


def run_tree_ppo(config: DictConfig):
    """
    Run tree-aware PPO training.
    
    Uses TreeTaskRunner (independent Ray actor) to:
    1. Copy all worker setup logic from verl.trainer.main_ppo.TaskRunner
    2. Customize the trainer instantiation to use TreePPOTrainer
    
    Note: Cannot inherit from TaskRunner because Ray doesn't support
    inheriting from @ray.remote decorated classes.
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
    
    # Create TreeTaskRunner - independent implementation (not inheriting from actor class)
    # Ray does not support inheriting from @ray.remote decorated classes,
    # so we copy the necessary methods from verl.trainer.main_ppo.TaskRunner
    @ray.remote(num_cpus=1)
    class TreeTaskRunner:
        """Tree-aware task runner that uses TreePPOTrainer.
        
        This class:
        - Copies worker setup methods from verl.trainer.main_ppo.TaskRunner
        - Customizes the trainer instantiation to use TreePPOTrainer
        - Follows verl's design pattern while adding tree search capabilities
        
        Note: Cannot inherit from TaskRunner because it's already a Ray actor class,
        and Ray doesn't support actor class inheritance.
        """
        
        def __init__(self):
            """Initialize the task runner with empty worker and resource mappings."""
            self.role_worker_mapping = {}
            self.mapping = {}
        
        def add_actor_rollout_worker(self, config):
            """Add actor rollout worker based on the actor strategy."""
            from verl.single_controller.ray import RayWorkerGroup

            if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
                from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

                actor_rollout_cls = (
                    AsyncActorRolloutRefWorker
                    if config.actor_rollout_ref.rollout.mode == "async"
                    else ActorRolloutRefWorker
                )
                ray_worker_group_cls = RayWorkerGroup

            elif config.actor_rollout_ref.actor.strategy == "megatron":
                from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

                actor_rollout_cls = (
                    AsyncActorRolloutRefWorker
                    if config.actor_rollout_ref.rollout.mode == "async"
                    else ActorRolloutRefWorker
                )
                ray_worker_group_cls = RayWorkerGroup

            else:
                raise NotImplementedError

            from verl.trainer.ppo.ray_trainer import Role

            self.role_worker_mapping[Role.ActorRollout] = ray.remote(actor_rollout_cls)

            return actor_rollout_cls, ray_worker_group_cls

        def add_critic_worker(self, config):
            """Add critic worker to role mapping."""
            if config.critic.strategy in {"fsdp", "fsdp2"}:
                use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
                if use_legacy_worker_impl in ["auto", "enable"]:
                    from verl.workers.fsdp_workers import CriticWorker
                elif use_legacy_worker_impl == "disable":
                    from verl.workers.roles import CriticWorker

                    print("Using new worker implementation")
                else:
                    raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

            elif config.critic.strategy == "megatron":
                from verl.workers.megatron_workers import CriticWorker

            else:
                raise NotImplementedError

            from verl.trainer.ppo.ray_trainer import Role

            self.role_worker_mapping[Role.Critic] = ray.remote(CriticWorker)

        def init_resource_pool_mgr(self, config):
            """Initialize resource pool manager."""
            from verl.trainer.ppo.ray_trainer import Role

            global_pool_id = "global_pool"
            resource_pool_spec = {
                global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
            }
            # TODO Here you can use the new registration method to support dynamic registration of roles
            if config.reward_model.enable_resource_pool:
                if config.reward_model.n_gpus_per_node <= 0:
                    raise ValueError("config.reward_model.n_gpus_per_node must be greater than 0")
                if config.reward_model.nnodes <= 0:
                    raise ValueError("config.reward_model.nnodes must be greater than 0")

                reward_pool = [config.reward_model.n_gpus_per_node] * config.reward_model.nnodes
                resource_pool_spec["reward_pool"] = reward_pool

            self.mapping[Role.ActorRollout] = global_pool_id
            self.mapping[Role.Critic] = global_pool_id
            from verl.trainer.ppo.ray_trainer import ResourcePoolManager

            resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
            return resource_pool_manager

        def add_reward_model_worker(self, config):
            """Add reward model worker if enabled."""
            from verl.trainer.ppo.ray_trainer import Role

            if config.reward_model.enable:
                use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
                if use_legacy_worker_impl in ["auto", "enable"]:
                    if config.reward_model.strategy in {"fsdp", "fsdp2"}:
                        from verl.workers.fsdp_workers import RewardModelWorker
                    elif config.reward_model.strategy == "megatron":
                        from verl.workers.megatron_workers import RewardModelWorker
                    else:
                        raise NotImplementedError
                elif use_legacy_worker_impl == "disable":
                    from verl.workers.roles import RewardModelWorker

                    print("Using new worker implementation")
                else:
                    raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

                self.role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
                if config.reward_model.enable_resource_pool:
                    self.mapping[Role.RewardModel] = "reward_pool"
                else:
                    self.mapping[Role.RewardModel] = "global_pool"

        def add_ref_policy_worker(self, config, ref_policy_cls):
            """Add reference policy worker if KL loss or KL reward is used."""
            from verl.trainer.ppo.ray_trainer import Role

            if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
                self.role_worker_mapping[Role.RefPolicy] = ray.remote(ref_policy_cls)
                self.mapping[Role.RefPolicy] = "global_pool"
        
        def run(self, config):
            """Execute tree PPO training workflow.
            
            This method follows the same structure as the parent TaskRunner.run(),
            but uses TreePPOTrainer instead of RayPPOTrainer.
            """
            from pprint import pprint
            from omegaconf import OmegaConf
            from verl.utils.fs import copy_to_local
            from verl.utils import hf_tokenizer, hf_processor
            from verl.trainer.ppo.reward import load_reward_manager
            from verl.utils.config import validate_config
            from verl.trainer.ppo.utils import need_reference_policy, need_critic
            from verl.utils.dataset.rl_dataset import collate_fn
            from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
            
            # Import TreePPOTrainer
            from tree_search.tree_ppo_trainer import TreePPOTrainer
            
            print(f"[TreeTaskRunner] Starting tree-aware PPO training")
            print(f"[TreeTaskRunner] Hostname: {socket.gethostname()}, PID: {os.getpid()}")
            pprint(OmegaConf.to_container(config, resolve=True))
            OmegaConf.resolve(config)
            
            # ===== Use copied methods to set up workers (from verl TaskRunner) =====
            actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
            self.add_critic_worker(config)
            self.add_reward_model_worker(config)
            self.add_ref_policy_worker(config, actor_rollout_cls)
            
            # Validate config
            validate_config(
                config=config,
                use_reference_policy=need_reference_policy(self.role_worker_mapping),
                use_critic=need_critic(config),
            )
            
            # Download checkpoint and load tokenizer/processor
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
            
            # Initialize resource pool manager (using copied method)
            resource_pool_manager = self.init_resource_pool_mgr(config)
            
            # Create datasets
            train_dataset = create_rl_dataset(
                config.data.train_files, config.data, tokenizer, processor, is_train=True
            )
            val_dataset = create_rl_dataset(
                config.data.val_files, config.data, tokenizer, processor, is_train=False
            )
            train_sampler = create_rl_sampler(config.data, train_dataset)
            
            # ===== CUSTOMIZATION: Use TreePPOTrainer instead of RayPPOTrainer =====
            print("[TreeTaskRunner] Creating TreePPOTrainer (inherits RayPPOTrainer)...")
            trainer = TreePPOTrainer(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                role_worker_mapping=self.role_worker_mapping,  # From parent class
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                reward_fn=reward_fn,
                val_reward_fn=val_reward_fn,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                collate_fn=collate_fn,
                train_sampler=train_sampler,
            )
            
            # Initialize workers and start training
            print("[TreeTaskRunner] Initializing workers...")
            trainer.init_workers()
            
            print("[TreeTaskRunner] Starting training loop...")
            trainer.fit()
            
            print("[TreeTaskRunner] Training completed successfully!")
    
    # Create and run task runner
    print("[TreePPO] Creating TreeTaskRunner (independent Ray actor)...")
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

