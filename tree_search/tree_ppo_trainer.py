"""
Tree-aware PPO Trainer - Extends verl's RayPPOTrainer for tree search support.

This module provides a custom trainer that:
1. Handles tree rollout expansion (B questions -> B*N trajectories)
2. Computes rewards for each trajectory independently
3. Computes tree-aware advantages using sibling groups
4. Integrates seamlessly with verl's training pipeline

No patching required - uses inheritance and composition.
"""

import logging
import os
import numpy as np
import torch
from copy import deepcopy
from typing import Optional

from omegaconf import DictConfig
from torch.utils.data import Sampler
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.single_controller.ray import RayWorkerGroup
from .retool_tree_dataset import TreeRetoolDataset

from tree_search.tree_rollout_manager import TreeAgentLoopManager
from tree_search.tree_advantage import compute_tree_aware_advantage
from tree_search.config import get_tree_config
from tree_search.tree_visualization import visualize_batch_trees

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TreePPOTrainer(RayPPOTrainer):
    """
    PPO Trainer with tree search support.
    
    Key differences from RayPPOTrainer:
    1. Uses TreeAgentLoopManager for rollout generation
    2. Handles B -> B*N expansion from tree rollout
    3. Computes tree-aware advantages using sibling groups
    4. Maintains compatibility with verl's training pipeline
    """
    
    def __init__(
        self,
        config: DictConfig,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[TreeRetoolDataset] = None,
        val_dataset: Optional[TreeRetoolDataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """Initialize TreePPOTrainer with same interface as RayPPOTrainer."""
        super().__init__(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            processor=processor,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=device_name,
        )
        
        logger.info("[TreePPOTrainer] Initialized tree-aware PPO trainer")
    
    def init_workers(self):
        """
        Initialize workers with TreeAgentLoopManager.
        
        This overrides the parent's init_workers to use TreeAgentLoopManager
        instead of the standard AgentLoopManager.
        
        Key difference: We directly create TreeAgentLoopManager instead of
        creating AgentLoopManager first (which would initialize SGLang servers)
        and then replacing it (which would try to initialize them again).
        """
        from verl.trainer.ppo.ray_trainer import Role
        from verl.single_controller.ray import create_colocated_worker_cls, RayClassWithInitArgs
        from verl.utils.config import omega_conf_to_dataclass
        from omegaconf import OmegaConf
        
        # 1. Create resource pools
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}
        
        # 2. Create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError
        
        # 3. Create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cfg = omega_conf_to_dataclass(self.config.critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls
        
        # 4. Create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls
        
        # 5. Create reward model if needed
        if self.use_rm:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls
        
        # 6. Initialize WorkerGroups
        all_wg = {}
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name
        
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
        
        # 7. Initialize worker group models
        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()
        
        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()
        
        self.rm_wg = None
        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()
        
        # 8. Initialize actor rollout (must be last for better kv cache estimation)
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()
        
        # 9. Create async rollout manager
        # KEY DIFFERENCE: Use TreeAgentLoopManager for both training and validation
        # For validation, we'll temporarily set n_branches=1 to disable tree expansion
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            logger.info("[TreePPOTrainer] Creating TreeAgentLoopManager...")
            self.async_rollout_mode = True
            
            self.async_rollout_manager = TreeAgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                rm_wg=self.rm_wg
            )
            logger.info("[TreePPOTrainer] TreeAgentLoopManager initialized")
            logger.info("[TreePPOTrainer] Note: Validation will use n_branches=1 (no tree expansion)")
    
    def _handle_tree_rollout_expansion(
        self, 
        original_batch: DataProto, 
        gen_batch_output: DataProto
    ) -> tuple[DataProto, DataProto]:
        """
        Handle batch size mismatch between input and tree rollout output.
        
        When tree rollout expands B questions into B*N trajectories, we need to:
        1. Expand original_batch to match (B -> B*N)
        2. Ensure uid consistency for tree-aware advantage computation
        
        Args:
            original_batch: Original batch with B samples
            gen_batch_output: Tree rollout output with B*N samples
            
        Returns:
            (expanded_batch, gen_batch_output): Both with B*N samples
        """
        original_size = len(original_batch)
        output_size = len(gen_batch_output)
        
        if output_size == original_size:
            # No tree expansion (standard rollout)
            return original_batch, gen_batch_output
        
        # Compute expansion factor
        if output_size % original_size != 0:
            raise ValueError(
                f"Tree rollout output size ({output_size}) is not a multiple "
                f"of original batch size ({original_size})"
            )
        
        expansion_factor = output_size // original_size
        logger.info(f"[TreePPOTrainer] Expanding batch: {original_size} -> {output_size} "
              f"(factor={expansion_factor})")
        
        # Expand original batch to match tree rollout output
        # Use interleave=True to keep same question's trajectories together
        expanded_batch = original_batch.repeat(
            repeat_times=expansion_factor, 
            interleave=True
        )
        
        # Verify uid propagation from TreeAgentLoopWorker
        if "uid" in gen_batch_output.non_tensor_batch:
            original_uids = expanded_batch.non_tensor_batch.get("uid")
            output_uids = gen_batch_output.non_tensor_batch.get("uid")
            
            if original_uids is not None and output_uids is not None:
                # Verify that uids match (same tree should have same uid)
                # TreeAgentLoopWorker should have already set this correctly
                logger.debug(f"[TreePPOTrainer] UID verification: "
                      f"original={original_uids[:3]}, output={output_uids[:3]}")
        
        # Add tree metadata for advantage computation
        if "tree_structure" in gen_batch_output.non_tensor_batch:
            tree_structures = gen_batch_output.non_tensor_batch["tree_structure"]
            logger.debug(f"[TreePPOTrainer] Tree structures available: {len(tree_structures)} samples")
        
        return expanded_batch, gen_batch_output
    
    def _maybe_visualize_trees(self, data: DataProto, trigger: str, step: int) -> None:
        """
        根据配置决定是否可视化树结构。
        
        Args:
            data: DataProto with tree metadata
            trigger: 触发点 ('after_rollout' | 'after_reward' | 'after_advantage')
            step: 当前训练步数
        """
        tree_config = get_tree_config()
        
        if not tree_config.save_visualization or not tree_config.visualization_dir:
            return
        
        # 检查是否应该在这个触发点可视化
        if tree_config.viz_trigger not in [trigger, "all"]:
            return
        
        # 检查是否是树搜索 batch
        is_tree_batch = "__is_tree_search__" in data.non_tensor_batch and \
                       data.non_tensor_batch["__is_tree_search__"].any()
        
        if not is_tree_batch:
            return
        
        try:
            logger.info(f"[TreePPOTrainer] Visualizing trees at {trigger} (step {step})")
            visualize_batch_trees(
                data=data,
                output_dir=tree_config.visualization_dir,
                prefix=f"step{step}_{trigger}",
                max_trees=tree_config.viz_max_trees,
            )
        except Exception as e:
            logger.error(f"[TreePPOTrainer] Visualization failed: {e}")
    
    def _compute_tree_aware_advantage(self, data: DataProto) -> DataProto:
        """
        Compute tree-aware advantages using sibling grouping.
        
        For each tree:
        - Group trajectories by their parent (siblings at each depth)
        - Compute relative advantages within each sibling group
        - Similar to GRPO but with tree structure awareness
        
        Args:
            data: DataProto with tree rollout data
            
        Returns:
            DataProto with advantages and returns added
        """
        from tree_search.config import get_tree_config
        tree_config = get_tree_config()
        
        # Check if this batch contains tree rollout data
        has_tree_structure = (
            "tree_structure" in data.non_tensor_batch 
            and any(data.non_tensor_batch.get("tree_structure", []))
        )
        
        if not has_tree_structure:
            # Fall back to standard advantage computation
            logger.info("[TreePPOTrainer] No tree structure found, using standard advantage computation")
            from verl.trainer.ppo.ray_trainer import compute_advantage
            return compute_advantage(
                data=data,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                config=self.config.algorithm,
            )
        
        logger.info(f"[TreePPOTrainer] Computing tree-aware advantages with mode={tree_config.advantage_mode}")
        
        # Use tree-aware advantage computation
        data = compute_tree_aware_advantage(
            data=data,
            advantage_mode=tree_config.advantage_mode,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            config=self.config.algorithm,
        )
        
        return data
    
    def _validate_with_standard_rollout(self):
        """
        Validation using standard rollout (no tree expansion).
        
        This temporarily sets n_branches=1 to disable tree expansion,
        avoiding the need for a separate AgentLoopManager and preventing
        potential conflicts with the inference engine.
        """
        from tree_search.config import get_tree_config
        
        # Get current tree config
        tree_config = get_tree_config()
        original_n_branches = tree_config.n_branches
        original_enabled = tree_config.enabled
        
        try:
            # Temporarily disable tree expansion for validation
            # TreeAgentLoop will read this dynamically in _expand_layer
            tree_config.n_branches = 1
            # Keep enabled=True so TreeAgentLoop still uses the config
            
            logger.info(f"[TreePPOTrainer] ================================================")
            logger.info(f"[TreePPOTrainer] ENTERING VALIDATION MODE")
            logger.info(f"[TreePPOTrainer] ================================================")
            logger.info(f"[TreePPOTrainer] Temporarily set n_branches=1 (was {original_n_branches})")
            logger.info(f"[TreePPOTrainer] Tree expansion effectively disabled for validation")
            logger.info(f"[TreePPOTrainer] TreeAgentLoop will generate single trajectories")
            logger.info(f"[TreePPOTrainer] ================================================")
            
            logger.info(f"[TreePPOTrainer] Starting validation with n_branches=1")
            
            # Run validation with single-trajectory rollout
            val_metrics = self._validate()
            
            logger.info(f"[TreePPOTrainer] Validation completed successfully")
            logger.info(f"[TreePPOTrainer] Validation metrics: {val_metrics}")
            
            return val_metrics
            
        except Exception as e:
            logger.error(f"[TreePPOTrainer] ================================================")
            logger.error(f"[TreePPOTrainer] VALIDATION FAILED")
            logger.error(f"[TreePPOTrainer] ================================================")
            logger.error(f"[TreePPOTrainer] Exception type: {type(e).__name__}")
            logger.error(f"[TreePPOTrainer] Exception message: {e}")
            logger.error(f"[TreePPOTrainer] Validation failed: {type(e).__name__}: {e}")
            raise
            
        finally:
            # Restore original tree config
            tree_config.n_branches = original_n_branches
            tree_config.enabled = original_enabled
            logger.info(f"[TreePPOTrainer] ================================================")
            logger.info(f"[TreePPOTrainer] EXITING VALIDATION MODE")
            logger.info(f"[TreePPOTrainer] ================================================")
            logger.info(f"[TreePPOTrainer] Restored n_branches={original_n_branches}, enabled={original_enabled}")
            logger.info(f"[TreePPOTrainer] ================================================")
            logger.info(f"[TreePPOTrainer] Restored tree config: n_branches={original_n_branches}")
    
    def fit(self):
        """
        Main training loop with tree search support.
        
        Key features:
        1. Uses tree rollout for training (exploration)
        2. Uses standard rollout for validation (fair evaluation)
        3. All parent class features: critic warmup, entropy logging, etc.
        4. Maintains full compatibility with verl's pipeline
        """
        # Import necessary components
        from verl.trainer.ppo.ray_trainer import (
            apply_kl_penalty,
            compute_response_mask,
        )
        from verl.trainer.ppo.reward import compute_reward
        from verl.trainer.ppo.metric_utils import (
            compute_data_metrics, 
            compute_timing_metrics,
            compute_throughout_metrics,
        )
        from verl.utils.tracking import Tracking
        from verl.utils.debug import marked_timer
        from verl.trainer.ppo.core_algos import agg_loss
        from omegaconf import OmegaConf
        from tqdm import tqdm
        from pprint import pprint
        import uuid
        
        # Initialize tracking
        tracking = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        
        # Initialize global_steps
        self.global_steps = 0
        
        # Load checkpoint before doing anything
        self._load_checkpoint()
        
        # Perform validation before training
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate_with_standard_rollout()
            if val_metrics:
                pprint(f"Initial validation metrics: {val_metrics}")
                tracking.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                tracking.finish()
                return
        
        # Add progress bar
        progress_bar = tqdm(
            total=self.total_training_steps, 
            initial=self.global_steps, 
            desc="Training Progress"
        )
        
        # We start from step 1
        self.global_steps += 1
        last_val_metrics = None
        
        # Training loop
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                
                # Create DataProto from batch
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                
                # Add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], 
                    dtype=object
                )
                
                # Prepare generation batch
                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                
                # Check if this is the last step
                is_last_step = self.global_steps >= self.total_training_steps
                
                with marked_timer("step", timing_raw):
                    # KEY DIFFERENCE: Don't repeat here, tree rollout will expand
                    # gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n)
                    # TreeAgentLoopWorker will handle expansion internally
                    
                    # Generate sequences with tree rollout
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        
                        timing_raw.update(gen_batch_output.meta_info.get("timing", {}))
                        gen_batch_output.meta_info.pop("timing", None)
                    
                    # Handle tree expansion: B -> B*N
                    batch, gen_batch_output = self._handle_tree_rollout_expansion(
                        batch, gen_batch_output
                    )
                    
                    # Union batch with generated output
                    batch = batch.union(gen_batch_output)
                    
                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    
                    # Balance batch across DP ranks if enabled
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    
                    # Compute global valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1
                    ).tolist()
                    
                    # Compute rewards
                    with marked_timer("reward", timing_raw, color="yellow"):
                        reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                    
                    # Compute log probs and entropy
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        
                        # Extract and log entropy
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_value = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        metrics["actor/entropy"] = entropy_value
                        
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)
                    
                    # Compute reference log probs if needed
                    if self.use_reference_policy:
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
                    
                    # Compute values if using critic
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)
                    
                    # Compute advantages (tree-aware)
                    with marked_timer("adv", timing_raw, color="brown"):
                        batch.batch["token_level_scores"] = reward_tensor
                        
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({
                                k: np.array(v) for k, v in reward_extra_infos_dict.items()
                            })
                        
                        # Apply KL penalty if needed
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, 
                                kl_ctrl=self.kl_ctrl_in_reward,
                                kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                        
                        # Compute rollout importance sampling weights (if enabled)
                        batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                        metrics.update(is_metrics)
                        
                        # KEY DIFFERENCE: Use tree-aware advantage computation
                        batch = self._compute_tree_aware_advantage(batch)
                    
                    # Update critic first (if enabled)
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        metrics.update(critic_output.meta_info.get("metrics", {}))
                    
                    # Update actor (with critic warmup check)
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, color="green"):
                            # Add multi-turn flag
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        metrics.update(actor_output.meta_info.get("metrics", {}))
                
                # Validation (using standard rollout for fair evaluation)
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics = self._validate_with_standard_rollout()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)
                
                # Save checkpoint
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()
                
                # Collect metrics
                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                
                # Log metrics
                tracking.log(data=metrics, step=self.global_steps)
                
                # Update progress bar
                progress_bar.update(1)
                self.global_steps += 1
                
                # Call dataset's on_batch_end if available
                if hasattr(self.train_dataset, "on_batch_end"):
                    self.train_dataset.on_batch_end(batch=batch)
                
                # Check if training is complete
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    tracking.finish()
                    logger.info("[TreePPOTrainer] Training completed")
                    return
        
        # Training completed
        progress_bar.close()
        tracking.finish()
        logger.info("[TreePPOTrainer] Training completed")

