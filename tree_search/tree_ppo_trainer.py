"""
Tree-aware PPO Trainer - Extends verl's RayPPOTrainer for tree search support.

This module provides a custom trainer that:
1. Handles tree rollout expansion (B questions -> B*N trajectories)
2. Computes rewards for each trajectory independently
3. Computes tree-aware advantages using sibling groups
4. Integrates seamlessly with verl's training pipeline

No patching required - uses inheritance and composition.
"""

import numpy as np
import torch
from copy import deepcopy
from typing import Optional

from omegaconf import DictConfig
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.utils.dataset import Sampler
from verl.utils.dataset.rl_dataset import RLDataset
from verl.workers import RayWorkerGroup

from tree_search.tree_rollout_manager import TreeAgentLoopManager
from tree_search.tree_advantage import compute_tree_aware_advantage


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
        train_dataset: Optional[RLDataset] = None,
        val_dataset: Optional[RLDataset] = None,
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
        
        print("[TreePPOTrainer] Initialized tree-aware PPO trainer")
    
    def init_workers(self):
        """
        Initialize workers with TreeAgentLoopManager.
        
        This overrides the parent's init_workers to use TreeAgentLoopManager
        instead of the standard AgentLoopManager.
        """
        # Call parent's init_workers to set up all worker groups
        super().init_workers()
        
        # Replace async_rollout_manager with TreeAgentLoopManager
        if self.async_rollout_mode:
            print("[TreePPOTrainer] Replacing AgentLoopManager with TreeAgentLoopManager")
            self.async_rollout_manager = TreeAgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                rm_wg=self.rm_wg
            )
            print("[TreePPOTrainer] TreeAgentLoopManager initialized")
    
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
        print(f"[TreePPOTrainer] Expanding batch: {original_size} -> {output_size} "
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
                print(f"[TreePPOTrainer] UID verification: "
                      f"original={original_uids[:3]}, output={output_uids[:3]}")
        
        # Add tree metadata for advantage computation
        if "tree_structure" in gen_batch_output.non_tensor_batch:
            tree_structures = gen_batch_output.non_tensor_batch["tree_structure"]
            print(f"[TreePPOTrainer] Tree structures available: {len(tree_structures)} samples")
        
        return expanded_batch, gen_batch_output
    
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
            print("[TreePPOTrainer] No tree structure found, using standard advantage computation")
            from verl.trainer.ppo.ray_trainer import compute_advantage
            return compute_advantage(
                data=data,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                config=self.config.algorithm,
            )
        
        print(f"[TreePPOTrainer] Computing tree-aware advantages with mode={tree_config.advantage_mode}")
        
        # Use tree-aware advantage computation
        data = compute_tree_aware_advantage(
            data=data,
            advantage_mode=tree_config.advantage_mode,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            config=self.config.algorithm,
        )
        
        return data
    
    def fit(self):
        """
        Main training loop with tree search support.
        
        This overrides key parts of the parent's fit() to:
        1. Handle tree rollout expansion
        2. Use tree-aware advantage computation
        3. Maintain compatibility with verl's pipeline
        """
        # Import necessary components
        from verl.trainer.ppo.ray_trainer import (
            apply_kl_penalty,
            compute_response_mask,
        )
        from verl.trainer.ppo.reward import compute_reward
        from verl.trainer.ppo.metric_utils import compute_data_metrics
        from verl.utils.tracking import Tracking
        from verl.utils.debug.timer import marked_timer
        import uuid
        
        # Initialize tracking and other components (same as parent)
        tracking = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=self.config,
        )
        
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
                
                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                
                # KEY DIFFERENCE: Don't repeat here, tree rollout will expand
                # gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n)
                # TreeAgentLoopWorker will handle expansion internally
                
                # Generate sequences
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
                
                # Compute rewards (each trajectory independently)
                with marked_timer("reward", timing_raw, color="yellow"):
                    reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                
                # Compute log probs
                with marked_timer("old_log_prob", timing_raw, color="blue"):
                    old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                    old_log_prob.batch.pop("entropys", None)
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
                    
                    # KEY DIFFERENCE: Use tree-aware advantage computation
                    batch = self._compute_tree_aware_advantage(batch)
                
                # Compute metrics
                data_metrics = compute_data_metrics(batch, use_critic=self.use_critic)
                metrics.update(data_metrics)
                
                # Actor training
                with marked_timer("update_actor", timing_raw, color="green"):
                    actor_output = self.actor_rollout_wg.update_actor(batch)
                    metrics.update(actor_output.meta_info)
                
                # Critic training if enabled
                if self.use_critic:
                    with marked_timer("update_critic", timing_raw, color="purple"):
                        critic_output = self.critic_wg.update_critic(batch)
                        metrics.update(critic_output.meta_info)
                
                # Log metrics
                metrics.update(timing_raw)
                tracking.log(data=metrics, step=self.global_steps)
                
                self.global_steps += 1
                
                # Validation and checkpointing
                if self.global_steps % self.config.trainer.test_freq == 0:
                    val_metrics = self._validate()
                    tracking.log(data=val_metrics, step=self.global_steps)
                
                if self.global_steps % self.config.trainer.save_freq == 0:
                    self._save_checkpoint()
                
                if self.global_steps >= self.total_training_steps:
                    break
            
            if self.global_steps >= self.total_training_steps:
                break
        
        tracking.finish()
        print("[TreePPOTrainer] Training completed")

