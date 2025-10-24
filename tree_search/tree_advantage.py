# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tree-aware advantage computation for tree search sampling.

Provides specialized advantage estimation methods that leverage
tree structure, enabling relative advantage computation among
sibling trajectories and other tree-based optimizations.
"""
import logging
import os
from typing import Optional

import torch

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.utils.torch_functional import masked_whiten

from .tree_utils import is_tree_search_batch, get_sibling_groups

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def compute_tree_relative_advantage(
    data: DataProto,
    sibling_groups: list[list[int]],
    base_advantages: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Compute relative advantages among sibling trajectories.
    
    For each group of siblings (trajectories sharing the same parent),
    compute advantages relative to the sibling average. This encourages
    exploration and helps the model learn to distinguish between different
    branches at the same decision point.
    
    Args:
        data: DataProto with tree search samples
        sibling_groups: List of sibling groups (each group is list of indices)
        base_advantages: Pre-computed base advantages (e.g., from GAE).
                        If None, uses returns from token_level_rewards.
        temperature: Temperature for relative advantage scaling
        
    Returns:
        Relative advantages tensor of shape [batch_size, response_length]
    """
    if base_advantages is None:
        # Use cumulative rewards as base
        base_advantages = data.batch["token_level_rewards"].cumsum(dim=-1)
    
    batch_size = base_advantages.shape[0]
    response_length = base_advantages.shape[1]
    
    # Initialize relative advantages with base values
    relative_advantages = base_advantages.clone()
    
    # For each sibling group, compute relative advantage
    for sibling_indices in sibling_groups:
        if len(sibling_indices) <= 1:
            # Single trajectory, no siblings to compare
            continue
        
        # Extract advantages for this sibling group
        sibling_advs = base_advantages[sibling_indices]  # [n_siblings, response_length]
        
        # Compute sibling mean
        sibling_mean = sibling_advs.mean(dim=0, keepdim=True)  # [1, response_length]
        
        # Compute relative advantage
        for idx in sibling_indices:
            relative_advantages[idx] = (base_advantages[idx] - sibling_mean.squeeze(0)) / temperature
    
    # Apply response mask
    response_mask = data.batch["response_mask"]
    relative_advantages = masked_whiten(relative_advantages, response_mask)
    
    return relative_advantages


def compute_tree_pruned_advantage(
    data: DataProto,
    sibling_groups: list[list[int]],
    base_advantages: torch.Tensor,
    prune_ratio: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantages with trajectory pruning.
    
    For each sibling group, keep only the top-k trajectories based on
    cumulative return. This focuses learning on promising branches.
    
    Args:
        data: DataProto with tree search samples
        sibling_groups: List of sibling groups
        base_advantages: Base advantages
        prune_ratio: Ratio of trajectories to keep (0.5 = keep top 50%)
        
    Returns:
        (pruned_advantages, pruning_mask):
            - pruned_advantages: Advantages with pruned samples zeroed
            - pruning_mask: Boolean mask of kept samples
    """
    batch_size = base_advantages.shape[0]
    pruning_mask = torch.ones(batch_size, dtype=torch.bool, device=base_advantages.device)
    
    # Compute cumulative returns for ranking
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    # Sum rewards for each trajectory
    trajectory_returns = (token_level_rewards * response_mask).sum(dim=-1)  # [batch_size]
    
    # Prune within each sibling group
    for sibling_indices in sibling_groups:
        if len(sibling_indices) <= 1:
            continue
        
        # Get returns for this group
        sibling_returns = trajectory_returns[sibling_indices]
        
        # Determine how many to keep
        n_keep = max(1, int(len(sibling_indices) * prune_ratio))
        
        # Get top-k indices
        _, top_k_relative_indices = torch.topk(sibling_returns, k=n_keep)
        top_k_indices = [sibling_indices[i] for i in top_k_relative_indices.cpu().tolist()]
        
        # Mark pruned samples
        for idx in sibling_indices:
            if idx not in top_k_indices:
                pruning_mask[idx] = False
    
    # Apply pruning mask
    pruned_advantages = base_advantages.clone()
    pruned_advantages[~pruning_mask] = 0.0
    
    logger.info(f"Pruned {(~pruning_mask).sum().item()}/{batch_size} trajectories")
    
    return pruned_advantages, pruning_mask


def compute_tree_grpo_advantage(
    data: DataProto,
    sibling_groups: list[list[int]],
    base_advantages: Optional[torch.Tensor] = None,
    norm_by_std: bool = True,
) -> torch.Tensor:
    """
    Compute GRPO-style tree advantage.
    
    GRPO computes advantages relative to the mean of a group of samples
    from the same prompt. For tree search, sibling groups naturally form
    these comparison groups.
    
    Args:
        data: DataProto with tree search samples
        sibling_groups: List of sibling groups (indices)
        base_advantages: Base advantages (if None, use returns)
        norm_by_std: Whether to normalize by group std
        
    Returns:
        GRPO-style relative advantages
    """
    if base_advantages is None:
        # Use cumulative rewards as base
        token_level_rewards = data.batch["token_level_rewards"]
        response_mask = data.batch["response_mask"]
        # Sum rewards for each trajectory
        base_advantages = (token_level_rewards * response_mask).sum(dim=-1, keepdim=True)
        # Broadcast to all tokens
        base_advantages = base_advantages.expand_as(token_level_rewards)
    
    batch_size = base_advantages.shape[0]
    response_mask = data.batch["response_mask"]
    
    # Initialize GRPO advantages
    grpo_advantages = torch.zeros_like(base_advantages)
    
    # For each sibling group, compute group-relative advantage
    for sibling_indices in sibling_groups:
        if len(sibling_indices) <= 1:
            # Single trajectory, no comparison
            continue
        
        # Extract advantages for this sibling group
        group_advs = base_advantages[sibling_indices]  # [n_siblings, response_length]
        group_mask = response_mask[sibling_indices]
        
        # Compute masked mean across siblings
        masked_sum = (group_advs * group_mask).sum(dim=0)  # [response_length]
        mask_count = group_mask.sum(dim=0).clamp(min=1)
        group_mean = masked_sum / mask_count  # [response_length]
        
        # Compute std if needed
        if norm_by_std:
            # Compute variance
            diff = (group_advs - group_mean.unsqueeze(0)) * group_mask
            variance = (diff ** 2).sum(dim=0) / mask_count
            group_std = torch.sqrt(variance + 1e-8)
        else:
            group_std = 1.0
        
        # Compute relative advantage for each sibling
        for idx in sibling_indices:
            grpo_advantages[idx] = (base_advantages[idx] - group_mean) / group_std
    
    # Apply response mask
    grpo_advantages = grpo_advantages * response_mask
    
    # Whiten advantages
    grpo_advantages = masked_whiten(grpo_advantages, response_mask)
    
    return grpo_advantages


def compute_tree_aware_advantage(
    data: DataProto,
    gamma: float = 1.0,
    lam: float = 1.0,
    mode: str = "standard",
    **kwargs
) -> DataProto:
    """
    Compute advantages with tree-aware methods.
    
    This is a drop-in replacement for standard compute_advantage that
    handles tree search samples specially.
    
    Args:
        data: DataProto with tree search samples
        gamma: Discount factor
        lam: GAE lambda
        mode: Advantage computation mode:
            - "standard": Standard GAE (ignores tree structure)
            - "relative": Relative advantages among siblings
            - "pruned": With trajectory pruning
            - "hybrid": Combination of relative + pruning
            - "grpo": GRPO-style group relative advantage
        **kwargs: Additional arguments for specific modes
        
    Returns:
        DataProto with computed advantages and returns
    """
    # Check if this is a tree search batch
    is_tree_batch = is_tree_search_batch(data)
    
    if not is_tree_batch or mode == "standard":
        # Use standard GAE
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data
    
    # Get sibling groups from tree structure
    sibling_groups = get_sibling_groups(data)
    
    # Compute base advantages with GAE
    base_advantages, returns = core_algos.compute_gae_advantage_return(
        token_level_rewards=data.batch["token_level_rewards"],
        values=data.batch["values"],
        response_mask=data.batch["response_mask"],
        gamma=gamma,
        lam=lam,
    )
    
    if mode == "grpo":
        # GRPO-style group relative advantage
        norm_by_std = kwargs.get("norm_adv_by_std_in_grpo", True)
        advantages = compute_tree_grpo_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=base_advantages,
            norm_by_std=norm_by_std,
        )
    
    elif mode == "relative":
        # Compute relative advantages among siblings
        temperature = kwargs.get("temperature", 1.0)
        advantages = compute_tree_relative_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=base_advantages,
            temperature=temperature,
        )
    
    elif mode == "pruned":
        # Prune low-performing trajectories
        prune_ratio = kwargs.get("prune_ratio", 0.5)
        advantages, pruning_mask = compute_tree_pruned_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=base_advantages,
            prune_ratio=prune_ratio,
        )
        # Store pruning mask for later use
        data.batch["__pruning_mask__"] = pruning_mask
    
    elif mode == "hybrid":
        # Combine relative and pruning
        prune_ratio = kwargs.get("prune_ratio", 0.5)
        temperature = kwargs.get("temperature", 1.0)
        
        # First compute relative advantages
        relative_advantages = compute_tree_relative_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=base_advantages,
            temperature=temperature,
        )
        
        # Then apply pruning
        advantages, pruning_mask = compute_tree_pruned_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=relative_advantages,
            prune_ratio=prune_ratio,
        )
        data.batch["__pruning_mask__"] = pruning_mask
    
    else:
        raise ValueError(f"Unknown tree advantage mode: {mode}")
    
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    
    return data


def tree_advantage_stats(data: DataProto) -> dict:
    """
    Compute statistics about tree advantages for logging.
    
    Returns dict with metrics like:
    - advantage variance within/between sibling groups
    - pruning statistics
    - tree structure stats
    """
    if not is_tree_search_batch(data):
        return {}
    
    stats = {}
    
    # Get tree metadata
    tree_metadata_list = data.non_tensor_batch.get("__tree_metadata__", [])
    if tree_metadata_list:
        total_leaves = sum(m.get("n_leaves", 0) for m in tree_metadata_list)
        max_depth = max(m.get("max_depth", 0) for m in tree_metadata_list)
        n_branches = tree_metadata_list[0].get("n_branches", 0) if tree_metadata_list else 0
        
        stats.update({
            "tree/n_trees": len(tree_metadata_list),
            "tree/total_leaves": total_leaves,
            "tree/avg_leaves_per_tree": total_leaves / len(tree_metadata_list) if tree_metadata_list else 0,
            "tree/max_depth": max_depth,
            "tree/n_branches": n_branches,
        })
    
    # Advantage statistics
    if "advantages" in data.batch:
        advantages = data.batch["advantages"]
        response_mask = data.batch["response_mask"]
        
        masked_advantages = advantages * response_mask
        stats["tree/advantage_mean"] = masked_advantages.mean().item()
        stats["tree/advantage_std"] = masked_advantages.std().item()
        
        # Within/between sibling variance
        sibling_groups = get_sibling_groups(data)
        if sibling_groups:
            within_var = []
            between_means = []
            
            for group in sibling_groups:
                if len(group) > 1:
                    group_advs = advantages[group]
                    group_mask = response_mask[group]
                    masked_group_advs = group_advs * group_mask
                    
                    within_var.append(masked_group_advs.var().item())
                    between_means.append(masked_group_advs.mean().item())
            
            if within_var:
                stats["tree/advantage_within_var"] = sum(within_var) / len(within_var)
            if between_means:
                stats["tree/advantage_between_var"] = torch.tensor(between_means).var().item()
    
    # Pruning statistics
    if "__pruning_mask__" in data.batch:
        pruning_mask = data.batch["__pruning_mask__"]
        stats["tree/pruning_kept_ratio"] = pruning_mask.float().mean().item()
    
    return stats

