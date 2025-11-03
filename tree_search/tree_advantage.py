"""
Tree-aware advantage computation for tree search sampling.

Provides specialized advantage estimation methods that leverage
tree structure, enabling relative advantage computation among
sibling trajectories and other tree-based optimizations.
"""
import logging
import os
from typing import Optional, Any

import torch

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.utils.torch_functional import masked_whiten

from .tree_utils import is_tree_search_batch, get_sibling_groups

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class _AdvantageAssignmentMonitor:
    """Simple monitor for tracking advantage assignment statistics."""
    
    def __init__(self):
        self.total_leaves = 0
        self.truncated_leaves = 0
        self.skipped_trees = 0
        self.truncation_details = []
        
    def record_truncation(self, tree_idx: int, leaf_idx: int, global_idx: int, 
                         original_len: int, actual_len: int):
        self.truncated_leaves += 1
        self.truncation_details.append({
            "tree": tree_idx, "leaf": leaf_idx, "global": global_idx,
            "original": original_len, "actual": actual_len, 
            "ratio": actual_len / max(original_len, 1)
        })
    
    def record_skipped_tree(self):
        self.skipped_trees += 1
    
    def get_summary(self) -> str:
        if self.total_leaves == 0:
            return "[No leaves processed]"
        
        truncated_pct = self.truncated_leaves / self.total_leaves * 100
        valid_leaves = self.total_leaves - self.truncated_leaves
        
        summary = (
            f"total={self.total_leaves}, truncated={self.truncated_leaves} ({truncated_pct:.1f}%), "
            f"valid={valid_leaves}, skipped_trees={self.skipped_trees}"
        )
        
        return summary
    
    def log_warnings(self, logger_obj):
        """Log warnings for significant issues."""
        if not self.truncated_leaves:
            return
        
        truncation_rate = self.truncated_leaves / max(self.total_leaves, 1)
        
        if truncation_rate > 0.5:
            logger_obj.warning(
                f"[Hierarchical GRPO] High truncation rate: {truncation_rate:.1%} of leaves truncated. "
                f"Consider increasing response_length or reducing max_tree_depth."
            )
        
        if self.truncation_details:
            avg_ratio = sum(d["ratio"] for d in self.truncation_details) / len(self.truncation_details)
            logger_obj.info(
                f"[Hierarchical GRPO] Truncated leaves avg retention: {avg_ratio:.1%} of original length"
            )


def compute_tree_grpo_advantage(
    data: DataProto,
    sibling_groups: list[list[int]],
    base_advantages: Optional[torch.Tensor] = None,
    norm_by_std: bool = True,
) -> torch.Tensor:
    """
    Compute GRPO-style tree advantage (leaf-level only, for compatibility).
    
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
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    # Compute outcome rewards (scalar per trajectory)
    outcome_rewards = (token_level_rewards * response_mask).sum(dim=-1)  # [batch_size]
    
    # Initialize advantages (scalar per trajectory)
    advantages_scalar = torch.zeros_like(outcome_rewards)
    
    # For each sibling group, compute group-relative advantage
    for sibling_indices in sibling_groups:
        if len(sibling_indices) <= 1:
            continue
        
        group_rewards = outcome_rewards[sibling_indices]
        group_mean = group_rewards.mean()
        
        if norm_by_std:
            group_std = group_rewards.std() + 1e-8
        else:
            group_std = 1.0
        
        for idx in sibling_indices:
            advantages_scalar[idx] = (outcome_rewards[idx] - group_mean) / group_std
    
    # Broadcast to token dimension
    advantages = advantages_scalar.unsqueeze(-1) * response_mask
    
    # Whiten advantages
    advantages = masked_whiten(advantages, response_mask)
    
    return advantages


def compute_hierarchical_tree_grpo_advantage(
    data: DataProto,
    norm_by_std: bool = True,
) -> torch.Tensor:
    """
    Compute turn-level GRPO advantage with strict truncation handling.
    
    Key features:
    - Detects truncated leaves (where original_response_len > actual response_mask length)
    - Skips truncated leaves (don't assign advantages, exclude from training)
    - For valid leaves: assigns accurate turn-level advantages based on node completion probability
    - Uses reliable prompt_len from metadata (not inferred from path_info)
    - Ensures every LLM token gets proper advantage (tool tokens filtered by response_mask)
    
    Requirements:
    - leaf_paths must be in new format: List[dict] with keys: "path", "prompt_len", "original_response_len"
    
    Args:
        data: DataProto with tree search samples (must have enriched leaf_paths in metadata)
        norm_by_std: Whether to normalize by group std
        
    Returns:
        Token-level advantages (truncated leaves get zero advantages)
    """
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    outcome_rewards = (token_level_rewards * response_mask).sum(dim=-1)
    is_successful = (outcome_rewards > 0).float()
    
    tree_metadata_list = data.non_tensor_batch.get("__tree_metadata__", [])
    sample_to_tree_map = data.non_tensor_batch.get("__sample_to_tree_map__", [])
    is_tree_flags = data.non_tensor_batch.get("__is_tree_search__", [])
    
    # Validation: Check batch consistency
    if len(is_tree_flags) > 0 and not all(is_tree_flags):
        n_tree_samples = sum(is_tree_flags)
        n_total_samples = len(is_tree_flags)
        logger.warning(
            f"[Hierarchical GRPO] Mixed batch detected: "
            f"{n_tree_samples}/{n_total_samples} are tree samples. "
            f"This may cause incorrect advantage computation with sample_offset method."
        )
    
    # DEBUG: Log received tree metadata
    logger.info(f"[Hierarchical GRPO] Received tree_metadata_list with {len(tree_metadata_list)} unique trees")
    logger.info(f"[Hierarchical GRPO]   Batch size: {len(data.batch)}")
    logger.info(f"[Hierarchical GRPO]   Tree samples: {sum(is_tree_flags) if len(is_tree_flags) > 0 else 0}")
    
    if len(tree_metadata_list) > 0:
        # Log first few trees
        for i in range(min(3, len(tree_metadata_list))):
            meta = tree_metadata_list[i]
            if isinstance(meta, dict):
                n_leaves = meta.get('n_leaves', 'MISSING')
                has_groups = bool(meta.get('hierarchical_sibling_groups'))
                has_paths = bool(meta.get('leaf_paths'))
                logger.info(
                    f"[Hierarchical GRPO]   Tree {i}: n_leaves={n_leaves}, "
                    f"has_groups={has_groups}, has_paths={has_paths}"
                )
        
        # Validate sample_to_tree_map consistency
        total_expected_leaves = sum(m.get('n_leaves', 0) for m in tree_metadata_list if isinstance(m, dict))
        total_mapped_samples = len(sample_to_tree_map) if len(sample_to_tree_map) > 0 else 0
        
        if total_expected_leaves != total_mapped_samples:
            logger.error(
                f"[Hierarchical GRPO] Inconsistency detected: "
                f"expected {total_expected_leaves} leaves from tree_metadata, "
                f"but sample_to_tree_map has {total_mapped_samples} entries"
            )
    
    if len(tree_metadata_list) == 0:
        logger.warning("[Hierarchical GRPO] No tree metadata, fallback to flat GRPO")
        return compute_tree_grpo_advantage(data, get_sibling_groups(data), None, norm_by_std)
    
    batch_size = len(data.batch)
    seq_len = response_mask.shape[1]
    token_advantages = torch.zeros(batch_size, seq_len, dtype=torch.float32, device=outcome_rewards.device)
    
    monitor = _AdvantageAssignmentMonitor()
    sample_offset = 0
    
    for tree_idx, tree_metadata in enumerate(tree_metadata_list):
        n_leaves = tree_metadata.get("n_leaves", 0)
        hierarchical_groups = tree_metadata.get("hierarchical_sibling_groups", {})
        leaf_paths = tree_metadata.get("leaf_paths", [])
        node_to_leaves = tree_metadata.get("node_to_leaves", {})
        
        # Handle single-leaf trees: use reward as advantage (no siblings to compare)
        if not hierarchical_groups:
            if n_leaves == 1:
                logger.debug(f"[Hierarchical GRPO] Tree {tree_idx} has single leaf, using reward as advantage")
                leaf_global_idx = sample_offset
                token_len = int(response_mask[leaf_global_idx].sum().item())
                if token_len > 0:
                    # Directly use outcome reward as advantage (broadcasted across all tokens)
                    token_advantages[leaf_global_idx, :token_len] = outcome_rewards[leaf_global_idx]
                    monitor.total_leaves += 1
                sample_offset += 1
                continue
            else:
                # Multi-leaf tree without hierarchical_groups = real metadata issue
                logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} has {n_leaves} leaves but missing hierarchical_groups, skipping")
                sample_offset += n_leaves
                monitor.record_skipped_tree()
                continue
        
        if not leaf_paths:
            logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} missing leaf_paths, skipping")
            sample_offset += n_leaves
            monitor.record_skipped_tree()
            continue
        
        # Step 0: Detect truncated leaves
        truncated_leaf_indices = set()
        
        for leaf_idx, leaf_meta in enumerate(leaf_paths):
            monitor.total_leaves += 1
            global_idx = leaf_idx + sample_offset
            
            original_response_len = leaf_meta.get("original_response_len", 0)
            actual_response_len = int(response_mask[global_idx].sum().item())
            
            if original_response_len > actual_response_len:
                truncated_leaf_indices.add(leaf_idx)
                monitor.record_truncation(
                    tree_idx, leaf_idx, global_idx, 
                    original_response_len, actual_response_len
                )
        
        # Skip tree if all leaves truncated
        if truncated_leaf_indices and len(truncated_leaf_indices) == n_leaves:
            logger.warning(f"[Hierarchical GRPO] Tree {tree_idx}: all {n_leaves} leaves truncated, skipping")
            sample_offset += n_leaves
            monitor.record_skipped_tree()
            continue
        
        # Step 1: Compute node advantages (exclude truncated leaves)
        node_advantages = {}
        leaf_set_to_node = {
            tuple(sorted(leaves_idx)): node_id
            for node_id, leaves_idx in node_to_leaves.items()
            if leaves_idx
        }
        
        for depth, groups_at_depth in hierarchical_groups.items():
            for sibling_leaf_groups in groups_at_depth:
                if len(sibling_leaf_groups) <= 1:
                    continue
                
                node_entries = []
                node_probs = []
                
                for descendant_leaf_indices in sibling_leaf_groups:
                    if not descendant_leaf_indices:
                        continue
                    
                    # Exclude truncated leaves
                    valid_descendants = [
                        idx for idx in descendant_leaf_indices 
                        if idx not in truncated_leaf_indices
                    ]
                    
                    if not valid_descendants:
                        continue
                    
                    # Identify node_id
                    leaf_tuple = tuple(sorted(descendant_leaf_indices))
                    node_id = leaf_set_to_node.get(leaf_tuple)
                    
                    if node_id is None:
                        # Fallback: use first valid leaf's path
                        first_valid_idx = valid_descendants[0]
                        if first_valid_idx < len(leaf_paths):
                            leaf_data = leaf_paths[first_valid_idx]
                            path = leaf_data.get("path", [])
                            
                            for node_info in path:
                                if node_info.get("depth") == depth:
                                    node_id = node_info.get("node_id")
                                    break
                    
                    if node_id is None:
                        continue
                    
                    # Compute success rate from valid descendants only
                    global_indices = [idx + sample_offset for idx in valid_descendants]
                    if not global_indices:
                        continue
                    
                    success_rate = is_successful[global_indices].mean().item()
                    node_entries.append((node_id, valid_descendants))
                    node_probs.append(success_rate)
                
                if len(node_probs) <= 1:
                    continue
                
                # Compute relative advantages
                node_probs_tensor = torch.tensor(node_probs, dtype=torch.float32, device=outcome_rewards.device)
                group_mean = node_probs_tensor.mean()
                group_std = node_probs_tensor.std() + 1e-8 if norm_by_std else 1.0
                
                for (node_id, _), node_prob in zip(node_entries, node_probs):
                    relative_advantage = ((node_prob - group_mean) / group_std).item()
                    node_advantages[node_id] = relative_advantage
        
        # Step 2: Assign token-level advantages (skip truncated leaves)
        for leaf_idx, leaf_meta in enumerate(leaf_paths):
            if leaf_idx in truncated_leaf_indices:
                continue  # Keep advantages as 0 for truncated leaves
            
            global_idx = leaf_idx + sample_offset
            
            # Extract path and prompt_len
            path_info = leaf_meta.get("path", [])
            prompt_len = leaf_meta.get("prompt_len", 0)
            
            if not path_info or not prompt_len:
                logger.warning(
                    f"[Hierarchical GRPO] Leaf {leaf_idx} missing path or prompt_len, skipping"
                )
                continue
            
            # Assign advantages to token ranges
            for node_info in path_info:
                node_id = node_info.get("node_id")
                token_start = node_info.get("token_start", 0)
                token_end = node_info.get("token_end", 0)
                
                # Skip if entirely in prompt region
                if token_end <= prompt_len:
                    continue
                
                # Convert to response coordinates
                response_start = max(token_start - prompt_len, 0)
                response_end = min(token_end - prompt_len, seq_len)
                
                if response_end <= response_start:
                    continue
                
                advantage = node_advantages.get(node_id, 0.0)
                token_advantages[global_idx, response_start:response_end] = advantage
        
        sample_offset += n_leaves
    
    # Apply response_mask (filters tool tokens automatically)
    token_advantages = token_advantages * response_mask
    
    # Whiten advantages
    token_advantages = masked_whiten(token_advantages, response_mask)
    
    # Log summary
    logger.info(f"[Hierarchical GRPO] Advantage assignment complete: {monitor.get_summary()}")
    monitor.log_warnings(logger)
    
    return token_advantages


def compute_tree_aware_advantage(
    data: DataProto,
    advantage_mode: str = "grpo",
    gamma: float = 1.0,
    lam: float = 1.0,
    config: Optional[Any] = None,
) -> DataProto:
    """
    Compute advantages with tree-aware methods.
    
    This is a drop-in replacement for standard compute_advantage that
    handles tree search samples specially.
    
    Args:
        data: DataProto with tree search samples
        advantage_mode: Mode for advantage computation:
            - "standard": Standard GAE (requires critic, ignores tree structure)
            - "grpo": GRPO-style group relative advantage (leaf-level only)
            - "hierarchical_grpo": Turn-level GRPO with node completion probability (recommended)
        gamma: Discount factor (used for standard mode)
        lam: GAE lambda (used for standard mode)
        config: Algorithm config (optional, for norm_adv_by_std_in_grpo)
        
    Returns:
        DataProto with computed advantages and returns
    """
    # Extract kwargs from config if provided
    kwargs = {}
    if config:
        kwargs["norm_adv_by_std_in_grpo"] = config.get("norm_adv_by_std_in_grpo", True)
    
    mode = advantage_mode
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
    
    # GRPO and hierarchical_grpo modes don't need critic values
    if mode == "grpo":
        # GRPO uses group-relative rewards without value function (leaf-level only)
        norm_by_std = kwargs.get("norm_adv_by_std_in_grpo", True)
        advantages = compute_tree_grpo_advantage(
            data=data,
            sibling_groups=sibling_groups,
            base_advantages=None,  # Will use token_level_rewards internally
            norm_by_std=norm_by_std,
        )
        # Compute returns from cumulative rewards
        token_level_rewards = data.batch["token_level_rewards"]
        response_mask = data.batch["response_mask"]
        returns = token_level_rewards.cumsum(dim=-1) * response_mask
        
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data
    
    elif mode == "hierarchical_grpo":
        # Multi-level GRPO with node completion probability P
        norm_by_std = kwargs.get("norm_adv_by_std_in_grpo", True)
        advantages = compute_hierarchical_tree_grpo_advantage(
            data=data,
            norm_by_std=norm_by_std,
        )
        # Compute returns from cumulative rewards
        token_level_rewards = data.batch["token_level_rewards"]
        response_mask = data.batch["response_mask"]
        returns = token_level_rewards.cumsum(dim=-1) * response_mask
        
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data
    
    else:
        raise ValueError(
            f"Unknown tree advantage mode: {mode}. "
            f"Supported modes: 'standard', 'grpo', 'hierarchical_grpo'"
        )


def tree_advantage_stats(data: DataProto) -> dict:
    """
    Compute statistics about tree advantages for logging.
    
    Returns dict with metrics like:
    - advantage variance within/between sibling groups
    - tree structure stats
    """
    if not is_tree_search_batch(data):
        return {}
    
    stats = {}
    
    # Get tree metadata
    tree_metadata_list = data.non_tensor_batch.get("__tree_metadata__", [])
    if len(tree_metadata_list) > 0:
        total_leaves = sum(m.get("n_leaves", 0) for m in tree_metadata_list)
        max_depth = max(m.get("max_depth", 0) for m in tree_metadata_list)
        n_branches = tree_metadata_list[0].get("n_branches", 0) if len(tree_metadata_list) > 0 else 0
        
        stats.update({
            "tree/n_trees": len(tree_metadata_list),
            "tree/total_leaves": total_leaves,
            "tree/avg_leaves_per_tree": total_leaves / len(tree_metadata_list) if len(tree_metadata_list) > 0 else 0,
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
    
    return stats

