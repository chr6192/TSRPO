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
Tree search utilities - 树结构信息提取和处理工具
"""
import logging
import os

import numpy as np
import torch

from verl.protocol import DataProto

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def is_tree_search_batch(data: DataProto) -> bool:
    """检查 DataProto 是否包含树搜索样本"""
    return "__is_tree_search__" in data.non_tensor_batch and \
           data.non_tensor_batch["__is_tree_search__"][0]


def get_sibling_groups(data: DataProto) -> list[list[int]]:
    """
    从树搜索 batch 中提取兄弟组
    
    Returns:
        兄弟组列表，每组包含共享同一父节点的样本索引
    """
    if not is_tree_search_batch(data):
        return []
    
    # 收集所有树的兄弟组
    all_sibling_groups = []
    sample_offset = 0
    
    tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
    
    for tree_metadata in tree_metadata_list:
        sibling_groups = tree_metadata.get("sibling_groups", [])
        
        # 调整索引偏移
        for group in sibling_groups:
            adjusted_group = [idx + sample_offset for idx in group]
            all_sibling_groups.append(adjusted_group)
        
        # 更新偏移量
        n_leaves = tree_metadata.get("n_leaves", 0)
        sample_offset += n_leaves
    
    return all_sibling_groups


def get_tree_depths(data: DataProto) -> np.ndarray:
    """
    获取每个样本的树深度
    
    Returns:
        depths: [batch_size] 每个样本的深度
    """
    if not is_tree_search_batch(data):
        return np.zeros(len(data.batch), dtype=np.int32)
    
    tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
    sample_to_tree_map = data.non_tensor_batch["__sample_to_tree_map__"]
    
    depths = []
    for tree_idx, leaf_idx in sample_to_tree_map:
        tree_metadata = tree_metadata_list[tree_idx]
        # 从 leaf_ids 获取深度信息（如果有）
        # 简化版本：使用 max_depth 作为所有叶子的深度
        depths.append(tree_metadata.get("max_depth", 0))
    
    return np.array(depths, dtype=np.int32)


def apply_depth_aware_reward_shaping(
    data: DataProto,
    mode: str = "normalize",
    base_reward: float = 0.0,
) -> DataProto:
    """
    应用深度感知的 reward shaping，避免深度偏差
    
    Args:
        data: DataProto with tree search samples
        mode: Shaping mode:
            - "normalize": 按深度归一化
            - "penalty": 对深度施加惩罚
            - "bonus": 对较浅路径给予奖励
        base_reward: 基础奖励（用于 normalize 模式）
        
    Returns:
        DataProto with shaped rewards
    """
    if not is_tree_search_batch(data):
        return data
    
    depths = get_tree_depths(data)
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    # 计算每个样本的总奖励
    trajectory_rewards = (token_level_rewards * response_mask).sum(dim=-1)  # [batch_size]
    
    if mode == "normalize":
        # 按深度归一化：deeper paths 的奖励除以深度
        # 防止因为更多工具调用而自动获得更高奖励
        depth_tensor = torch.tensor(depths, dtype=torch.float32, device=token_level_rewards.device)
        depth_factor = torch.clamp(depth_tensor, min=1.0)  # 避免除0
        
        # 归一化奖励
        normalized_rewards = trajectory_rewards / depth_factor
        
        # 重新分配到 token level（均匀分配）
        # 找到每个样本的最后一个非 padding token
        seq_lengths = response_mask.sum(dim=-1)  # [batch_size]
        
        shaped_token_rewards = token_level_rewards.clone()
        for i in range(len(depths)):
            if seq_lengths[i] > 0:
                # 将归一化后的奖励放在最后一个 token
                last_token_idx = int(seq_lengths[i]) - 1
                shaped_token_rewards[i, last_token_idx] = normalized_rewards[i]
                # 清除其他位置的奖励（如果有）
                shaped_token_rewards[i, :last_token_idx] = 0.0
        
        data.batch["token_level_rewards"] = shaped_token_rewards
        
        logger.info(
            f"Depth-aware normalization: "
            f"avg_depth={depths.mean():.2f}, "
            f"avg_reward_before={trajectory_rewards.mean().item():.3f}, "
            f"avg_reward_after={(shaped_token_rewards * response_mask).sum(-1).mean().item():.3f}"
        )
    
    elif mode == "penalty":
        # 对深度施加惩罚
        depth_penalty_per_level = 0.05  # 每增加一层深度，惩罚 5%
        depth_tensor = torch.tensor(depths, dtype=torch.float32, device=token_level_rewards.device)
        penalty_factor = 1.0 - depth_penalty_per_level * (depth_tensor - 1.0)
        penalty_factor = torch.clamp(penalty_factor, min=0.5, max=1.0)
        
        # 应用惩罚
        shaped_token_rewards = token_level_rewards * penalty_factor.unsqueeze(1)
        data.batch["token_level_rewards"] = shaped_token_rewards
        
        logger.info(
            f"Depth penalty applied: "
            f"avg_penalty_factor={penalty_factor.mean().item():.3f}"
        )
    
    elif mode == "bonus":
        # 对较浅路径给予奖励
        min_depth = max(depths.min(), 1)
        depth_tensor = torch.tensor(depths, dtype=torch.float32, device=token_level_rewards.device)
        bonus_factor = float(min_depth) / depth_tensor
        bonus_factor = torch.clamp(bonus_factor, min=1.0, max=2.0)
        
        # 应用奖励
        shaped_token_rewards = token_level_rewards * bonus_factor.unsqueeze(1)
        data.batch["token_level_rewards"] = shaped_token_rewards
        
        logger.info(
            f"Depth bonus applied: "
            f"avg_bonus_factor={bonus_factor.mean().item():.3f}"
        )
    
    else:
        raise ValueError(f"Unknown reward shaping mode: {mode}")
    
    return data


def get_tree_statistics(data: DataProto) -> dict:
    """获取树结构统计信息用于监控和调试"""
    if not is_tree_search_batch(data):
        return {}
    
    stats = data.non_tensor_batch.get("__tree_stats__", {})
    
    # 添加更多统计信息
    tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
    sibling_groups = get_sibling_groups(data)
    
    # 计算兄弟组大小分布
    sibling_sizes = [len(group) for group in sibling_groups]
    
    extended_stats = {
        **stats,
        "n_sibling_groups": len(sibling_groups),
        "avg_siblings_per_group": np.mean(sibling_sizes) if sibling_sizes else 0,
        "min_siblings": min(sibling_sizes) if sibling_sizes else 0,
        "max_siblings": max(sibling_sizes) if sibling_sizes else 0,
    }
    
    return extended_stats

