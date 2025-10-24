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
Tree visualization utilities - 树结构可视化工具
"""
import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

from verl.protocol import DataProto

from .tree_utils import is_tree_search_batch, get_tree_statistics

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def visualize_tree_structure(
    tree_metadata: dict,
    rewards: Optional[np.ndarray] = None,
    advantages: Optional[np.ndarray] = None,
) -> str:
    """
    可视化单个树的结构
    
    Args:
        tree_metadata: 树的元数据
        rewards: [n_leaves] 每个叶子的奖励
        advantages: [n_leaves] 每个叶子的advantage
        
    Returns:
        树的ASCII可视化字符串
    """
    n_leaves = tree_metadata.get("n_leaves", 0)
    max_depth = tree_metadata.get("max_depth", 0)
    n_branches = tree_metadata.get("n_branches", 2)
    sibling_groups = tree_metadata.get("sibling_groups", [])
    
    lines = []
    lines.append("=" * 60)
    lines.append(f"Tree Structure: {n_leaves} leaves, depth={max_depth}, branches={n_branches}")
    lines.append("=" * 60)
    
    # 显示兄弟组结构
    lines.append("\nSibling Groups:")
    for group_idx, group in enumerate(sibling_groups):
        group_info = f"  Group {group_idx}: leaves {group}"
        
        if rewards is not None:
            group_rewards = [rewards[i] for i in group if i < len(rewards)]
            if group_rewards:
                group_info += f" | rewards: {[f'{r:.3f}' for r in group_rewards]}"
        
        if advantages is not None:
            group_advs = [advantages[i] for i in group if i < len(advantages)]
            if group_advs:
                group_info += f" | advs: {[f'{a:.3f}' for a in group_advs]}"
        
        lines.append(group_info)
    
    # 简单的树形图
    lines.append("\nTree Diagram:")
    lines.append("    Root")
    lines.append("     |")
    
    # 显示分支（简化版）
    if sibling_groups:
        for group_idx, group in enumerate(sibling_groups):
            indent = "  " * (group_idx + 1)
            branch_str = f"{indent}├── Branch {group_idx} ({len(group)} leaves)"
            lines.append(branch_str)
            
            # 显示该组的叶子
            for leaf_idx in group[:3]:  # 只显示前3个
                reward_str = f" [R={rewards[leaf_idx]:.3f}]" if rewards is not None and leaf_idx < len(rewards) else ""
                adv_str = f" [A={advantages[leaf_idx]:.3f}]" if advantages is not None and leaf_idx < len(advantages) else ""
                lines.append(f"{indent}│   └── Leaf {leaf_idx}{reward_str}{adv_str}")
            
            if len(group) > 3:
                lines.append(f"{indent}│   └── ... and {len(group) - 3} more")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


def save_tree_batch_visualization(
    data: DataProto,
    output_dir: str,
    step: int = 0,
    max_trees: int = 5,
):
    """
    保存整个batch的树结构可视化
    
    Args:
        data: DataProto with tree search results
        output_dir: 输出目录
        step: 当前训练步数
        max_trees: 最多可视化几棵树
    """
    if not is_tree_search_batch(data):
        logger.warning("Not a tree search batch, skipping visualization")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
    sample_to_tree_map = data.non_tensor_batch["__sample_to_tree_map__"]
    
    # 提取奖励和advantages
    token_level_rewards = data.batch.get("token_level_rewards")
    response_mask = data.batch.get("response_mask")
    advantages = data.batch.get("advantages")
    
    # 计算每个样本的总奖励
    if token_level_rewards is not None and response_mask is not None:
        trajectory_rewards = (token_level_rewards * response_mask).sum(dim=-1).cpu().numpy()
    else:
        trajectory_rewards = None
    
    if advantages is not None and response_mask is not None:
        trajectory_advs = (advantages * response_mask).sum(dim=-1).cpu().numpy()
    else:
        trajectory_advs = None
    
    # 为每棵树生成可视化
    visualizations = []
    
    for tree_idx, tree_metadata in enumerate(tree_metadata_list[:max_trees]):
        # 找到属于这棵树的所有样本
        tree_sample_indices = [i for i, (t_idx, _) in enumerate(sample_to_tree_map) if t_idx == tree_idx]
        
        # 提取这棵树的奖励和advantages
        tree_rewards = trajectory_rewards[tree_sample_indices] if trajectory_rewards is not None else None
        tree_advs = trajectory_advs[tree_sample_indices] if trajectory_advs is not None else None
        
        # 生成可视化
        viz = visualize_tree_structure(tree_metadata, tree_rewards, tree_advs)
        visualizations.append(f"\n\n{'#' * 60}\nTree {tree_idx}\n{'#' * 60}\n{viz}")
    
    # 保存到文件
    filename = output_path / f"tree_viz_step_{step}.txt"
    with open(filename, "w") as f:
        f.write("Tree Search Batch Visualization\n")
        f.write(f"Step: {step}\n")
        f.write(f"Total trees: {len(tree_metadata_list)}\n")
        f.write(f"Total samples: {len(sample_to_tree_map)}\n\n")
        
        # 写入统计信息
        stats = get_tree_statistics(data)
        f.write("Statistics:\n")
        f.write(json.dumps(stats, indent=2))
        f.write("\n\n")
        
        # 写入树可视化
        f.write("\n".join(visualizations))
    
    logger.info(f"Saved tree visualization to {filename}")


def log_tree_statistics(data: DataProto, prefix: str = "train") -> dict:
    """
    记录树统计信息到日志
    
    Returns:
        统计信息字典（用于 wandb/swanlab）
    """
    if not is_tree_search_batch(data):
        return {}
    
    stats = get_tree_statistics(data)
    
    # 添加前缀
    prefixed_stats = {f"{prefix}/{k}": v for k, v in stats.items()}
    
    # 打印摘要
    logger.info(
        f"Tree statistics: "
        f"n_trees={stats.get('n_trees', 0)}, "
        f"avg_leaves={stats.get('avg_leaves_per_tree', 0):.1f}, "
        f"max_depth={stats.get('max_depth', 0)}"
    )
    
    return prefixed_stats


def create_tree_summary_html(
    data: DataProto,
    output_dir: str,
    step: int = 0,
):
    """
    创建HTML格式的树结构摘要（用于更好的可视化）
    
    TODO: 未来可以使用 D3.js 或其他库创建交互式可视化
    """
    if not is_tree_search_batch(data):
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    stats = get_tree_statistics(data)
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Tree Search Visualization - Step {step}</title>
        <style>
            body {{ font-family: monospace; margin: 20px; }}
            .stats {{ background-color: #f0f0f0; padding: 10px; margin: 10px 0; }}
            .tree {{ border: 1px solid #ccc; padding: 10px; margin: 10px 0; }}
        </style>
    </head>
    <body>
        <h1>Tree Search Visualization</h1>
        <p>Training Step: {step}</p>
        
        <div class="stats">
            <h2>Statistics</h2>
            <pre>{json.dumps(stats, indent=2)}</pre>
        </div>
        
        <p>For detailed tree structures, see the corresponding .txt file.</p>
    </body>
    </html>
    """
    
    filename = output_path / f"tree_viz_step_{step}.html"
    with open(filename, "w") as f:
        f.write(html_content)
    
    logger.info(f"Saved HTML summary to {filename}")

