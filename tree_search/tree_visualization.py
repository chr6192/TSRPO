"""
Tree visualization utilities - 树结构可视化工具
"""
import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from verl.protocol import DataProto

from .tree_utils import is_tree_search_batch, get_tree_statistics
from .config import get_tree_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def truncate_content(content: str, max_length: int, keep_head: int, keep_tail: int) -> str:
    """
    智能截断内容，保留开头和末尾
    
    Args:
        content: 原始内容
        max_length: 最大长度
        keep_head: 保留的开头字符数
        keep_tail: 保留的末尾字符数
        
    Returns:
        截断后的内容
    """
    if len(content) <= max_length:
        return content
    
    # 确保 keep_head + keep_tail 不超过 max_length
    total_keep = keep_head + keep_tail
    if total_keep >= max_length:
        # 按比例调整
        ratio = max_length / total_keep
        keep_head = int(keep_head * ratio)
        keep_tail = max_length - keep_head
    
    head = content[:keep_head]
    tail = content[-keep_tail:] if keep_tail > 0 else ""
    omitted = len(content) - keep_head - keep_tail
    
    return f"{head}\n... [省略 {omitted} 字符] ...\n{tail}"


def visualize_tree_structure(
    tree_metadata: dict,
    rewards: Optional[np.ndarray] = None,
    advantages: Optional[np.ndarray] = None,
    responses: Optional[list[str]] = None,
    show_content: bool = True,
    max_content_length: int = 200,
    keep_head: int = 100,
    keep_tail: int = 100,
) -> str:
    """
    可视化单个树的结构
    
    Args:
        tree_metadata: 树的元数据
        rewards: [n_leaves] 每个叶子的奖励
        advantages: [n_leaves] 每个叶子的advantage
        responses: [n_leaves] 每个叶子的response文本
        show_content: 是否显示节点内容
        max_content_length: 内容最大显示长度
        keep_head: 截断时保留的开头字符数
        keep_tail: 截断时保留的末尾字符数
        
    Returns:
        树的ASCII可视化字符串
    """
    n_leaves = tree_metadata.get("n_leaves", 0)
    max_depth = tree_metadata.get("max_depth", 0)
    n_branches = tree_metadata.get("n_branches", 2)
    sibling_groups = tree_metadata.get("sibling_groups", [])
    
    lines = []
    lines.append("=" * 80)
    lines.append(f"Tree Structure: {n_leaves} leaves, depth={max_depth}, branches={n_branches}")
    lines.append("=" * 80)
    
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
    
    # 显示详细的叶子节点内容
    if show_content and responses is not None:
        lines.append("\n" + "=" * 80)
        lines.append("Leaf Node Contents:")
        lines.append("=" * 80)
        
        for leaf_idx in range(min(n_leaves, len(responses))):
            response_text = responses[leaf_idx]
            
            # 添加叶子节点头部信息
            lines.append(f"\n┌─ Leaf {leaf_idx} " + "─" * 70)
            
            # 添加奖励和advantage
            if rewards is not None and leaf_idx < len(rewards):
                lines.append(f"│ Reward: {rewards[leaf_idx]:.4f}")
            if advantages is not None and leaf_idx < len(advantages):
                lines.append(f"│ Advantage: {advantages[leaf_idx]:.4f}")
            
            # 添加内容
            lines.append("│")
            lines.append("│ Response:")
            
            # 截断处理
            if len(response_text) > max_content_length:
                response_text = truncate_content(
                    response_text, 
                    max_content_length, 
                    keep_head, 
                    keep_tail
                )
            
            # 添加缩进
            for line in response_text.split('\n'):
                lines.append(f"│   {line}")
            
            lines.append("└" + "─" * 79)
    
    lines.append("\n" + "=" * 80)
    
    return "\n".join(lines)


def _save_tree_batch_visualization_core(
    data: DataProto,
    output_dir: str,
    filename_suffix: str,
    metadata_label: str,
    max_trees: int = 5,
    tokenizer=None,
):
    """
    核心可视化函数（内部使用）
    
    Args:
        data: DataProto with tree search results
        output_dir: 输出目录
        filename_suffix: 文件名后缀（如 "step_10" 或 "step10_after_advantage"）
        metadata_label: 元数据标签（如 "Step: 10" 或 "Prefix: step10_after_advantage"）
        max_trees: 最多可视化几棵树
        tokenizer: 用于解码 responses 的 tokenizer（可选）
    """
    if not is_tree_search_batch(data):
        logger.warning("Not a tree search batch, skipping visualization")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取配置
    tree_config = get_tree_config()
    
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
    
    # 提取 responses（如果配置启用了内容显示）
    responses_list = None
    if tree_config.viz_show_content:
        try:
            # 尝试从 non_tensor_batch 获取原始文本
            if "responses" in data.non_tensor_batch:
                responses_list = data.non_tensor_batch["responses"]
            # 或者使用 tokenizer 解码
            elif tokenizer is not None and "responses" in data.batch:
                response_ids = data.batch["responses"]
                if isinstance(response_ids, torch.Tensor):
                    response_ids = response_ids.cpu().numpy()
                responses_list = [
                    tokenizer.decode(ids, skip_special_tokens=True) 
                    for ids in response_ids
                ]
            else:
                logger.warning("Cannot extract response text: no tokenizer provided and no text in non_tensor_batch")
        except Exception as e:
            logger.warning(f"Failed to extract responses: {e}")
    
    # 为每棵树生成可视化
    visualizations = []
    
    for tree_idx, tree_metadata in enumerate(tree_metadata_list[:max_trees]):
        # 找到属于这棵树的所有样本
        tree_sample_indices = [i for i, (t_idx, _) in enumerate(sample_to_tree_map) if t_idx == tree_idx]
        
        # 提取这棵树的奖励和advantages
        tree_rewards = trajectory_rewards[tree_sample_indices] if trajectory_rewards is not None else None
        tree_advs = trajectory_advs[tree_sample_indices] if trajectory_advs is not None else None
        
        # 提取这棵树的 responses
        tree_responses = None
        if responses_list is not None:
            tree_responses = [responses_list[i] for i in tree_sample_indices]
        
        # 生成可视化
        viz = visualize_tree_structure(
            tree_metadata, 
            tree_rewards, 
            tree_advs,
            responses=tree_responses,
            show_content=tree_config.viz_show_content,
            max_content_length=tree_config.viz_max_content_length,
            keep_head=tree_config.viz_content_keep_head,
            keep_tail=tree_config.viz_content_keep_tail,
        )
        visualizations.append(f"\n\n{'#' * 80}\nTree {tree_idx}\n{'#' * 80}\n{viz}")
    
    # 保存到文件
    filename = output_path / f"tree_viz_{filename_suffix}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("Tree Search Batch Visualization\n")
        f.write(f"{metadata_label}\n")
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


def save_tree_batch_visualization(
    data: DataProto,
    output_dir: str,
    step: int = 0,
    max_trees: int = 5,
    tokenizer=None,
):
    """
    保存整个batch的树结构可视化（原有API，保持兼容）
    
    Args:
        data: DataProto with tree search results
        output_dir: 输出目录
        step: 当前训练步数
        max_trees: 最多可视化几棵树
        tokenizer: 用于解码 responses 的 tokenizer（可选）
    """
    _save_tree_batch_visualization_core(
        data=data,
        output_dir=output_dir,
        filename_suffix=f"step_{step}",
        metadata_label=f"Step: {step}",
        max_trees=max_trees,
        tokenizer=tokenizer,
    )


def visualize_batch_trees(
    data: DataProto,
    output_dir: str,
    prefix: str = "step0",
    max_trees: int = 5,
    tokenizer=None,
):
    """
    可视化整个batch的树结构（用于trainer，支持自定义前缀）
    
    Args:
        data: DataProto with tree search results
        output_dir: 输出目录
        prefix: 文件名前缀（如 "step10_after_advantage"）
        max_trees: 最多可视化几棵树
        tokenizer: 用于解码 responses 的 tokenizer（可选）
    """
    _save_tree_batch_visualization_core(
        data=data,
        output_dir=output_dir,
        filename_suffix=prefix,
        metadata_label=f"Prefix: {prefix}",
        max_trees=max_trees,
        tokenizer=tokenizer,
    )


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

