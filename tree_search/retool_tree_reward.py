"""
Tree Retool Reward - 深度感知的 retool 奖励函数
"""

# CRITICAL: Import tree_search first to apply config patching
# This ensures the patching is applied in Ray workers before verl code runs
import tree_search  # noqa: F401

from retool import compute_score as retool_compute_score


def compute_tree_score(data_source, solution_str, ground_truth, extra_info):
    """
    Tree-aware retool score computation
    
    与标准 retool 相比的主要变化：
    1. 深度归一化：避免因更多工具调用而自动获得更高奖励
    2. 更平衡的工具调用奖励
    """
    # 调用原始 retool compute_score
    result = retool_compute_score(data_source, solution_str, ground_truth, extra_info)
    
    # 获取转折点数（工具调用次数）
    num_turns = extra_info.get("num_turns", 2)
    
    # 对于树搜索，我们希望：
    # 1. 正确答案得到高奖励（无论深度）
    # 2. 错误答案的工具调用奖励更保守
    # 3. 避免过深的路径仅因深度就获得奖励
    
    if result["score"] < 0:
        # 错误答案：给予小的工具调用奖励
        # 但不要让它超过某个阈值，避免深度偏差
        tool_call_reward = min((num_turns - 2) / 2 * 0.05, 0.2)
        result["score"] = max(-1.0, result["score"] + tool_call_reward)
    else:
        # 正确答案：保持原有奖励，不需要深度惩罚
        # 因为我们希望鼓励找到正确答案，无论经过多少步
        pass
    
    if result["pred"] is None:
        result["pred"] = ""
    
    # 添加深度信息用于后续分析
    result["depth"] = (num_turns - 1) // 2  # 估计树深度
    
    return result

