"""
Tree Retool Dataset - 为 tree search 定制的 retool 数据集
"""

# CRITICAL: Import tree_search first to apply config patching
# This ensures the patching is applied in Ray workers before verl code runs
import tree_search  # noqa: F401

from retool import CustomRLHFDataset


class TreeRetoolDataset(CustomRLHFDataset):
    """
    Tree Retool Dataset - 继承自标准 retool dataset
    
    主要变化：
    1. agent_name 设置为 'tree_agent'
    2. 其他保持不变
    """
    
    def map_fn(self, row: dict, *, data_source: str = None):
        """Override to use tree_agent"""
        data = CustomRLHFDataset.map_fn(self, row, data_source=data_source)
        # 关键：使用 tree_agent 而非 tool_agent
        data["agent_name"] = "tree_agent"
        return data
    
    def map_fn2(self, row: dict):
        """Override to use tree_agent"""
        # 显式调用父类方法而非使用 super()，避免多进程序列化问题
        data = CustomRLHFDataset.map_fn2(self, row)
        # 关键：使用 tree_agent 而非 tool_agent
        data["agent_name"] = "tree_agent"
        return data

