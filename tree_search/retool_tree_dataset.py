"""
Tree Retool Dataset - 为 tree search 定制的 retool 数据集
"""
# import sys
# import os

# 添加 retool 目录到路径
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'retool'))

from retool.retool import CustomRLHFDataset


class TreeRetoolDataset(CustomRLHFDataset):
    """
    Tree Retool Dataset - 继承自标准 retool dataset
    
    主要变化：
    1. agent_name 设置为 'tree_agent'
    2. 其他保持不变
    """
    
    def map_fn(self, row: dict, *, data_source: str = None):
        """Override to use tree_agent"""
        data = super().map_fn(row, data_source=data_source)
        # 关键：使用 tree_agent 而非 tool_agent
        data["agent_name"] = "tree_agent"
        return data
    
    def map_fn2(self, row: dict):
        """Override to use tree_agent"""
        data = super().map_fn2(row)
        # 关键：使用 tree_agent 而非 tool_agent
        data["agent_name"] = "tree_agent"
        return data

