"""
Tree Search Configuration

独立的树搜索配置系统，不依赖 verl 的 dataclass 配置。
通过全局配置管理器在进程间共享配置。
"""

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class TreeSearchConfig:
    """树搜索配置"""
    
    # 核心树搜索参数
    enabled: bool = False
    n_branches: int = 1
    max_tree_depth: int = 1
    tree_mode: str = "full"  # 'full' or 'best_only'
    
    # SGLang server 负载均衡参数
    max_load_threshold: int = 50
    sibling_threshold: int = 2
    
    # Advantage 计算参数
    advantage_mode: str = "hierarchical_grpo"  # 'grpo' | 'hierarchical_grpo' | 'standard'
    temperature: float = 1.0
    prune_ratio: float = 0.5
    
    # Reward shaping 参数
    reward_shaping: Optional[str] = "normalize"  # 'normalize' | 'penalty' | 'bonus' | None
    
    # Batch size 管理
    max_batch_size: int = 512
    
    # Visualization 参数
    save_visualization: bool = False
    visualization_dir: Optional[str] = None
    viz_max_trees: int = 5
    viz_trigger: str = "after_advantage"  # 'after_rollout' | 'after_reward' | 'after_advantage' | 'all'
    
    # 内容显示配置
    viz_show_content: bool = True  # 是否显示节点内容（responses）
    viz_max_content_length: int = 200  # 节点内容最大显示长度（字符数）
    viz_content_keep_head: int = 100  # 截断时保留的开头字符数
    viz_content_keep_tail: int = 100  # 截断时保留的末尾字符数
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'TreeSearchConfig':
        """从字典创建"""
        return cls(**config_dict)
    
    def is_enabled(self) -> bool:
        """检查树搜索是否启用"""
        return self.enabled and self.n_branches > 1


class TreeConfigManager:
    """
    全局树搜索配置管理器
    
    使用单例模式，确保所有进程使用相同的配置。
    配置在主进程初始化后，通过数据流传递到 worker 进程。
    """
    
    _instance: Optional['TreeConfigManager'] = None
    _config: Optional[TreeSearchConfig] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def initialize(cls, config_dict: dict = None) -> None:
        """
        初始化配置管理器
        
        Args:
            config_dict: 配置字典，通常来自 Hydra config.tree_search
        """
        instance = cls()
        if config_dict is None:
            instance._config = TreeSearchConfig()
        else:
            instance._config = TreeSearchConfig.from_dict(config_dict)
        
        print(f"✓ Tree search config initialized: "
              f"enabled={instance._config.enabled}, "
              f"n_branches={instance._config.n_branches}, "
              f"max_depth={instance._config.max_tree_depth}")
    
    @classmethod
    def get_config(cls) -> TreeSearchConfig:
        """
        获取当前配置
        
        Returns:
            TreeSearchConfig 实例
        """
        instance = cls()
        if instance._config is None:
            # 如果未初始化，返回默认配置
            instance._config = TreeSearchConfig()
        return instance._config
    
    @classmethod
    def update_from_dict(cls, config_dict: dict) -> None:
        """
        从字典更新配置（用于 worker 进程）
        
        Args:
            config_dict: 配置字典
        """
        instance = cls()
        instance._config = TreeSearchConfig.from_dict(config_dict)
    
    @classmethod
    def reset(cls) -> None:
        """重置配置（主要用于测试）"""
        instance = cls()
        instance._config = None


# 便捷函数
def get_tree_config() -> TreeSearchConfig:
    """获取树搜索配置的便捷函数"""
    return TreeConfigManager.get_config()

