"""
Main Tree PPO Trainer - 包装标准 PPO trainer 以支持 tree rollout

使用方式：
    python -m tree_search.main_tree_ppo [标准 verl 参数...]
    
或者修改脚本直接使用 verl.trainer.main_ppo，
通过 monkey patching 注入 tree-specific 逻辑。
"""
import logging
import sys
from functools import wraps

import hydra
from omegaconf import DictConfig

# ========== 第一步：注入配置支持 ==========
from tree_search import inject_tree_config_support
inject_tree_config_support()

# Monkey patch 策略：在 import verl.trainer.main_ppo 之前注入我们的逻辑
def patch_agent_loop_worker():
    """Patch AgentLoopWorker 创建逻辑"""
    from verl.experimental.agent_loop import agent_loop as agent_loop_module
    from tree_search.tree_worker import TreeAgentLoopWorker
    
    # 保存原始类
    original_AgentLoopWorker = agent_loop_module.AgentLoopWorker
    
    def create_worker_wrapper(original_init):
        """包装 __init__ 以检测 tree config"""
        @wraps(original_init)
        def wrapped_init(self, config, *args, **kwargs):
            # 检查是否启用树搜索
            multi_turn_config = config.actor_rollout_ref.rollout.multi_turn
            n_branches = multi_turn_config.get('n_branches', 1)
            
            if n_branches > 1:
                # 使用 TreeAgentLoopWorker 替换
                logging.info(f"Using TreeAgentLoopWorker (n_branches={n_branches})")
                TreeAgentLoopWorker.__init__(self, config, *args, **kwargs)
            else:
                # 使用标准 AgentLoopWorker
                original_init(self, config, *args, **kwargs)
        
        return wrapped_init
    
    # 替换 __init__
    agent_loop_module.AgentLoopWorker.__init__ = create_worker_wrapper(
        agent_loop_module.AgentLoopWorker.__init__
    )


def patch_compute_advantage():
    """Patch advantage 计算逻辑"""
    from verl.trainer.ppo import ray_trainer
    from tree_search.tree_trainer_wrapper import compute_tree_advantage_wrapper
    
    # 保存原始函数
    original_compute_advantage = ray_trainer.compute_advantage
    
    def wrapped_compute_advantage(data, *args, **kwargs):
        """包装 compute_advantage 以支持 tree-aware"""
        # 尝试使用 tree advantage wrapper
        config = kwargs.get('config', None)
        if config:
            return compute_tree_advantage_wrapper(
                data,
                args[0] if args else kwargs.get('adv_estimator', 'gae'),
                args[1] if len(args) > 1 else kwargs.get('gamma', 1.0),
                args[2] if len(args) > 2 else kwargs.get('lam', 1.0),
                config=config,
                **kwargs
            )
        else:
            # Fallback 到原始函数
            return original_compute_advantage(data, *args, **kwargs)
    
    # 替换函数
    ray_trainer.compute_advantage = wrapped_compute_advantage


def patch_metrics_logging():
    """Patch metrics 记录以添加 tree statistics"""
    from verl.trainer.ppo import ray_trainer
    from tree_search.tree_trainer_wrapper import log_tree_metrics_wrapper
    
    # 这个比较复杂，需要在 fit() 方法中添加
    # 暂时跳过，可以通过在 fit() 内部调用 log_tree_metrics_wrapper 实现
    pass


def main(cfg: DictConfig):
    """Main entry point"""
    # 应用 patches
    logging.info("Applying tree search patches...")
    patch_agent_loop_worker()
    patch_compute_advantage()
    
    # 导入并运行标准 trainer
    from verl.trainer import main_ppo
    
    # 调用标准 main_ppo
    main_ppo.main(cfg)


@hydra.main(config_path=None, config_name=None, version_base=None)
def hydra_main(cfg: DictConfig):
    """Hydra entry point"""
    main(cfg)


if __name__ == "__main__":
    hydra_main()

