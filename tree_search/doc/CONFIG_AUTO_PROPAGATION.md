# Tree Search 配置自动传播机制

## 问题背景

训练时发现所有树都只有1个叶子节点，但配置文件中设置的是`n_branches=2, max_tree_depth=2`（应该产生4个叶子）。

### 根本原因

**Ray进程隔离导致配置丢失**：
1. 主进程中初始化了`TreeConfigManager.initialize(tree_config_dict)`
2. Ray worker进程是独立进程，不继承主进程的全局变量
3. Worker进程中`TreeAgentLoop.init_class()`调用`get_tree_config()`时，TreeConfigManager未初始化，返回默认值`n_branches=1`

## 解决方案：自动配置传播

### 核心思路

**利用Ray的config自动序列化机制**：
- `config`对象会被Ray自动序列化并传递到所有worker进程
- 在`TreeAgentLoop.init_class()`中直接从`config.tree_search`读取并初始化TreeConfigManager
- 无需在主进程和worker进程分别手动初始化

### 代码修改

#### 1. TreeAgentLoop.init_class() - 统一入口

```python
# tree_agent_loop.py

@classmethod
def init_class(cls, config, tokenizer, processor, **kwargs):
    # ... 其他初始化 ...
    
    # Tree-specific parameters - directly from config
    from tree_search.config import TreeConfigManager
    from omegaconf import OmegaConf
    
    if hasattr(config, 'tree_search') and config.tree_search:
        # Initialize TreeConfigManager from config (works in both main and worker processes)
        tree_config_dict = OmegaConf.to_container(config.tree_search, resolve=True)
        TreeConfigManager.initialize(tree_config_dict)
        
        cls.n_branches = config.tree_search.get('n_branches', 1)
        cls.max_tree_depth = config.tree_search.get('max_tree_depth', 1)
        cls.tree_mode = config.tree_search.get('tree_mode', 'full')
        logger.info(f"[TreeAgentLoop.init_class] Initialized tree config: "
                   f"n_branches={cls.n_branches}, max_tree_depth={cls.max_tree_depth}")
    else:
        TreeConfigManager.initialize()
        cls.n_branches = 1
        cls.max_tree_depth = 1
        cls.tree_mode = 'full'
        logger.warning("[TreeAgentLoop.init_class] No config.tree_search found, using defaults")
```

#### 2. main_tree_ppo.py - 移除手动初始化

```python
# main_tree_ppo.py

@hydra.main(...)
def main(config: DictConfig):
    """
    Note:
        TreeConfigManager initialization is automatically handled in TreeAgentLoop.init_class()
        when workers are initialized. No manual initialization needed here.
    """
    # 移除了 TreeConfigManager.initialize(tree_config_dict)
    
    # 只需要设置 agent_loop_config_path
    config.actor_rollout_ref.rollout.agent.agent_loop_config_path = tree_agent_config_path
    run_tree_ppo(config)
```

#### 3. tree_advantage.py - 修复单叶子树处理

```python
# tree_advantage.py

# Handle single-leaf trees: use reward as advantage (no siblings to compare)
if not hierarchical_groups:
    if n_leaves == 1:
        logger.debug(f"[Hierarchical GRPO] Tree {tree_idx} has single leaf, using reward as advantage")
        leaf_global_idx = sample_offset
        token_len = int(response_mask[leaf_global_idx].sum().item())
        if token_len > 0:
            # Directly use outcome reward as advantage
            token_advantages[leaf_global_idx, :token_len] = outcome_rewards[leaf_global_idx]
            monitor.total_leaves += 1
        sample_offset += 1
        continue
    else:
        # Multi-leaf tree without hierarchical_groups = real metadata issue
        logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} has {n_leaves} leaves but missing hierarchical_groups")
        sample_offset += n_leaves
        monitor.record_skipped_tree()
        continue
```

## 优势

### ✅ 统一初始化点
- 配置只在一处初始化（`TreeAgentLoop.init_class()`）
- 主进程和worker进程自动使用相同逻辑

### ✅ 参数修改简单
- 修改启动脚本中的`+tree_search.n_branches=X`即可
- 自动传播到所有worker，无需手动同步

### ✅ 代码简洁
- 移除了主进程的手动初始化代码
- 不需要在worker的`__init__`中重复初始化

### ✅ 容错性强
- 如果`config.tree_search`不存在，自动使用默认值
- 单叶子树正确处理（不再误报"missing metadata"）

## 配置流程

```
1. 启动脚本设置 Hydra 参数
   ↓
   +tree_search.enabled=true
   +tree_search.n_branches=2
   +tree_search.max_tree_depth=2

2. Hydra 构建 config 对象
   ↓
   config.tree_search = {enabled: true, n_branches: 2, ...}

3. Ray 创建 TreeAgentLoopWorker
   ↓
   传递 config 对象（自动序列化）

4. Worker 首次调用 TreeAgentLoop.init_class(config)
   ↓
   从 config.tree_search 读取并初始化 TreeConfigManager

5. 其他组件调用 get_tree_config()
   ↓
   返回已初始化的配置
```

## 验证

### 预期日志

```
[TreeAgentLoop.init_class] Initialized tree config: n_branches=2, max_tree_depth=2
[TreeAgentLoop._expand_layer] Expanding 1 nodes with n_branches=2
[TreeAgentLoop._expand_layer] Created 2 expansion tasks
[TreeAgentLoop._expand_layer] Expanding 2 nodes with n_branches=2
[TreeAgentLoop._expand_layer] Created 4 expansion tasks
[Hierarchical GRPO] Tree 0: n_leaves=4
```

### 检查配置生效

```bash
# 日志中搜索
grep "Initialized tree config" <log_file>
grep "n_leaves=" <log_file>

# 应该看到：
# - n_branches=2（而不是1）
# - n_leaves=4（而不是1）
```

## 遗留说明

- **TreeConfigManager 保留**：其他组件（如`tree_server_manager`, `tree_visualization`）仍然使用`get_tree_config()`，保持向后兼容
- **延迟初始化**：第一次调用`TreeAgentLoop.init_class()`时才初始化，支持多worker并发
- **线程安全**：TreeConfigManager使用单例模式，每个进程只初始化一次

## 相关文件

- `tree_search/tree_agent_loop.py` - 统一初始化入口
- `tree_search/main_tree_ppo.py` - 移除手动初始化
- `tree_search/tree_advantage.py` - 单叶子树处理
- `tree_search/config.py` - TreeConfigManager定义

## 日期

2025-11-03

