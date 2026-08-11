# Tree Search 配置指南

## 概述

树搜索配置系统通过独立的配置命名空间管理所有树搜索相关参数，完全不依赖 verl 的配置系统，避免修改 verl 源代码。

## 配置结构

### YAML 配置格式

```yaml
# 树搜索配置（独立命名空间）
tree_search:
  enabled: true
  n_branches: 3
  max_tree_depth: 3
  tree_mode: "full"
  max_load_threshold: 50
  sibling_threshold: 2
  advantage_mode: "grpo"
  temperature: 1.0
  prune_ratio: 0.5
  reward_shaping: "normalize"
  max_batch_size: 512
  save_visualization: true
  visualization_dir: "/path/to/viz"
  viz_max_trees: 5

# verl 的标准配置保持不变
actor_rollout_ref:
  rollout:
    multi_turn:
      enable: true
      max_user_turns: 8
```

### 配置类

```python
@dataclass
class TreeSearchConfig:
    """树搜索配置"""
    enabled: bool = False
    n_branches: int = 1
    max_tree_depth: int = 1
    tree_mode: str = "full"
    # ... 其他字段
    
    def is_enabled(self) -> bool:
        """检查树搜索是否启用"""
        return self.enabled and self.n_branches > 1
```

### 配置管理器

```python
class TreeConfigManager:
    """全局配置管理器（单例模式）"""
    
    @classmethod
    def initialize(cls, config_dict: dict = None):
        """初始化配置"""
        
    @classmethod
    def get_config(cls) -> TreeSearchConfig:
        """获取当前配置"""
```

## 使用方法

### 1. 命令行配置

```bash
python -m tree_search.main_tree_ppo \
    tree_search.enabled=true \
    tree_search.n_branches=3 \
    tree_search.max_tree_depth=3 \
    tree_search.tree_mode=full \
    tree_search.advantage_mode=grpo \
    tree_search.reward_shaping=normalize \
    [其他 verl 参数...]
```

### 2. 在代码中使用

#### 方式 1：通过管理器

```python
from tree_search import TreeConfigManager

config = TreeConfigManager.get_config()
n_branches = config.n_branches
```

#### 方式 2：便捷函数

```python
from tree_search import get_tree_config

config = get_tree_config()
if config.is_enabled():
    # 树搜索已启用
    n_branches = config.n_branches
    max_depth = config.max_tree_depth
```

### 3. 在组件中使用

```python
from tree_search.config import get_tree_config

class MyComponent:
    @classmethod
    def init_class(cls, **kwargs):
        tree_config = get_tree_config()
        cls.n_branches = tree_config.n_branches
        cls.max_tree_depth = tree_config.max_tree_depth
```

## 配置参数详解

### 核心参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否启用树搜索 |
| `n_branches` | int | 1 | 每个节点的分支数 |
| `max_tree_depth` | int | 1 | 树的最大深度 |
| `tree_mode` | str | "full" | 树搜索模式 |

**推荐配置：**
- 小规模实验：`n_branches=2`, `max_tree_depth=2`
- 中等规模：`n_branches=3`, `max_tree_depth=2`
- 大规模实验：`n_branches=3`, `max_tree_depth=3`

### Server 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_load_threshold` | int | 50 | Server 负载阈值 |
| `sibling_threshold` | int | 2 | 兄弟节点分配阈值 |

这些参数控制 TreeAwareLLMServerManager 的行为，影响 prefix sharing 效率。

### Advantage 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `advantage_mode` | str | "grpo" | Advantage 计算模式 |
| `temperature` | float | 1.0 | 温度参数 |
| `prune_ratio` | float | 0.5 | 剪枝比例 |

**Advantage 模式说明：**
- `grpo`（推荐）：GRPO-style 兄弟节点相对 advantage
- `relative`：相对于兄弟平均值的 advantage
- `standard`：标准 GAE advantage（无树感知）

### Reward Shaping 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `reward_shaping` | str | "normalize" | Reward shaping 方式 |

**Shaping 模式说明：**
- `normalize`：按深度归一化，避免深度偏差
- `penalty`：对深层路径施加惩罚
- `bonus`：对浅层路径给予奖励
- `null` 或 `None`：不进行 reward shaping

### Batch 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_batch_size` | int | 512 | 最大 batch size |

树搜索会扩展 batch size：

```
实际 batch size = train_batch_size × n_branches^max_tree_depth
```

**示例：**
- `train_batch_size=32, n_branches=3, max_tree_depth=2` → 实际 batch size ≈ 288
- `train_batch_size=16, n_branches=3, max_tree_depth=3` → 实际 batch size ≈ 432

### Visualization 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `save_visualization` | bool | false | 是否保存可视化 |
| `visualization_dir` | str | None | 可视化保存目录 |
| `viz_max_trees` | int | 5 | 最多可视化树的数量 |

**示例配置：**

```bash
tree_search.save_visualization=true \
tree_search.visualization_dir=/path/to/output \
tree_search.viz_max_trees=10
```

## 配置示例

### 完整训练配置

```bash
python -m tree_search.main_tree_ppo \
    # 树搜索配置
    tree_search.enabled=true \
    tree_search.n_branches=3 \
    tree_search.max_tree_depth=2 \
    tree_search.tree_mode=full \
    tree_search.max_load_threshold=50 \
    tree_search.sibling_threshold=2 \
    tree_search.advantage_mode=grpo \
    tree_search.temperature=1.0 \
    tree_search.reward_shaping=normalize \
    tree_search.max_batch_size=512 \
    tree_search.save_visualization=true \
    tree_search.visualization_dir=/path/to/viz \
    # verl 标准配置
    data.train_batch_size=32 \
    actor_rollout_ref.rollout.multi_turn.enable=true \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=8 \
    actor_rollout_ref.model.path=/path/to/model \
    ...
```

### 禁用树搜索

#### 方式 1：设置 enabled=false

```bash
python -m tree_search.main_tree_ppo \
    tree_search.enabled=false \
    ...
```

#### 方式 2：使用标准 verl 入口

```bash
python -m verl.trainer.main_ppo \
    ...
```

## 配置流程

```
1. 主进程启动
   ↓
2. main_tree_ppo.py 解析 Hydra 配置
   ↓
3. TreeConfigManager.initialize(config.tree_search)
   ↓
4. 配置存储在全局单例中
   ↓
5. Worker 进程启动
   ↓
6. Worker 中的组件通过 get_tree_config() 获取配置
   ↓
7. 所有进程使用相同的配置
```

## 添加新参数

### 步骤 1：更新配置类

```python
# tree_search/config.py

@dataclass
class TreeSearchConfig:
    # ... 现有字段 ...
    
    # 新字段
    your_new_param: int = 42
```

### 步骤 2：在训练脚本中使用

```bash
python -m tree_search.main_tree_ppo \
    tree_search.your_new_param=100 \
    ...
```

### 步骤 3：在代码中访问

```python
from tree_search import get_tree_config

config = get_tree_config()
value = config.your_new_param
```

## 优势

### 相比修改 verl 源代码

| 方面 | 修改 verl | 独立配置命名空间 |
|------|-----------|------------------|
| **代码复杂度** | 需要理解 verl 内部结构 | 直接读取配置 |
| **稳定性** | 依赖 verl 版本 | 完全独立 |
| **维护成本** | 需要跟踪 verl 变化 | 无需关注 verl 更新 |
| **调试难度** | 可能影响 verl 其他功能 | 隔离清晰 |

### 核心优势

1. ✅ **完全解耦**：不依赖 verl 的配置系统
2. ✅ **类型安全**：使用 dataclass 定义配置
3. ✅ **易于扩展**：添加新参数只需修改 TreeSearchConfig
4. ✅ **清晰的职责分离**：树搜索配置与 verl 配置分离
5. ✅ **易于测试**：配置管理器可独立测试

## 验证配置

在代码中验证配置是否生效：

```python
from tree_search import get_tree_config

config = get_tree_config()
print(f"Tree search enabled: {config.is_enabled()}")
print(f"Branches: {config.n_branches}")
print(f"Max depth: {config.max_tree_depth}")
print(f"Advantage mode: {config.advantage_mode}")
print(f"Reward shaping: {config.reward_shaping}")
```

