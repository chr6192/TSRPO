# Tree Search for TSRPO

基于树结构的多轮对话采样系统，用于增强 RL 训练中的探索能力。

## 核心特性

- **BFS 树展开**：每个节点生成多个分支，形成完整搜索树
- **Prefix Sharing**：利用 SGLang 的前缀共享机制提升效率
- **树感知 Advantage**：GRPO-style 兄弟节点相对 advantage 计算
- **深度感知 Reward Shaping**：避免树深度带来的奖励偏差
- **独立配置系统**：不修改 verl 源代码，通过独立配置命名空间管理

## 快速开始

### 基本训练

```bash
cd /Users/chr/Dev/TSRPO

# 使用树搜索训练脚本
bash tree_search/run_qwen2_7b_dapo_tree.sh
```

### 自定义配置

```bash
python -m tree_search.main_tree_ppo \
    tree_search.enabled=true \
    tree_search.n_branches=3 \
    tree_search.max_tree_depth=2 \
    data.train_batch_size=32 \
    actor_rollout_ref.model.path=/path/to/model \
    [其他 verl 标准参数...]
```

## 架构概述

```
Dataset (tree_agent)
    ↓
TreeAgentLoop (BFS 树展开)
    ↓
多条叶子轨迹 + 树结构元数据
    ↓
展平为标准 batch 格式（携带树元数据）
    ↓
Reward 计算
    ↓
Depth-aware Reward Shaping（可选）
    ↓
Tree-aware Advantage（GRPO/Relative）
    ↓
Policy Update
    ↓
Tree Visualization（可选）
```

## 核心组件

### TreeAgentLoop
- 注册为 `tree_agent`，通过 dataset 中的 `agent_name` 触发
- BFS 方式展开树结构，每个节点产生 `n_branches` 个分支
- 支持最大深度 `max_tree_depth` 控制
- 返回所有叶子轨迹和树结构元数据

### TreeConfigManager
- 单例模式的全局配置管理器
- 独立的配置命名空间（`tree_search.*`）
- 不依赖 verl 的配置系统

### Tree-aware Advantage
- **GRPO mode**（推荐）：兄弟节点间的相对 advantage
- **Relative mode**：相对于兄弟平均值的 advantage
- **Standard mode**：标准 GAE advantage（无树感知）

### TreeAwareLLMServerManager
- 智能服务器调度策略
- 兄弟节点分配到同一 server，利用 prefix caching
- 负载均衡和阈值控制

### Visualization
- ASCII 树形图展示
- 奖励和 advantage 分布
- HTML 摘要报告

## 配置参数

### 核心参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否启用树搜索 |
| `n_branches` | int | 1 | 每个节点的分支数（推荐 2-4） |
| `max_tree_depth` | int | 1 | 树的最大深度（推荐 2-3） |
| `tree_mode` | str | "full" | 树搜索模式 |

### Advantage 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `advantage_mode` | str | "grpo" | Advantage 计算模式 |
| `temperature` | float | 1.0 | 温度参数（relative mode） |
| `prune_ratio` | float | 0.5 | 剪枝比例（pruned mode） |

### Reward Shaping 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `reward_shaping` | str | "normalize" | Reward shaping 方式 |

### Server 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_load_threshold` | int | 50 | Server 负载阈值 |
| `sibling_threshold` | int | 2 | 兄弟节点分配阈值 |

### Batch 和可视化参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_batch_size` | int | 512 | 最大 batch size（预警用） |
| `save_visualization` | bool | false | 是否保存可视化 |
| `visualization_dir` | str | None | 可视化保存目录 |
| `viz_max_trees` | int | 5 | 最多可视化树的数量 |

## Batch Size 计算

树搜索会扩展 batch size：

```
实际 batch size ≈ train_batch_size × n_branches^max_tree_depth
```

### 配置建议

| train_batch_size | n_branches | max_tree_depth | 实际 batch size |
|------------------|------------|----------------|-----------------|
| 32               | 2          | 2              | ~128            |
| 32               | 3          | 2              | ~288            |
| 16               | 3          | 3              | ~432            |
| 32               | 4          | 2              | ~512            |

## 数据流

### 1. Dataset 输出
```python
{
    "prompt": [{"role": "user", "content": "..."}],
    "agent_name": "tree_agent",  # 触发 TreeAgentLoop
    ...
}
```

### 2. TreeAgentLoop 输出
```python
{
    "trajectories": [AgentLoopOutput, ...],  # 多条叶子轨迹
    "tree_structure": {
        "n_leaves": 9,
        "sibling_groups": [[0,1,2], [3,4,5], [6,7,8]],
        ...
    },
}
```

### 3. 展平后的 Batch
```python
DataProto(
    batch={
        "prompts": [total_leaves, prompt_len],
        "responses": [total_leaves, response_len],
        ...  # 标准格式，兼容 verl
    },
    non_tensor_batch={
        "__tree_metadata__": [...],      # 树结构元数据
        "__sample_to_tree_map__": [...], # 样本到树的映射
        "__is_tree_search__": [...],     # 树搜索标记
    }
)
```

### 4. 树结构恢复

在任何阶段都可以通过 `non_tensor_batch` 恢复树结构：

```python
from tree_search import is_tree_search_batch, get_sibling_groups

if is_tree_search_batch(batch):
    # 获取兄弟组（用于 advantage 计算）
    sibling_groups = get_sibling_groups(batch)
    # [[0,1,2], [3,4,5], [6,7,8]]
```

## 文件结构

```
tree_search/
├── __init__.py                  # 模块入口
├── config.py                    # 配置系统
├── main_tree_ppo.py             # 训练入口
├── tree_agent_loop.py           # 树形 agent loop
├── tree_server_manager.py       # Server 调度
├── tree_advantage.py            # Advantage 计算
├── tree_utils.py                # 工具函数
├── tree_visualization.py        # 可视化
├── retool_tree_dataset.py       # Retool 数据集
├── retool_tree_reward.py        # Retool 奖励
└── run_qwen2_7b_dapo_tree.sh   # 训练脚本
```

## API 使用

### 配置管理

```python
from tree_search import get_tree_config

config = get_tree_config()
if config.is_enabled():
    n_branches = config.n_branches
    max_depth = config.max_tree_depth
```

### 树结构访问

```python
from tree_search import (
    is_tree_search_batch,
    get_sibling_groups,
    get_tree_depths,
    get_tree_statistics,
)

if is_tree_search_batch(batch):
    sibling_groups = get_sibling_groups(batch)
    depths = get_tree_depths(batch)
    stats = get_tree_statistics(batch)
```

### Advantage 计算

```python
from tree_search import compute_tree_aware_advantage

advantages = compute_tree_aware_advantage(
    batch,
    mode="grpo",
    temperature=1.0,
)
```

### Reward Shaping

```python
from tree_search import apply_depth_aware_reward_shaping

batch = apply_depth_aware_reward_shaping(
    batch,
    mode="normalize",
)
```

### 可视化

```python
from tree_search import (
    log_tree_statistics,
    save_tree_batch_visualization,
)

# 记录统计
tree_stats = log_tree_statistics(batch, prefix="train")

# 保存可视化
save_tree_batch_visualization(
    batch,
    output_dir="./tree_viz",
    step=global_steps,
)
```

## 扩展

### 添加新的 Advantage 模式

在 `tree_advantage.py` 中扩展：

```python
elif mode == "my_mode":
    advantages = compute_my_advantage(data, sibling_groups, ...)
```

### 自定义树展开策略

继承 `TreeAgentLoop`：

```python
from tree_search import TreeAgentLoop
from verl.experimental.agent_loop.agent_loop import register

@register("my_tree_agent")
class MyTreeAgentLoop(TreeAgentLoop):
    async def _expand_layer(self, nodes, sampling_params, metrics):
        # 自定义展开逻辑（如 MCTS）
        ...
```

### 自定义 Reward Shaping

在 `tree_utils.py` 中添加新模式。

## 更多文档

- **配置指南**：`CONFIG_GUIDE.md` - 详细的配置说明和使用示例
- **集成指南**：`INTEGRATION.md` - 如何集成到现有训练流程
