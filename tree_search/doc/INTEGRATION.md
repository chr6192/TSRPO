# Tree Search 集成指南

本文档说明如何将 tree search 集成到现有的 TSRPO/verl 训练流程中。

## 集成原则

1. 不修改 `TSRPO/verl` 下的任何代码
2. 所有 tree-specific 代码都在 `TSRPO/tree_search` 中
3. 通过独立配置命名空间管理参数
4. 树结构信息通过 `non_tensor_batch` 携带
5. 兼容现有的 verl 数据流

## 快速开始

### 1. 运行训练

```bash
cd /Users/chr/Dev/TSRPO
bash tree_search/run_qwen2_7b_dapo_tree.sh
```

### 2. 自定义配置

```bash
python -m tree_search.main_tree_ppo \
    tree_search.enabled=true \
    tree_search.n_branches=3 \
    tree_search.max_tree_depth=2 \
    data.train_batch_size=32 \
    [其他 verl 参数...]
```

## 核心组件

### 1. 数据集 (TreeRetoolDataset)

**文件**: `tree_search/retool_tree_dataset.py`

创建 tree-specific dataset，设置 `agent_name = "tree_agent"` 以触发树搜索：

```python
class TreeRetoolDataset(CustomRLHFDataset):
    def map_fn(self, row: dict, *, data_source: str = None):
        data = super().map_fn(row, data_source=data_source)
        data["agent_name"] = "tree_agent"  # 关键：使用 tree_agent
        return data
```

### 2. Agent Loop (TreeAgentLoop)

**文件**: `tree_search/tree_agent_loop.py`

通过 `@register("tree_agent")` 装饰器自动注册，实现 BFS 树展开：

```python
@register("tree_agent")
class TreeAgentLoop(AgentLoopBase):
    async def run(self, inputs, sampling_params):
        # BFS 树展开
        # 返回所有叶子轨迹 + 树结构元数据
        ...
```

**关键特性：**
- BFS 方式展开树结构
- 每个节点生成 `n_branches` 个分支
- 支持 SGLang prefix sharing
- 返回所有叶子轨迹和树结构元数据

### 3. Server Manager (TreeAwareLLMServerManager)

**文件**: `tree_search/tree_server_manager.py`

智能 server 调度，优化 prefix sharing：

```python
class TreeAwareLLMServerManager(MultiServerManager):
    def select_server_for_group(self, sibling_indices):
        # 将兄弟节点分配到同一 server
        # 利用 SGLang 的 prefix caching
        ...
```

**关键特性：**
- 兄弟节点分配到同一 server
- 负载均衡和阈值控制
- 自动 fallback 到标准分配

### 4. Advantage 计算

**文件**: `tree_search/tree_advantage.py`

Tree-aware advantage 计算：

```python
from tree_search import compute_tree_aware_advantage

advantages = compute_tree_aware_advantage(
    batch,
    mode="grpo",  # 或 "relative", "standard"
    temperature=1.0,
)
```

**Advantage 模式：**
- **GRPO**（推荐）：兄弟节点间的相对 advantage
- **Relative**：相对于兄弟平均值
- **Standard**：标准 GAE advantage

### 5. Reward Shaping

**文件**: `tree_search/tree_utils.py`

深度感知的 reward shaping：

```python
from tree_search import apply_depth_aware_reward_shaping

batch = apply_depth_aware_reward_shaping(
    batch,
    mode="normalize",  # 或 "penalty", "bonus"
)
```

### 6. 可视化

**文件**: `tree_search/tree_visualization.py`

树结构可视化和统计：

```python
from tree_search import log_tree_statistics, save_tree_batch_visualization

# 记录统计
tree_stats = log_tree_statistics(batch, prefix="train")

# 保存可视化
save_tree_batch_visualization(
    batch,
    output_dir="./tree_viz",
    step=global_steps,
)
```

## 数据流详解

### 阶段 1: Dataset → Agent Loop

```python
# Dataset 返回
{
    "prompt": [...],
    "agent_name": "tree_agent",  # 触发 TreeAgentLoop
    ...
}
```

### 阶段 2: TreeAgentLoop 输出

```python
# TreeAgentLoop.run() 返回
{
    "trajectories": [AgentLoopOutput, ...],  # 多个叶子
    "tree_structure": {
        "n_leaves": 9,
        "sibling_groups": [[0,1,2], [3,4,5], [6,7,8]],
        "depths": [2, 2, 2, 2, 2, 2, 2, 2, 2],
        ...
    },
}
```

### 阶段 3: 展平为标准 Batch

```python
# Worker 展平后的输出
DataProto(
    batch={
        "prompts": [total_leaves, prompt_len],
        "responses": [total_leaves, response_len],
        ...  # 标准格式，兼容 verl
    },
    non_tensor_batch={
        "__tree_metadata__": [...],      # 树结构
        "__sample_to_tree_map__": [...], # 样本映射
        "__is_tree_search__": [...],     # 标记
    }
)
```

### 阶段 4: Reward 计算

标准 reward function，无需修改：

```python
rewards = reward_fn(batch)
batch.batch["token_level_rewards"] = rewards
```

### 阶段 5: Reward Shaping（可选）

避免深度偏差：

```python
from tree_search import apply_depth_aware_reward_shaping

if is_tree_search_batch(batch):
    batch = apply_depth_aware_reward_shaping(batch, mode="normalize")
```

### 阶段 6: Tree-aware Advantage

从 `non_tensor_batch` 恢复树结构，计算 advantage：

```python
from tree_search import compute_tree_aware_advantage

advantages = compute_tree_aware_advantage(
    batch,
    mode="grpo",
    temperature=1.0,
)
```

### 阶段 7: Policy Update

标准 PPO 更新，无需修改：

```python
actor_output = actor_wg.update_policy(batch)
```

## 树结构信息访问

在任何阶段都可以访问树结构信息：

```python
from tree_search import (
    is_tree_search_batch,
    get_sibling_groups,
    get_tree_depths,
    get_tree_statistics,
)

# 检查是否是树搜索 batch
if is_tree_search_batch(batch):
    # 获取兄弟组（用于 advantage）
    sibling_groups = get_sibling_groups(batch)
    # [[0,1,2], [3,4,5], [6,7,8]]
    
    # 获取深度信息（用于 reward shaping）
    depths = get_tree_depths(batch)
    # [2, 2, 2, 2, 2, 2, 2, 2, 2]
    
    # 获取统计信息（用于监控）
    stats = get_tree_statistics(batch)
    # {"n_trees": 3, "avg_leaves_per_tree": 9, ...}
```

## 配置示例

### 训练脚本配置

```bash
#!/bin/bash

# 树搜索参数
n_branches=3
max_tree_depth=2
tree_mode="full"

# 启动训练
python -m tree_search.main_tree_ppo \
    tree_search.enabled=true \
    tree_search.n_branches=$n_branches \
    tree_search.max_tree_depth=$max_tree_depth \
    tree_search.tree_mode=$tree_mode \
    tree_search.advantage_mode=grpo \
    tree_search.reward_shaping=normalize \
    tree_search.max_batch_size=512 \
    tree_search.save_visualization=true \
    tree_search.visualization_dir=/path/to/viz \
    data.train_batch_size=32 \
    actor_rollout_ref.rollout.multi_turn.enable=true \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=8 \
    ...
```

## Batch Size 管理

### 预期增长

```
输入 batch size: N
树参数: n_branches=B, max_tree_depth=D
输出 batch size: N × B^D
```

### 配置建议

| train_batch_size | n_branches | max_tree_depth | 实际 batch size |
|------------------|------------|----------------|-----------------|
| 32               | 2          | 2              | ~128            |
| 32               | 3          | 2              | ~288            |
| 16               | 3          | 3              | ~432            |
| 32               | 4          | 2              | ~512            |

### Batch Size 限制

设置 `tree_search.max_batch_size` 来监控 batch size：

```bash
tree_search.max_batch_size=512
```

如果实际 batch size 超过限制，会在日志中发出警告。

## SGLang Prefix Sharing

### 工作原理

1. **Sibling 分配**: TreeAwareLLMServerManager 将兄弟节点分配到同一 server
2. **Request ID 继承**: 子节点使用 `parent_request_id`
3. **RadixCache**: SGLang 自动识别共享前缀

### 预期效率提升

- 无 prefix sharing：~25% 缓存命中率
- 有 prefix sharing：~90% 缓存命中率

## 可视化示例

### ASCII 树形图

```
============================================================
Tree Structure: 9 leaves, depth=2, branches=3
============================================================

Sibling Groups:
  Group 0: leaves [0, 1, 2] | rewards: ['0.850', '0.123', '-0.456']
  Group 1: leaves [3, 4, 5] | rewards: ['1.000', '0.678', '0.234']
  Group 2: leaves [6, 7, 8] | rewards: ['-0.100', '0.456', '0.789']

Tree Diagram:
    Root
     |
  ├── Branch 0 (3 leaves)
  │   └── Leaf 0 [R=0.850] [A=0.234]
  │   └── Leaf 1 [R=0.123] [A=-0.456]
  │   └── Leaf 2 [R=-0.456] [A=-0.789]
  ├── Branch 1 (3 leaves)
  │   └── Leaf 3 [R=1.000] [A=0.567]
  │   └── Leaf 4 [R=0.678] [A=0.123]
  │   └── Leaf 5 [R=0.234] [A=-0.234]
  └── Branch 2 (3 leaves)
      └── Leaf 6 [R=-0.100] [A=-0.345]
      └── Leaf 7 [R=0.456] [A=0.012]
      └── Leaf 8 [R=0.789] [A=0.345]
============================================================
```

## 扩展

### 添加新的 Agent Loop

```python
from tree_search import TreeAgentLoop
from verl.experimental.agent_loop.agent_loop import register

@register("my_tree_agent")
class MyTreeAgentLoop(TreeAgentLoop):
    async def _expand_layer(self, nodes, sampling_params, metrics):
        # 自定义展开逻辑（如 MCTS）
        ...
```

### 添加新的 Advantage 模式

在 `tree_advantage.py` 中：

```python
elif mode == "my_mode":
    advantages = compute_my_advantage(data, sibling_groups, ...)
```

### 添加新的 Reward Shaping

在 `tree_utils.py` 中：

```python
elif mode == "my_shaping":
    shaped_rewards = my_reward_shaping(data, ...)
```

## 性能优化建议

1. **启用 prefix sharing**：确保使用支持的 SGLang 版本
2. **调整 server 参数**：`max_load_threshold`, `sibling_threshold`
3. **使用 GRPO advantage**：比标准 GAE 更适合树搜索
4. **启用 reward shaping**：避免深度偏差
5. **监控树统计**：通过可视化优化参数

