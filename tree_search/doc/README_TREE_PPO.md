# Tree Search PPO Training - 无 Patch 架构

## 概述

本实现提供了一个**完全无需 patching** 的树搜索 PPO 训练流程，通过继承和组合的方式实现所有自定义功能。

## 架构设计

```
main_tree_ppo.py
  └─ run_tree_ppo()
      └─ TreeTaskRunner (Ray remote)
          └─ TreePPOTrainer (继承 RayPPOTrainer)
              ├─ init_workers() → 创建 TreeAgentLoopManager
              ├─ fit() → 树感知的训练循环
              │   ├─ _handle_tree_rollout_expansion()
              │   └─ _compute_tree_aware_advantage()
              └─ TreeAgentLoopManager
                  └─ TreeAgentLoopWorker
                      ├─ TreeAwareLLMServerManager
                      └─ TreeAgentLoop (通过 agent_loop_config_path 注册)
```

## 核心组件

### 1. TreePPOTrainer (`tree_ppo_trainer.py`)

继承 `verl.trainer.ppo.ray_trainer.RayPPOTrainer`，提供树搜索特化功能：

**关键方法**：
- `init_workers()`: 创建 TreeAgentLoopManager（替代标准 AgentLoopManager）
- `_handle_tree_rollout_expansion()`: 处理 B → B\*N 的 batch size 扩展
- `_compute_tree_aware_advantage()`: 使用树结构计算优势
- `fit()`: 重写训练循环以支持树展开

### 2. TreeAgentLoopWorker (`tree_rollout_worker.py`)

扩展标准 AgentLoopWorker：

**功能**：
- 树展开：将 TreeAgentLoop 返回的 N 个轨迹展开为 N 个独立样本
- UID 传播：确保同一树的所有轨迹共享相同的 uid
- 元数据管理：传播 tree_structure、original_sample_idx 等信息

**关键逻辑**：
```python
# 输入: B 个问题
# TreeAgentLoop 返回: B 个 AgentLoopOutput（每个包含 N 个轨迹）
# 输出: B*N 个样本（展开后）

# UID 传播确保 GRPO 分组正确
expanded_uids[trajectory_i] = original_uids[tree_i]  # 同一树共享 uid
```

### 3. 树感知优势计算 (`tree_advantage.py`)

提供多种树感知的优势计算模式：

**模式**：
- `grpo`: 按兄弟节点分组计算相对优势（默认）
- `relative`: 相对于兄弟均值的优势
- `pruned`: 剪枝低性能轨迹
- `hybrid`: 结合相对优势和剪枝

**GRPO 兄弟分组**：
```python
# 同一父节点的子节点（兄弟）形成一个group
# 计算每个 group 内的相对优势
for sibling_group in sibling_groups:
    group_mean = mean(group_scores)
    for trajectory in sibling_group:
        advantage[trajectory] = (score[trajectory] - group_mean) / std
```

## 数据流

### 训练时

```
Dataset (B 个问题)
  ↓
TreeAgentLoop.run() × B
  ├─ BFS 树展开
  ├─ 每个问题 → N 个叶子轨迹
  └─ 返回 AgentLoopOutput + extra_fields["trajectories"]
  ↓
TreeAgentLoopWorker.generate_sequences()
  ├─ 展开: B × N 个轨迹
  ├─ 传播 uid: 同树轨迹共享 uid
  └─ 输出: DataProto (B*N 个样本)
  ↓
TreePPOTrainer._handle_tree_rollout_expansion()
  ├─ 扩展原始 batch: B → B*N
  └─ 合并: batch.union(gen_output)
  ↓
Reward 计算 (每个轨迹独立)
  ├─ reward_fn(data) → (B*N, seq_len)
  └─ 每条轨迹独立计算奖励
  ↓
TreePPOTrainer._compute_tree_aware_advantage()
  ├─ 提取 tree_structure
  ├─ 构建兄弟分组
  └─ 计算组内相对优势
  ↓
Actor/Critic 训练
  └─ 使用 B*N 个样本和树感知优势
```

### UID 传播确保正确分组

```python
# 原始 batch (B=2)
uids = ["q1", "q2"]

# TreeAgentLoop 展开 (n_branches=3, depth=2)
# q1 → 9 个轨迹, q2 → 9 个轨迹

# TreeAgentLoopWorker 传播 uid
expanded_uids = [
    "q1", "q1", "q1", "q1", "q1", "q1", "q1", "q1", "q1",  # q1的9个轨迹
    "q2", "q2", "q2", "q2", "q2", "q2", "q2", "q2", "q2",  # q2的9个轨迹
]

# GRPO 会按 uid 分组，但树感知优势会进一步按兄弟分组
# 例如 q1 的 9 个轨迹会分成多个兄弟 group
```

## 关键优势

### 1. 无需 Patch
- ✅ 通过继承 RayPPOTrainer 实现
- ✅ 不修改 verl 源码
- ✅ 在 Ray 分布式环境中稳定工作

### 2. 正确的奖励计算
- ✅ 每条轨迹独立计算奖励
- ✅ reward_fn 能看到所有 B\*N 个轨迹
- ✅ 支持任何自定义 reward function

### 3. 树感知的优势计算
- ✅ 按兄弟节点分组（同父节点）
- ✅ 比标准 GRPO 更细粒度的信用分配
- ✅ 鼓励在同一决策点探索不同分支

### 4. Batch Size 兼容
- ✅ 自动处理 B → B\*N 扩展
- ✅ UID 正确传播
- ✅ 与 verl 的其他组件完全兼容

## 配置

### 基本配置

```bash
python -m tree_search.main_tree_ppo \
    +tree_search.enabled=true \
    +tree_search.n_branches=3 \
    +tree_search.max_tree_depth=3 \
    +tree_search.advantage_mode=grpo \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=tree_search/tree_agent_loop_config.yaml \
    # ... 其他 verl 配置
```

### 树搜索参数

```yaml
tree_search:
  enabled: true
  n_branches: 3              # 每个节点的分支数
  max_tree_depth: 3          # 最大树深度
  tree_mode: full            # 树模式: full/pruned
  advantage_mode: grpo       # 优势计算: grpo/relative/pruned/hybrid
  prune_ratio: 0.5           # 剪枝比例（如果使用）
  temperature: 1.0           # 温度参数
```

### Agent Loop 配置

```yaml
# tree_agent_loop_config.yaml
- name: tree_agent
  _target_: tree_search.tree_agent_loop.TreeAgentLoop
```

在主配置中指定：
```yaml
actor_rollout_ref:
  rollout:
    agent:
      agent_loop_config_path: tree_search/tree_agent_loop_config.yaml
      default_agent_loop: tree_agent
```

## 与标准 GRPO 的对比

### 标准 GRPO
```python
# 按 uid 分组（问题级别）
# 同一问题的所有样本作为一组
groups = [
    [q1_sample1, q1_sample2, q1_sample3],  # 问题 1 的 3 个样本
    [q2_sample1, q2_sample2, q2_sample3],  # 问题 2 的 3 个样本
]
```

### 树感知 GRPO
```python
# 按兄弟关系分组（节点级别）
# 同一父节点的子节点作为一组
groups = [
    [q1_traj1, q1_traj2, q1_traj3],        # q1 root 的 3 个子节点
    [q1_traj4, q1_traj5, q1_traj6],        # q1 depth1_node1 的 3 个子节点
    [q1_traj7, q1_traj8, q1_traj9],        # q1 depth1_node2 的 3 个子节点
    [q2_traj1, q2_traj2, q2_traj3],        # q2 的分组...
    ...
]
```

**优势**：
- 更细粒度的信用分配
- 在相同决策点比较不同选择
- 更好地反映树搜索的探索结构

## 调试和监控

### 日志输出

```
[TreePPOTrainer] Initialized tree-aware PPO trainer
[TreePPOTrainer] Replacing AgentLoopManager with TreeAgentLoopManager
[TreeAgentLoopWorker] Sample 0: expanding 9 trajectories
[TreeAgentLoopWorker] Propagated 32 uids to 288 trajectories
[TreePPOTrainer] Expanding batch: 32 -> 288 (factor=9)
[TreePPOTrainer] Computing tree-aware advantages with mode=grpo
```

### 关键指标

- `tree/n_trees`: 树的数量
- `tree/total_leaves`: 总叶子节点数
- `tree/avg_leaves_per_tree`: 平均每棵树的叶子数
- `tree/advantage_within_var`: 兄弟组内方差
- `tree/advantage_between_var`: 兄弟组间方差

## 故障排查

### 问题：batch size 不匹配

**症状**：`batch.union()` 失败
**原因**：TreeAgentLoopWorker 未正确展开
**解决**：检查 `is_tree_output` 标志和 `trajectories` 字段

### 问题：UID 不一致

**症状**：GRPO 分组错误
**原因**：UID 传播失败
**解决**：检查 `TreeAgentLoopWorker.generate_sequences()` 中的 uid 传播逻辑

### 问题：优势计算失败

**症状**：`tree_structure` 为空
**原因**：元数据未正确传播
**解决**：检查 TreeAgentLoop 的 `_build_tree_structure()` 方法

## 扩展

### 添加新的优势计算模式

1. 在 `tree_advantage.py` 中添加新函数：
```python
def compute_custom_advantage(data, sibling_groups, **kwargs):
    # 自定义逻辑
    pass
```

2. 在 `compute_tree_aware_advantage()` 中注册：
```python
elif mode == "custom":
    advantages = compute_custom_advantage(...)
```

### 自定义树结构

修改 `TreeAgentLoop._build_tree_structure()` 以添加额外的元数据。

## 总结

这个实现提供了：
1. ✅ **无 patch** - 通过继承实现
2. ✅ **独立奖励计算** - 每条轨迹独立
3. ✅ **树感知优势** - 兄弟分组 GRPO
4. ✅ **完全兼容** - 不破坏 verl 流程
5. ✅ **易于扩展** - 模块化设计

核心原则是**利用 verl 的扩展点（继承、配置）而不是修改源码**，在 Ray 分布式环境中稳定可靠。

