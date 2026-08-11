# Tree Metadata 问题根因分析总结

## 问题确认

通过完整的代码回溯，确认了**tree_rollout_worker.py 的实现与下游代码的预期不一致**。

## 关键证据

### 证据1: tree_utils.py 的使用方式

`get_tree_depths()` 函数（tree_utils.py:53-73）明确期望：

```python
tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
sample_to_tree_map = data.non_tensor_batch["__sample_to_tree_map__"]

depths = []
for tree_idx, leaf_idx in sample_to_tree_map:  # ← 期望 (tree_idx, leaf_idx) 格式
    tree_metadata = tree_metadata_list[tree_idx]  # ← 用 tree_idx 索引
    depths.append(tree_metadata.get("max_depth", 0))
```

**期望**：
- `tree_metadata_list[tree_idx]` 应该返回第tree_idx棵树的metadata
- 长度 = unique trees 数量

### 证据2: get_sibling_groups 的实现

`get_sibling_groups()` 函数（tree_utils.py:22-50）遍历方式：

```python
all_sibling_groups = []
sample_offset = 0

tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]

for tree_metadata in tree_metadata_list:  # ← 遍历每棵树
    sibling_groups = tree_metadata.get("sibling_groups", [])
    
    # 调整索引偏移
    for group in sibling_groups:
        adjusted_group = [idx + sample_offset for idx in group]
        all_sibling_groups.append(adjusted_group)
    
    # 更新偏移量
    n_leaves = tree_metadata.get("n_leaves", 0)
    sample_offset += n_leaves  # ← 累加叶子数
```

**逻辑**：
- 假设 `tree_metadata_list` 中每个元素代表一棵完整的树
- 使用 `sample_offset` 将树内索引转换为batch内索引

### 证据3: tree_advantage.py 的使用方式

`compute_hierarchical_tree_grpo_advantage()` （tree_advantage.py:177-187）：

```python
sample_offset = 0

for tree_idx, tree_metadata in enumerate(tree_metadata_list):  # ← 遍历每棵树
    n_leaves = tree_metadata.get("n_leaves", 0)
    hierarchical_groups = tree_metadata.get("hierarchical_sibling_groups", {})
    leaf_paths = tree_metadata.get("leaf_paths", [])
    
    if not hierarchical_groups or not leaf_paths:
        logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} missing metadata, skipping")
        sample_offset += n_leaves
        continue
    
    # 处理这棵树的所有叶子 (sample_offset 到 sample_offset+n_leaves)
    # ...
```

**逻辑**：
- `tree_idx` 是树的索引（不是样本索引）
- 每个 `tree_metadata` 包含该树所有叶子的信息

## 当前实现的错误

### 错误1: tree_rollout_worker.py (第197-208行)

```python
for output in expanded_outputs:  # ← 遍历所有叶子
    tree_struct = output.extra_fields.get("tree_structure")
    if tree_struct:
        tree_structures.append(tree_struct)  # ❌ 每个叶子添加一份
        is_tree_flags.append(True)
        original_indices.append(output.extra_fields.get("original_sample_idx", -1))
        trajectory_indices.append(output.extra_fields.get("trajectory_idx", -1))
```

**问题**：
- 如果有2棵树，每棵4个叶子，`tree_structures` 长度 = 8
- 实际期望：长度 = 2（每棵树一份）

### 错误2: sample_to_tree_map 格式 (第220行)

```python
sample_to_tree_map = list(zip(original_indices, trajectory_indices))
# 结果: [(0,0), (0,1), (0,2), (0,3), (1,0), (1,1), (1,2), (1,3)]
#       ↑ original_sample_idx (不是 tree_idx!)
```

**问题**：
- `original_indices` = [0,0,0,0,1,1,1,1]（输入batch中的样本索引）
- 期望：[0,0,0,0,1,1,1,1] → tree_idx（unique树的索引）
- 当前无法用 `original_sample_idx` 索引 `tree_metadata_list`

## 数据结构期望 vs 实际

### 期望的数据结构

```python
# 假设：batch有2个输入样本，每个生成1棵树（4个叶子）

__tree_metadata__ = [
    {  # Tree 0 (来自sample 0)
        "n_leaves": 4,
        "hierarchical_sibling_groups": {...},
        "leaf_paths": [{...}, {...}, {...}, {...}],  # 4个叶子
    },
    {  # Tree 1 (来自sample 1)
        "n_leaves": 4,
        "hierarchical_sibling_groups": {...},
        "leaf_paths": [{...}, {...}, {...}, {...}],  # 4个叶子
    },
]
# 长度: 2 (unique trees)

__sample_to_tree_map__ = [
    (0, 0), (0, 1), (0, 2), (0, 3),  # 前4个样本 → tree 0
    (1, 0), (1, 1), (1, 2), (1, 3),  # 后4个样本 → tree 1
]
# 格式: (tree_idx, leaf_idx)
# 长度: 8 (total leaves)
```

### 当前的实际结构

```python
__tree_metadata__ = [
    {  # Sample 0 (tree 0, leaf 0)
        "n_leaves": 4,
        "hierarchical_sibling_groups": {...},
        "leaf_paths": [{...}, {...}, {...}, {...}],
    },
    {  # Sample 1 (tree 0, leaf 1) - 重复！
        "n_leaves": 4,
        "hierarchical_sibling_groups": {...},
        "leaf_paths": [{...}, {...}, {...}, {...}],
    },
    {  # Sample 2 (tree 0, leaf 2) - 重复！
        ...
    },
    {  # Sample 3 (tree 0, leaf 3) - 重复！
        ...
    },
    {  # Sample 4 (tree 1, leaf 0)
        ...
    },
    # ... 总共8个元素（全是重复）
]
# 长度: 8 (每个叶子一份，大量重复)

__sample_to_tree_map__ = [
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 0), (1, 1), (1, 2), (1, 3),
]
# 格式: (original_sample_idx, trajectory_idx) ❌
# 无法用 original_sample_idx 索引 tree_metadata_list（长度不匹配）
```

## 为什么会出现"missing metadata"警告

在 `tree_advantage.py` 中：

```python
for tree_idx, tree_metadata in enumerate(tree_metadata_list):
    # tree_idx = 0, 1, 2, 3, 4, 5, 6, 7, ... (遍历8个元素)
    # 但每个元素都是完整的 tree_structure（包含所有字段）
    
    hierarchical_groups = tree_metadata.get("hierarchical_sibling_groups", {})
    leaf_paths = tree_metadata.get("leaf_paths", [])
    
    if not hierarchical_groups or not leaf_paths:  # ← 为什么会触发？
        logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} missing metadata, skipping")
```

**可能原因**：
1. **tree_structure 本身就是空的**（最可能）
   - emergency generation 导致只有root节点
   - hierarchical_sibling_groups = {}（单节点树没有兄弟）
   - leaf_paths = []（路径信息生成失败）

2. **序列化问题**
   - extra_fields 在传递过程中丢失了某些字段
   - 某些Python对象不支持pickle

## 修复方案优先级

### 方案1: 运行DEBUG日志确认根因（必须）

查看日志确认：
1. `tree_structure` 在 TreeAgentLoop.run 中是否包含所需字段
2. `tree_structure` 在 TreeAgentLoopWorker 接收时是否完整
3. `__tree_metadata__` 在 tree_advantage 接收时的状态

### 方案2: 修复 tree_rollout_worker 的去重逻辑（推荐）

实施 TREE_ROLLOUT_WORKER_ANALYSIS.md 中的方案A：
- 去重 tree_structures（每棵树只保存一份）
- 修复 sample_to_tree_map 格式
- 添加验证逻辑

### 方案3: 处理边缘情况（补充）

在 tree_advantage.py 中：
- 当 hierarchical_sibling_groups 为空时，fallback到flat GRPO
- 添加更详细的错误信息

## 下一步行动

1. **运行训练，查看DEBUG日志**（5分钟）
   - 确认 tree_structure 是否在生成阶段就为空
   - 确认是否有字段丢失

2. **实施修复**（20分钟）
   - 修改 tree_rollout_worker.py 的 generate_sequences 方法
   - 实施去重逻辑和格式修复
   - 添加验证代码

3. **验证修复**（10分钟）
   - 确认不再出现 "missing metadata" 警告
   - 验证 tree_utils.py 的函数正常工作
   - 检查优势计算结果

4. **清理DEBUG日志**（5分钟）
   - 将DEBUG日志级别改为DEBUG或INFO
   - 保留关键的验证日志

## 结论

**根本原因**：tree_rollout_worker.py 的实现与整个代码库的预期不一致

**核心矛盾**：
- 实现：按叶子存储（每个叶子一份 tree_structure）
- 预期：按树存储（每棵树一份 metadata）

**修复策略**：在 tree_rollout_worker.py 中实施去重逻辑，使其符合下游代码的预期

**影响范围**：
- ✅ tree_utils.py 会正常工作
- ✅ tree_advantage.py 会收到正确格式
- ✅ tree_visualization.py 可以正确可视化
- ✅ 内存占用大幅降低（从N倍变为1倍）

