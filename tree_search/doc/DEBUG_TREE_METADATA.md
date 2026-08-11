# Tree Metadata 缺失问题诊断

## 问题描述

训练时出现警告：
```
WARNING:2025-11-03 19:36:16,563:[Hierarchical GRPO] Tree 0 missing metadata, skipping
WARNING:2025-11-03 19:36:16,563:[Hierarchical GRPO] Tree 1 missing metadata, skipping
...
```

所有16棵树的metadata都缺失。

## 数据流回溯

### 1. tree_structure 生成 (tree_agent_loop.py)

**位置**: `TreeAgentLoop.run()` 第224行

```python
tree_structure = self._build_tree_structure(all_leaves, all_nodes, root.node_id)
```

**应该包含的字段**:
- `hierarchical_sibling_groups`: dict[int, list[list[int]]]  # 多层级兄弟组
- `leaf_paths`: list[dict]  # 每个叶子的路径信息
- `n_leaves`: int
- `node_map`: dict
- `parent_to_children`: dict
- `node_to_leaves`: dict

### 2. tree_structure 传递 (tree_rollout_worker.py)

**位置**: `TreeAgentLoopWorker.generate_sequences()` 第147-160行

```python
tree_structure = output.extra_fields.get("tree_structure", {})
# ...
padded_traj.extra_fields["tree_structure"] = tree_structure
```

**问题**: 同一棵树的tree_structure被重复添加N次（N=叶子数量）

**位置**: 第193-214行

```python
for output in expanded_outputs:
    tree_struct = output.extra_fields.get("tree_structure")
    if tree_struct:
        tree_structures.append(tree_struct)  # 每个叶子一份
```

**结果**: `__tree_metadata__` 包含重复的tree_structure（16个叶子 = 16份相同的副本）

### 3. tree_metadata 消费 (tree_advantage.py)

**位置**: `compute_hierarchical_tree_grpo_advantage()` 第177-187行

```python
for tree_idx, tree_metadata in enumerate(tree_metadata_list):
    n_leaves = tree_metadata.get("n_leaves", 0)
    hierarchical_groups = tree_metadata.get("hierarchical_sibling_groups", {})
    leaf_paths = tree_metadata.get("leaf_paths", [])
    
    if not hierarchical_groups or not leaf_paths:
        logger.warning(f"[Hierarchical GRPO] Tree {tree_idx} missing metadata, skipping")
```

**期望**: tree_metadata_list 的每个元素代表一棵树
**实际**: tree_metadata_list 的每个元素代表一个叶子

## 可能的根本原因

### 假设1: tree_structure 本身就是空的

**可能情况**:
- Emergency generation (只有root→单个叶子)
- `hierarchical_sibling_groups` 返回空字典 (没有兄弟节点可比较)
- `leaf_paths` 为空列表

**检查方法**: 查看新增的DEBUG日志

### 假设2: tree_structure 在传递过程中丢失字段

**可能原因**:
- extra_fields 序列化/反序列化问题
- 某些字段不支持pickle

### 假设3: 数据格式不匹配

**问题**: 
- tree_rollout_worker 按叶子存储 (每个叶子一份tree_structure)
- tree_advantage 按树处理 (期望每棵树一份metadata)

## 添加的诊断日志

已在以下位置添加DEBUG日志：

1. **tree_agent_loop.py** (第227-230行):
   - 打印 tree_structure 的keys
   - 打印 hierarchical_sibling_groups 的depths
   - 打印 leaf_paths 的长度

2. **tree_agent_loop.py** (_build_tree_structure, 第800-802行):
   - 打印 hierarchical_sibling_groups 内容
   - 打印 all_nodes 和 leaves 数量
   - 打印 parent_to_children 关系

3. **tree_agent_loop.py** (_build_tree_structure, 第819-821行):
   - 打印第一个leaf_path的详细信息

4. **tree_rollout_worker.py** (第150-153行):
   - 打印接收到的 tree_structure keys
   - 检查 hierarchical_sibling_groups 和 leaf_paths 是否存在

5. **tree_rollout_worker.py** (第212-214行):
   - 打印添加到 __tree_metadata__ 的entries数量
   - 打印前3个entry的keys和是否为空

6. **tree_advantage.py** (第168-176行):
   - 打印 tree_metadata_list 的长度
   - 打印前3个entry的类型、keys、关键字段

## 下一步操作

### 步骤1: 运行训练并查看日志

运行训练脚本，查找以下日志输出：

```bash
# 在TreeAgentLoop中生成tree_structure时
[TreeAgentLoop.run] Generated tree_structure with keys: ...
[TreeAgentLoop.run]   hierarchical_sibling_groups: ...
[TreeAgentLoop.run]   leaf_paths length: ...

# 在_build_tree_structure中
[_build_tree_structure] hierarchical_sibling_groups: ...
[_build_tree_structure]   all_nodes count: ..., leaves count: ...

# 在TreeAgentLoopWorker中接收tree_structure时
[TreeAgentLoopWorker]   tree_structure keys: ...
[TreeAgentLoopWorker]   hierarchical_sibling_groups: YES/NO
[TreeAgentLoopWorker]   leaf_paths: YES/NO

# 在TreeAgentLoopWorker添加到__tree_metadata__时
[TreeAgentLoopWorker] Adding tree metadata: ... entries
[TreeAgentLoopWorker]   Entry 0: keys=..., is_empty=...

# 在tree_advantage接收__tree_metadata__时
[Hierarchical GRPO] Received tree_metadata_list with ... entries
[Hierarchical GRPO]   Entry 0: type=..., keys=...
```

### 步骤2: 根据日志结果确定问题

**如果在 TreeAgentLoop.run 中 hierarchical_sibling_groups 就是空的**:
- 检查树结构：是否只有root和单个叶子？
- 检查 _compute_hierarchical_sibling_groups 逻辑
- 可能需要添加单节点树的特殊处理

**如果在 TreeAgentLoop.run 中有数据，但在 TreeAgentLoopWorker 中丢失**:
- extra_fields 传递问题
- 检查 _pad_trajectory 是否正确复制 tree_structure

**如果在 TreeAgentLoopWorker 中有数据，但在 tree_advantage 中格式不对**:
- 数据格式不匹配问题
- 需要修复 tree_rollout_worker 的聚合逻辑（去重）

### 步骤3: 实施修复

根据步骤2的结果，选择合适的修复方案（见下方）

## 可能的修复方案

### 方案A: 修复 tree_rollout_worker 的metadata聚合

**问题**: 同一棵树的metadata被重复添加N次

**修复**: 按树去重，而不是按叶子存储

```python
# tree_rollout_worker.py: generate_sequences()
# 修改第187-214行

# 去重：将同一棵树的metadata只添加一次
tree_id_to_structure = {}  # original_sample_idx -> tree_structure
for output in expanded_outputs:
    orig_idx = output.extra_fields.get("original_sample_idx", -1)
    tree_struct = output.extra_fields.get("tree_structure")
    
    if tree_struct and orig_idx >= 0:
        if orig_idx not in tree_id_to_structure:
            tree_id_to_structure[orig_idx] = tree_struct

# 按sample顺序构建deduplicated tree_structures
unique_tree_structures = []
for i in sorted(tree_id_to_structure.keys()):
    unique_tree_structures.append(tree_id_to_structure[i])

# 为每个叶子映射到对应的树索引
sample_to_tree_idx = {}
for tree_idx, orig_idx in enumerate(sorted(tree_id_to_structure.keys())):
    sample_to_tree_idx[orig_idx] = tree_idx

# 构建 __sample_to_tree_map__
sample_to_tree_map = []
for output in expanded_outputs:
    orig_idx = output.extra_fields.get("original_sample_idx", -1)
    traj_idx = output.extra_fields.get("trajectory_idx", -1)
    tree_idx = sample_to_tree_idx.get(orig_idx, -1)
    sample_to_tree_map.append((tree_idx, traj_idx))

data.non_tensor_batch["__tree_metadata__"] = np.array(unique_tree_structures, dtype=object)
data.non_tensor_batch["__sample_to_tree_map__"] = np.array(sample_to_tree_map, dtype=object)
```

### 方案B: 在 tree_advantage 中添加去重逻辑

**问题**: tree_advantage 期望每棵树一份metadata，但收到的是每个叶子一份

**修复**: 在处理前先去重

```python
# tree_advantage.py: compute_hierarchical_tree_grpo_advantage()
# 在第165行后添加

tree_metadata_list = data.non_tensor_batch.get("__tree_metadata__", [])

# 去重：使用 __sample_to_tree_map__ 识别unique trees
sample_to_tree_map = data.non_tensor_batch.get("__sample_to_tree_map__", [])

if len(sample_to_tree_map) > 0:
    # 按树ID分组
    tree_id_to_metadata = {}
    tree_id_to_samples = {}
    
    for sample_idx, (tree_id, leaf_id) in enumerate(sample_to_tree_map):
        if tree_id not in tree_id_to_metadata:
            tree_id_to_metadata[tree_id] = tree_metadata_list[sample_idx]
            tree_id_to_samples[tree_id] = []
        tree_id_to_samples[tree_id].append(sample_idx)
    
    # 使用去重后的metadata
    deduplicated_tree_metadata = [tree_id_to_metadata[i] for i in sorted(tree_id_to_metadata.keys())]
    tree_metadata_list = deduplicated_tree_metadata
```

### 方案C: 处理空 hierarchical_sibling_groups 的边缘情况

**问题**: 单节点树或emergency generation时，hierarchical_sibling_groups为空

**修复**: 在 tree_advantage 中添加fallback

```python
# tree_advantage.py: compute_hierarchical_tree_grpo_advantage()
# 修改第183-187行

if not hierarchical_groups or not leaf_paths:
    # 对于单节点树，使用flat GRPO
    logger.info(f"[Hierarchical GRPO] Tree {tree_idx} has trivial structure (n_leaves={n_leaves}), using flat GRPO")
    
    # 为这棵树的叶子计算flat GRPO advantages
    leaf_indices = list(range(sample_offset, sample_offset + n_leaves))
    if len(leaf_indices) > 1:
        # 使用sibling-level GRPO
        flat_advantages = compute_tree_grpo_advantage(
            data, [leaf_indices], None, norm_by_std
        )
        token_advantages[leaf_indices] = flat_advantages[leaf_indices]
    
    sample_offset += n_leaves
    continue
```

## 推荐实施顺序

1. **先运行带DEBUG日志的代码，确定具体问题**
2. **优先实施方案A** (修复tree_rollout_worker) - 这是最根本的修复
3. **如果方案A不够，实施方案C** (处理边缘情况) - 提高鲁棒性
4. **方案B作为最后手段** - 只在前两个方案都不可行时使用

## 检查清单

- [ ] 运行训练，收集DEBUG日志
- [ ] 确认 tree_structure 在生成时是否包含所需字段
- [ ] 确认 tree_structure 在传递过程中是否保持完整
- [ ] 确认 __tree_metadata__ 的格式是否符合预期
- [ ] 实施修复方案
- [ ] 验证修复后不再出现 "missing metadata" 警告
- [ ] 清理DEBUG日志（或设置为DEBUG级别）

