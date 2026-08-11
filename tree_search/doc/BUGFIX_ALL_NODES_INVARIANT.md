# Bug修复：all_nodes不变量违反

## 问题描述

**错误信息**：
```
KeyError: 'a28e16eb087242239331946d10518774_root_b0'
```

**错误位置**：
```python
File "tree_search/tree_agent_loop.py", line 515, in _build_leaf_path_info
    current = all_nodes_dict[node_info["node_id"]]
KeyError: 'a28e16eb087242239331946d10518774_root_b0'
```

## 根本原因

违反了核心不变量：**`all_leaves ⊆ all_nodes`**（所有叶子节点必须也在节点集合中）

存在两处bug，导致叶子节点被添加到`all_leaves`但未添加到`all_nodes`：

### Bug 1：Emergency Generation场景（已修复）
**位置**：`tree_agent_loop.py` line 180-183

**问题代码**：
```python
child = await self._expand_branch(root, 0, sampling_params, {"parent_node": root, "branch_idx": 0})
all_leaves = [child]
# ❌ 缺少：all_nodes.append(child)
```

**影响**：当所有分支扩展都失败时，emergency生成的child节点未被添加到all_nodes

### Bug 2：正常BFS扩展中的终止节点（已修复）
**位置**：`tree_agent_loop.py` line 159-164

**问题代码**：
```python
next_layer, new_leaves = await self._expand_layer(current_layer, sampling_params, metrics)

all_leaves.extend(new_leaves)
all_nodes.extend(next_layer)  # ❌ 只添加了非终止节点，遗漏了终止节点
```

**影响**：每层扩展中产生的终止节点（`new_leaves`）未被添加到`all_nodes`

## 错误链

```
1. 叶子节点未添加到all_nodes
   ↓
2. _build_tree_structure(all_leaves, all_nodes, root_id)
   ↓
3. all_nodes_dict = {node.node_id: node for node in all_nodes}
   ↓ (all_nodes_dict 中缺少叶子节点)
4. _build_leaf_path_info(leaf, all_nodes_dict)
   ↓ (尝试访问叶子节点及其父节点)
5. current = all_nodes_dict[node_info["node_id"]]
   ↓
6. KeyError ❌
```

## 修复方案

### 修复1：Emergency Generation
**文件**：`tree_search/tree_agent_loop.py`  
**行号**：183

```python
child = await self._expand_branch(root, 0, sampling_params, {"parent_node": root, "branch_idx": 0})
all_leaves = [child]
all_nodes.append(child)  # ✅ CRITICAL: Add child to all_nodes to maintain invariant (all_leaves ⊆ all_nodes)
logger.info(f"[TreeAgentLoop] Emergency generation successful: {len(child.response_mask)} response tokens")
```

### 修复2：正常BFS扩展
**文件**：`tree_search/tree_agent_loop.py`  
**行号**：162-163

```python
all_leaves.extend(new_leaves)
all_nodes.extend(next_layer)  # ✅ 保存这一层的非终止节点
all_nodes.extend(new_leaves)  # ✅ 保存这一层的终止节点（叶子）
current_layer = [node for node in next_layer if not node.is_terminal]
```

## 验证

### 修复后的数据流
```python
# 初始化
all_nodes = [root]
all_leaves = []

# 每层扩展
next_layer, new_leaves = await self._expand_layer(...)
all_leaves.extend(new_leaves)       # 添加叶子到叶子列表
all_nodes.extend(next_layer)        # 添加非终止节点到节点集合
all_nodes.extend(new_leaves)        # ✅ 添加叶子节点到节点集合

# Emergency generation
child = await self._expand_branch(...)
all_leaves = [child]                # 添加到叶子列表
all_nodes.append(child)             # ✅ 添加到节点集合

# 不变量保持
assert set(all_leaves).issubset(set(all_nodes))  # ✅ 永远为True
```

### 不变量检查

所有场景都满足 `all_leaves ⊆ all_nodes`：

| 场景 | all_leaves更新 | all_nodes更新 | 不变量 |
|------|---------------|---------------|--------|
| 初始化 | `all_leaves = []` | `all_nodes = [root]` | ✅ |
| BFS扩展（非终止） | - | `extend(next_layer)` | ✅ |
| BFS扩展（终止） | `extend(new_leaves)` | `extend(new_leaves)` | ✅ |
| 循环结束 | `extend(current_layer)` | (已在all_nodes) | ✅ |
| Emergency | `= [child]` | `append(child)` | ✅ |
| Last Resort | `= [root]` | (root已在all_nodes) | ✅ |

## 影响范围

### 受影响的函数

1. **`_build_tree_structure`** (line 521)
   - 创建 `all_nodes_dict`，需要包含所有叶子节点

2. **`_build_leaf_path_info`** (line 474)
   - 向上遍历路径时查找节点：`all_nodes_dict[node_id]`
   - 计算token边界时访问节点：`all_nodes_dict[node_id].prompt_ids`

3. **`_compute_hierarchical_sibling_groups`** (line 626)
   - 遍历 `all_nodes` 构建层次化兄弟组

### 受影响的数据结构

- `all_nodes_dict`: 节点ID→节点对象映射
- `node_to_leaves`: 节点→后代叶子映射
- `hierarchical_sibling_groups`: 层次化兄弟组
- `leaf_paths`: 叶子路径信息

## 测试建议

### 单元测试
```python
def test_all_nodes_invariant():
    """测试all_nodes不变量"""
    # 模拟树搜索
    tree_output = await tree_agent_loop.run(...)
    
    # 从extra_fields获取tree_structure
    tree_structure = tree_output.extra_fields["tree_structure"]
    
    # 验证all_nodes_dict包含所有叶子节点
    leaf_ids = tree_structure["leaf_ids"]
    node_map = tree_structure["node_map"]
    
    for leaf_id in leaf_ids:
        assert leaf_id in node_map, f"Leaf {leaf_id} not in node_map"
```

### 集成测试
```bash
# 运行完整训练流程，验证不再出现KeyError
python tree_search/main_tree_ppo.py +tree_search.enabled=true ...
```

### 边缘情况测试
1. **所有分支都失败** → 触发emergency generation
2. **第一层就产生终止节点** → new_leaves非空
3. **达到最大深度** → current_layer非空
4. **所有叶子都被截断** → 验证优势计算跳过

## 相关文档

- [DATA_FLOW_ANALYSIS.md](DATA_FLOW_ANALYSIS.md) - 完整数据流分析
- [TRAINING_SAMPLE_FLOW.md](TRAINING_SAMPLE_FLOW.md) - 训练样本流程
- [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) - 实现总结

## 修复日期

2025-10-30

## 修复者

AI Assistant (Claude Sonnet 4.5)

## 验证状态

- [x] 代码修复完成
- [x] Linter检查通过
- [ ] 单元测试通过（待用户运行）
- [ ] 集成测试通过（待用户运行）
- [ ] 生产环境验证（待用户确认）

## 总结

此次修复解决了两个关键bug，确保了核心不变量 `all_leaves ⊆ all_nodes` 在所有场景下都得到维护。这个不变量对于后续的树结构构建和层次化优势计算至关重要。

修复后，`all_nodes_dict` 将包含所有需要访问的节点，不会再出现 `KeyError`。

