# Tree Search 可视化指南

## 概述

树搜索可视化工具可以将训练过程中的树结构、奖励、advantages 和节点内容以易读的方式展示出来，帮助调试和分析树搜索算法的行为。

## 可视化逻辑

### 数据流程

1. **数据提取**
   - 从 `DataProto.non_tensor_batch` 中提取树元数据（`__tree_metadata__`）
   - 从 `DataProto.batch` 中提取 rewards、advantages、responses
   - 使用 `__sample_to_tree_map__` 将样本映射回对应的树

2. **树结构重建**
   - 每棵树包含多个叶子节点（trajectories）
   - 叶子节点按兄弟组（sibling groups）组织
   - 每个兄弟组代表树的一个分支层级

3. **内容处理**
   - 如果提供了 tokenizer，自动解码 response tokens
   - 如果 `non_tensor_batch` 中有原始文本，直接使用
   - 支持智能截断，保留开头和末尾部分

## 配置参数

在启动脚本中通过 Hydra 配置：

```bash
python -m tree_search.main_tree_ppo \
  +tree_search.save_visualization=True \
  +tree_search.visualization_dir=/path/to/output \
  +tree_search.viz_max_trees=5 \
  +tree_search.viz_trigger=after_advantage \
  +tree_search.viz_show_content=True \
  +tree_search.viz_max_content_length=500 \
  +tree_search.viz_content_keep_head=200 \
  +tree_search.viz_content_keep_tail=200
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `save_visualization` | `False` | 是否启用可视化 |
| `visualization_dir` | `None` | 输出目录 |
| `viz_max_trees` | `5` | 最多可视化几棵树 |
| `viz_trigger` | `after_advantage` | 触发时机：`after_rollout`, `after_reward`, `after_advantage`, `all` |
| `viz_show_content` | `True` | 是否显示节点内容（responses） |
| `viz_max_content_length` | `200` | 节点内容最大显示长度（字符数） |
| `viz_content_keep_head` | `100` | 截断时保留的开头字符数 |
| `viz_content_keep_tail` | `100` | 截断时保留的末尾字符数 |

### 内容截断策略

当 `len(content) > viz_max_content_length` 时：

- **保留开头**：前 `viz_content_keep_head` 个字符
- **省略中间**：显示 `... [省略 N 字符] ...`
- **保留末尾**：后 `viz_content_keep_tail` 个字符

如果 `keep_head + keep_tail > max_content_length`，会按比例自动调整。

## 输出样式示例

### 1. 树结构概览

```
================================================================================
Tree Structure: 9 leaves, depth=2, branches=3
================================================================================

Sibling Groups:
  Group 0: leaves [0, 1, 2] | rewards: ['0.850', '0.720', '0.900'] | advs: ['0.012', '-0.045', '0.033']
  Group 1: leaves [3, 4, 5] | rewards: ['0.650', '0.780', '0.820'] | advs: ['-0.089', '0.021', '0.068']
  Group 2: leaves [6, 7, 8] | rewards: ['0.910', '0.750', '0.830'] | advs: ['0.145', '-0.012', '0.078']

Tree Diagram:
    Root
     |
    ├── Branch 0 (3 leaves)
    │   └── Leaf 0 [R=0.850] [A=0.012]
    │   └── Leaf 1 [R=0.720] [A=-0.045]
    │   └── Leaf 2 [R=0.900] [A=0.033]
    ├── Branch 1 (3 leaves)
    │   └── Leaf 3 [R=0.650] [A=-0.089]
    │   └── Leaf 4 [R=0.780] [A=0.021]
    │   └── Leaf 5 [R=0.820] [A=0.068]
    ├── Branch 2 (3 leaves)
    │   └── Leaf 6 [R=0.910] [A=0.145]
    │   └── Leaf 7 [R=0.750] [A=-0.012]
    │   └── Leaf 8 [R=0.830] [A=0.078]
```

### 2. 叶子节点详细内容

```
================================================================================
Leaf Node Contents:
================================================================================

┌─ Leaf 0 ──────────────────────────────────────────────────────────────────
│ Reward: 0.8500
│ Advantage: 0.0120
│
│ Response:
│   Let's solve this step by step.
│   
│   First, we need to find the prime factorization of 180:
│   180 = 2² × 3² × 5
│   
│   The number of divisors is (2+1)(2+1)(1+1) = 18
│   
│   Therefore, the answer is 18.
└───────────────────────────────────────────────────────────────────────────

┌─ Leaf 1 ──────────────────────────────────────────────────────────────────
│ Reward: 0.7200
│ Advantage: -0.0450
│
│ Response:
│   To find the number of divisors, I will use the formula:
│   If n = p₁^a₁ × p₂^a₂ × ... × pₖ^aₖ, then
│   τ(n) = (a₁+1)(a₂+1)...(aₖ+1)
│   
│   For 180 = 2² × 3² × 5¹:
│   τ(180) = (2+1)(2+1)(1+1) = 3 × 3 × 2
│   
│   ... [省略 150 字符] ...
│   
│   So the final answer is 18 divisors.
└───────────────────────────────────────────────────────────────────────────
```

### 3. 完整输出文件结构

```
Tree Search Batch Visualization
Prefix: step10_after_advantage
Total trees: 32
Total samples: 288

Statistics:
{
  "n_trees": 32,
  "total_samples": 288,
  "avg_leaves_per_tree": 9.0,
  "max_depth": 2,
  "avg_reward": 0.785,
  "reward_std": 0.089
}


################################################################################
Tree 0
################################################################################

[树结构概览 + 节点详细内容]


################################################################################
Tree 1
################################################################################

[树结构概览 + 节点详细内容]

...（最多显示 viz_max_trees 棵树）
```

## 使用场景

### 1. 调试 Advantage 计算

```bash
+tree_search.viz_trigger=all  # 在所有阶段可视化
```

查看 advantages 在不同阶段的变化，确保计算正确。

### 2. 分析奖励分布

```bash
+tree_search.viz_max_trees=10  # 查看更多树
+tree_search.viz_show_content=False  # 只看统计信息
```

快速浏览大量树的奖励分布。

### 3. 检查生成质量

```bash
+tree_search.viz_show_content=True
+tree_search.viz_max_content_length=1000  # 显示更多内容
+tree_search.viz_content_keep_head=400
+tree_search.viz_content_keep_tail=400
```

详细查看模型生成的内容质量。

### 4. 发布和分享

```bash
+tree_search.viz_max_content_length=300  # 适中的长度
+tree_search.viz_content_keep_head=150
+tree_search.viz_content_keep_tail=150
```

生成易读的报告，分享给团队。

## 性能考虑

- **文件大小**：如果 `viz_show_content=True`，输出文件可能很大
- **解码开销**：使用 tokenizer 解码时会增加时间开销
- **磁盘空间**：建议定期清理旧的可视化文件

## 代码集成

### 在自定义代码中使用

```python
from tree_search.tree_visualization import visualize_batch_trees

# 在训练循环中
visualize_batch_trees(
    data=data_proto,
    output_dir="/path/to/viz",
    prefix=f"step{step}_custom",
    max_trees=5,
    tokenizer=tokenizer,  # 可选
)
```

### 只显示树结构，不显示内容

```python
from tree_search.config import TreeConfigManager

# 临时禁用内容显示
config = TreeConfigManager.get_config()
config.viz_show_content = False

visualize_batch_trees(data, output_dir, prefix="structure_only")

# 恢复设置
config.viz_show_content = True
```

## 故障排除

### 问题：看不到节点内容

**可能原因**：
1. `viz_show_content=False`
2. 没有提供 tokenizer
3. DataProto 中没有 responses

**解决方案**：
```python
# 检查配置
tree_config = get_tree_config()
print(f"Show content: {tree_config.viz_show_content}")

# 确保传入 tokenizer
visualize_batch_trees(data, output_dir, prefix, tokenizer=tokenizer)
```

### 问题：内容被过度截断

**解决方案**：
```bash
# 增加最大长度
+tree_search.viz_max_content_length=1000
+tree_search.viz_content_keep_head=400
+tree_search.viz_content_keep_tail=400
```

### 问题：输出文件太大

**解决方案**：
```bash
# 减少可视化的树数量
+tree_search.viz_max_trees=3

# 减少内容长度
+tree_search.viz_max_content_length=200

# 或者完全禁用内容显示
+tree_search.viz_show_content=False
```

## 示例配置文件

创建 `tree_viz_config.yaml`：

```yaml
tree_search:
  save_visualization: true
  visualization_dir: ./outputs/tree_viz
  viz_max_trees: 5
  viz_trigger: after_advantage
  
  # 内容显示配置
  viz_show_content: true
  viz_max_content_length: 500
  viz_content_keep_head: 200
  viz_content_keep_tail: 200
```

使用：
```bash
python -m tree_search.main_tree_ppo --config-name tree_viz_config
```

