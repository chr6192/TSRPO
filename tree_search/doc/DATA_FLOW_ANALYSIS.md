# 树搜索数据流分析：从采样到优势计算

## 概览

本文档详细分析 `all_nodes`、`all_leaves`、`all_nodes_dict` 三个核心数据结构的工作逻辑，以及从树搜索采样到层次化优势计算的完整数据流。

---

## 第一部分：核心数据结构

### 1. TreeNode 数据结构

```python
@dataclass
class TreeNode:
    node_id: str              # 唯一标识符，格式：{base_id}_root 或 {parent_id}_b{branch_idx}
    prompt_ids: list[int]     # 累积的完整prompt token序列（包含历史对话）
    response_mask: list[int]  # 响应掩码：1=LLM生成的token，0=工具/观察token
    depth: int                # 节点深度（root=0）
    parent_id: Optional[str]  # 父节点ID（用于前缀共享）
    branch_idx: int           # 兄弟节点中的分支索引
    is_terminal: bool         # 是否为终止节点（不再扩展）
    messages: list            # 消息历史
    user_turns: int           # 用户轮次计数
    assistant_turns: int      # 助手轮次计数
    metrics: dict             # 性能指标
```

### 2. 三个核心数据结构

#### `all_nodes: list[TreeNode]`
- **作用**：保存树中所有节点（包括中间节点和叶子节点）
- **用途**：
  - 构建完整树拓扑（父子关系、兄弟关系）
  - 计算每个节点的后代叶子集合
  - 支持多层级优势计算

#### `all_leaves: list[TreeNode]`
- **作用**：保存所有叶子节点（完整的采样轨迹）
- **用途**：
  - 转换为训练样本（DataProto）
  - 计算最终奖励
  - 作为优势计算的基本单元

#### `all_nodes_dict: dict[str, TreeNode]`
- **作用**：节点ID到节点对象的映射
- **用途**：
  - 快速查找节点（O(1)时间复杂度）
  - 重建从叶子到根的路径
  - 计算token边界时访问节点的prompt_ids

---

## 第二部分：树搜索采样过程（Tree Sampling）

### 阶段1：初始化（tree_agent_loop.py: run()）

```python
# 1. 创建根节点
root = TreeNode(
    node_id=f"{base_request_id}_root",
    prompt_ids=root_prompt_ids,  # 初始prompt
    response_mask=[],             # 空响应
    depth=0,
    parent_id=None
)

# 2. 初始化数据结构
current_layer = [root]    # 当前层的节点（待扩展）
all_leaves = []           # 收集所有叶子
all_nodes = [root]        # 收集所有节点（从root开始）
layer_idx = 0
```

### 阶段2：广度优先搜索扩展（BFS Expansion）

```python
while current_layer and layer_idx < self.max_tree_depth:
    # 扩展当前层
    next_layer, new_leaves = await self._expand_layer(current_layer, sampling_params, metrics)
    
    # 更新数据结构
    all_leaves.extend(new_leaves)      # 添加本层产生的叶子节点
    all_nodes.extend(next_layer)       # 添加本层产生的所有节点
    
    # 准备下一层（过滤掉已终止节点）
    current_layer = [node for node in next_layer if not node.is_terminal]
    layer_idx += 1

# 循环结束后，未终止的节点也成为叶子
all_leaves.extend(current_layer)
```

#### 树结构示例（n_branches=2, max_depth=2）

```
                    root (depth=0)
                   /              \
              root_b0           root_b1
             (depth=1)          (depth=1)
             /        \         /        \
      root_b0_b0  root_b0_b1  root_b1_b0  root_b1_b1
      (depth=2)   (depth=2)   (depth=2)   (depth=2)
         LEAF       LEAF        LEAF        LEAF
```

**数据结构内容**：
- `all_nodes = [root, root_b0, root_b1, root_b0_b0, root_b0_b1, root_b1_b0, root_b1_b1]` （7个节点）
- `all_leaves = [root_b0_b0, root_b0_b1, root_b1_b0, root_b1_b1]` （4个叶子）

### 阶段3：层扩展详情（_expand_layer）

```python
async def _expand_layer(nodes, sampling_params):
    all_tasks = []
    n_branches = get_tree_config().n_branches
    
    # 为每个节点创建n_branches个扩展任务
    for node in nodes:
        if self._should_terminate_node(node):
            node.is_terminal = True
            continue
        
        for branch_idx in range(n_branches):
            task = self._expand_branch(node, branch_idx, sampling_params, ...)
            all_tasks.append(task)
    
    # 并发执行所有扩展
    results = await asyncio.gather(*all_tasks, return_exceptions=True)
    
    # 分类结果
    next_layer = []  # 可继续扩展的节点
    new_leaves = []  # 终止节点
    
    for result in results:
        if isinstance(result, Exception):
            continue
        
        child_node = result
        if child_node.is_terminal:
            new_leaves.append(child_node)
        else:
            next_layer.append(child_node)
    
    return next_layer, new_leaves
```

### 阶段4：单分支扩展（_expand_branch）

```python
async def _expand_branch(parent_node, branch_idx, sampling_params):
    # 1. 生成节点ID
    branch_request_id = f"{parent_node.node_id}_b{branch_idx}"
    
    # 2. LLM生成（带前缀共享优化）
    response_ids = await self._generate_with_prefix(
        request_id=branch_request_id,
        parent_request_id=parent_node.node_id,
        prompt_ids=parent_node.prompt_ids,
        sampling_params=sampling_params
    )
    
    # 3. 更新prompt和mask
    new_prompt_ids = parent_node.prompt_ids + response_ids
    new_response_mask = parent_node.response_mask + [1] * len(response_ids)
    
    # 4. 解析和执行工具调用
    tool_calls = await self.tool_parser.extract_tool_calls(response_ids)
    if tool_calls:
        tool_responses = await self._execute_tools_parallel(tool_calls)
        tool_response_ids = await self._tokenize_tool_responses(tool_responses)
        new_prompt_ids += tool_response_ids
        new_response_mask += [0] * len(tool_response_ids)  # 工具响应mask=0
    
    # 5. 创建子节点
    child_node = TreeNode(
        node_id=branch_request_id,
        prompt_ids=new_prompt_ids,
        response_mask=new_response_mask,
        depth=parent_node.depth + 1,
        parent_id=parent_node.node_id,
        branch_idx=branch_idx,
        is_terminal=(len(tool_calls) == 0) or (len(new_response_mask) >= max_length),
        ...
    )
    
    return child_node
```

---

## 第三部分：树结构构建（Tree Structure Building）

### 阶段1：构建all_nodes_dict和节点映射（_build_tree_structure）

```python
def _build_tree_structure(leaves, all_nodes, root_id):
    # 1. 构建节点字典（用于快速查找）
    all_nodes_dict = {node.node_id: node for node in all_nodes}
    
    # 2. 构建节点映射和父子关系
    node_map = {}
    parent_to_children = {}
    
    for node in all_nodes:
        # 基本节点信息
        node_map[node.node_id] = {
            "id": node.node_id,
            "parent_id": node.parent_id,
            "depth": node.depth,
            "branch_idx": node.branch_idx,
            "is_leaf": node in leaves,
            "is_root": node.node_id == root_id,
            "children": []
        }
        
        # 构建父子映射
        if node.parent_id:
            if node.parent_id not in parent_to_children:
                parent_to_children[node.parent_id] = []
            parent_to_children[node.parent_id].append(node.node_id)
```

### 阶段2：构建节点到叶子的映射

```python
    # 3. 递归计算每个节点的后代叶子集合
    leaf_id_to_idx = {leaf.node_id: idx for idx, leaf in enumerate(leaves)}
    node_to_leaves = {}
    
    def collect_descendant_leaves(node_id: str) -> list[int]:
        """递归收集节点的所有后代叶子索引"""
        # 如果自己就是叶子，返回自己的索引
        if node_id in leaf_id_to_idx:
            return [leaf_id_to_idx[node_id]]
        
        # 否则，收集所有子节点的后代叶子
        leaf_indices = []
        for child_id in parent_to_children.get(node_id, []):
            leaf_indices.extend(collect_descendant_leaves(child_id))
        return leaf_indices
    
    for node_id in node_map.keys():
        node_to_leaves[node_id] = collect_descendant_leaves(node_id)
```

**示例**（基于上面的树结构）：
```python
node_to_leaves = {
    "root": [0, 1, 2, 3],           # root有4个后代叶子
    "root_b0": [0, 1],              # root_b0有2个后代叶子
    "root_b1": [2, 3],              # root_b1有2个后代叶子
    "root_b0_b0": [0],              # 叶子只有自己
    "root_b0_b1": [1],
    "root_b1_b0": [2],
    "root_b1_b1": [3]
}
```

### 阶段3：构建层次化兄弟组（Hierarchical Sibling Groups）

```python
def _compute_hierarchical_sibling_groups(all_nodes, leaves, node_to_leaves, parent_to_children):
    """
    为每个深度层级计算兄弟组，映射到叶子索引。
    这是层次化信用分配的核心数据结构。
    """
    from collections import defaultdict
    
    # 按深度和父节点分组
    depth_parent_to_nodes = defaultdict(lambda: defaultdict(list))
    
    for node in all_nodes:
        if node.parent_id:  # 跳过root
            depth_parent_to_nodes[node.depth][node.parent_id].append(node.node_id)
    
    # 转换为基于叶子索引的兄弟组
    hierarchical_groups = {}
    
    for depth, parent_groups in depth_parent_to_nodes.items():
        groups_at_depth = []
        
        for parent_id, sibling_node_ids in parent_groups.items():
            # 收集每个兄弟节点的后代叶子
            sibling_leaf_groups = []
            
            for sibling_id in sibling_node_ids:
                descendant_leaves = node_to_leaves.get(sibling_id, [])
                if descendant_leaves:
                    sibling_leaf_groups.append(descendant_leaves)
            
            # 只有多个分支才需要比较
            if len(sibling_leaf_groups) > 1:
                groups_at_depth.append(sibling_leaf_groups)
        
        if groups_at_depth:
            hierarchical_groups[depth] = groups_at_depth
    
    return hierarchical_groups
```

**示例输出**（基于上面的树结构）：
```python
hierarchical_groups = {
    1: [                      # depth=1的兄弟组
        [[0, 1], [2, 3]]     # root_b0的后代 vs root_b1的后代
    ],
    2: [                      # depth=2的兄弟组
        [[0], [1]],          # root_b0_b0 vs root_b0_b1
        [[2], [3]]           # root_b1_b0 vs root_b1_b1
    ]
}
```

### 阶段4：构建叶子路径信息（Leaf Path Info）

```python
def _build_leaf_path_info(leaf, all_nodes_dict):
    """
    构建从根到叶子的完整路径信息，包含每个节点的token边界。
    """
    path_info = []
    current_node = leaf
    
    # 从叶子向上遍历到根
    while current_node:
        node_info = {
            "node_id": current_node.node_id,
            "depth": current_node.depth,
            "parent_id": current_node.parent_id,
        }
        path_info.append(node_info)
        
        # 移动到父节点
        if current_node.parent_id and current_node.parent_id in all_nodes_dict:
            current_node = all_nodes_dict[current_node.parent_id]  # ← 这里需要all_nodes_dict
        else:
            break
    
    # 反转为root→leaf顺序
    path_info.reverse()
    
    # 计算token边界
    for i, node_info in enumerate(path_info):
        if i == 0:
            # 根节点：初始prompt的所有token
            node_info["token_start"] = 0
            node_info["token_end"] = len(all_nodes_dict[node_info["node_id"]].prompt_ids)
        else:
            # 非根节点：从父节点结束到当前节点结束的token
            parent_info = path_info[i-1]
            current = all_nodes_dict[node_info["node_id"]]  # ← 这里需要all_nodes_dict
            node_info["token_start"] = parent_info["token_end"]
            node_info["token_end"] = len(current.prompt_ids)
    
    return path_info
```

**示例输出**（假设一个叶子 `root_b0_b1`）：
```python
leaf_path = {
    "path": [
        {
            "node_id": "root",
            "depth": 0,
            "parent_id": None,
            "token_start": 0,
            "token_end": 100       # 初始prompt长度
        },
        {
            "node_id": "root_b0",
            "depth": 1,
            "parent_id": "root",
            "token_start": 100,
            "token_end": 180       # root_b0添加了80个token
        },
        {
            "node_id": "root_b0_b1",
            "depth": 2,
            "parent_id": "root_b0",
            "token_start": 180,
            "token_end": 250       # root_b0_b1添加了70个token
        }
    ],
    "prompt_len": 100,                  # 初始prompt长度
    "original_response_len": 150,       # 响应长度（可能被截断）
    "original_total_len": 250           # 总长度
}
```

### 阶段5：最终树结构元数据

```python
tree_metadata = {
    # 基本信息
    "n_leaves": len(leaves),
    "n_branches": actual_n_branches,
    "max_depth": max(node.depth for node in all_nodes),
    
    # 节点信息
    "leaf_ids": [leaf.node_id for leaf in leaves],
    "node_map": node_map,                           # 节点基本信息
    "parent_to_children": parent_to_children,       # 父子关系
    "node_to_leaves": node_to_leaves,               # 节点→后代叶子映射
    
    # 多层级兄弟组（用于层次化优势计算）
    "hierarchical_sibling_groups": hierarchical_groups,
    
    # 叶子路径信息（用于token级优势分配）
    "leaf_paths": leaf_paths,
    
    # 向后兼容：叶子级兄弟组
    "sibling_groups": self._compute_sibling_groups(leaves)
}
```

---

## 第四部分：层次化优势计算（Hierarchical Advantage Computation）

### 输入：DataProto with Tree Metadata

```python
data.batch = {
    "token_level_rewards": Tensor[batch_size, seq_len],  # token级奖励
    "response_mask": Tensor[batch_size, seq_len],        # 响应掩码
    ...
}

data.non_tensor_batch = {
    "__tree_metadata__": [tree_metadata_1, tree_metadata_2, ...],  # 每棵树的元数据
    "__is_tree_search__": [True, True, ...],
}
```

### 步骤1：检测截断的叶子

```python
def compute_hierarchical_tree_grpo_advantage(data, norm_by_std=True):
    """
    层次化GRPO优势计算，严格处理截断。
    """
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    # 计算结果奖励（用于节点成功率）
    outcome_rewards = (token_level_rewards * response_mask).sum(dim=-1)
    is_successful = (outcome_rewards > 0).float()
    
    tree_metadata_list = data.non_tensor_batch["__tree_metadata__"]
    
    batch_size = len(data.batch)
    seq_len = response_mask.shape[1]
    token_advantages = torch.zeros(batch_size, seq_len, device=outcome_rewards.device)
    
    sample_offset = 0  # 跟踪全局批次中的样本偏移
    
    for tree_idx, tree_metadata in enumerate(tree_metadata_list):
        n_leaves = tree_metadata["n_leaves"]
        hierarchical_groups = tree_metadata["hierarchical_sibling_groups"]
        leaf_paths = tree_metadata["leaf_paths"]
        node_to_leaves = tree_metadata["node_to_leaves"]
        
        # 步骤0：检测截断的叶子
        truncated_leaf_indices = set()
        
        for leaf_idx, leaf_meta in enumerate(leaf_paths):
            global_idx = leaf_idx + sample_offset
            
            original_response_len = leaf_meta["original_response_len"]
            actual_response_len = int(response_mask[global_idx].sum().item())
            
            # 如果原始长度大于实际长度，说明被截断了
            if original_response_len > actual_response_len:
                truncated_leaf_indices.add(leaf_idx)
```

### 步骤2：计算节点优势（排除截断的叶子）

```python
        # 步骤1：计算节点优势
        node_advantages = {}
        
        # 遍历每个深度层级
        for depth, groups_at_depth in hierarchical_groups.items():
            # 遍历该层级的每个兄弟组
            for sibling_leaf_groups in groups_at_depth:
                # sibling_leaf_groups = [[0, 1], [2, 3]]
                # 表示两个兄弟节点，分别有后代叶子[0,1]和[2,3]
                
                if len(sibling_leaf_groups) <= 1:
                    continue  # 需要至少2个兄弟才能比较
                
                node_entries = []
                node_probs = []
                
                for descendant_leaf_indices in sibling_leaf_groups:
                    # 排除截断的叶子
                    valid_descendants = [
                        idx for idx in descendant_leaf_indices 
                        if idx not in truncated_leaf_indices
                    ]
                    
                    if not valid_descendants:
                        continue
                    
                    # 找到对应的节点ID
                    leaf_tuple = tuple(sorted(descendant_leaf_indices))
                    node_id = leaf_set_to_node.get(leaf_tuple)
                    
                    # 计算节点的成功率（基于有效后代）
                    global_indices = [idx + sample_offset for idx in valid_descendants]
                    success_rate = is_successful[global_indices].mean().item()
                    
                    node_entries.append((node_id, valid_descendants))
                    node_probs.append(success_rate)
                
                if len(node_probs) <= 1:
                    continue
                
                # 计算相对优势（GRPO风格）
                node_probs_tensor = torch.tensor(node_probs)
                group_mean = node_probs_tensor.mean()
                group_std = node_probs_tensor.std() + 1e-8 if norm_by_std else 1.0
                
                for (node_id, _), node_prob in zip(node_entries, node_probs):
                    relative_advantage = ((node_prob - group_mean) / group_std).item()
                    node_advantages[node_id] = relative_advantage
```

**关键点**：
- 对每个深度层级分别计算优势
- 兄弟节点之间相互比较（相对优势）
- 使用节点的成功率（基于后代叶子的平均奖励）
- 排除截断的叶子，避免偏差

### 步骤3：分配token级优势

```python
        # 步骤2：为每个叶子分配token级优势
        for leaf_idx, leaf_meta in enumerate(leaf_paths):
            # 跳过截断的叶子（保持优势为0）
            if leaf_idx in truncated_leaf_indices:
                continue
            
            global_idx = leaf_idx + sample_offset
            
            # 提取路径和prompt长度
            path_info = leaf_meta["path"]
            prompt_len = leaf_meta["prompt_len"]
            
            # 为路径中的每个节点分配优势到对应的token范围
            for node_info in path_info:
                node_id = node_info["node_id"]
                token_start = node_info["token_start"]
                token_end = node_info["token_end"]
                
                # 跳过完全在prompt区域的节点
                if token_end <= prompt_len:
                    continue
                
                # 转换为响应坐标系
                response_start = max(token_start - prompt_len, 0)
                response_end = min(token_end - prompt_len, seq_len)
                
                if response_end <= response_start:
                    continue
                
                # 分配该节点的优势到对应的token范围
                advantage = node_advantages.get(node_id, 0.0)
                token_advantages[global_idx, response_start:response_end] = advantage
        
        sample_offset += n_leaves
```

**关键点**：
- 每个节点的优势分配给它生成的所有token
- 使用token边界（token_start, token_end）精确定位
- 排除prompt区域的token
- 排除截断的叶子

### 步骤4：应用掩码和白化

```python
    # 应用响应掩码（自动过滤工具token）
    token_advantages = token_advantages * response_mask
    
    # 白化优势（归一化）
    token_advantages = masked_whiten(token_advantages, response_mask)
    
    return token_advantages
```

---

## 第五部分：数据流总结

### 完整数据流图

```
┌──────────────────────────────────────────────────────────────┐
│ 1. 树搜索采样（Tree Sampling）                                │
│                                                               │
│   root → BFS expansion → all_nodes + all_leaves              │
│                                                               │
│   数据结构更新：                                              │
│   - all_nodes: 添加每层的所有节点                            │
│   - all_leaves: 添加终止节点                                 │
└──────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────┐
│ 2. 树结构构建（Tree Structure Building）                     │
│                                                               │
│   Input: all_nodes, all_leaves, root_id                      │
│                                                               │
│   步骤：                                                      │
│   a) all_nodes_dict = {node.node_id: node for node in all_nodes}│
│   b) parent_to_children = 父子关系映射                       │
│   c) node_to_leaves = 节点→后代叶子映射（递归计算）          │
│   d) hierarchical_sibling_groups = 层次化兄弟组              │
│   e) leaf_paths = 叶子路径信息（使用all_nodes_dict查找）     │
│                                                               │
│   Output: tree_metadata                                       │
└──────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────┐
│ 3. 数据打包（Data Packing）                                   │
│                                                               │
│   将叶子节点转换为DataProto：                                 │
│   - batch: prompt_ids, response_ids, rewards, masks          │
│   - non_tensor_batch: tree_metadata, is_tree_search          │
└──────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────┐
│ 4. 层次化优势计算（Hierarchical Advantage Computation）       │
│                                                               │
│   Input: DataProto with tree_metadata                         │
│                                                               │
│   步骤：                                                      │
│   a) 检测截断叶子（original_len vs actual_len）              │
│   b) 计算节点优势（遍历hierarchical_sibling_groups）：        │
│      - 每层深度独立计算                                       │
│      - 兄弟节点之间相对比较                                   │
│      - 使用节点的成功率（基于后代叶子）                       │
│      - 排除截断的叶子                                         │
│   c) 分配token级优势（遍历leaf_paths）：                      │
│      - 每个节点的优势分配给它的token范围                     │
│      - 使用token_start/token_end精确定位                      │
│      - 排除prompt区域和截断叶子                               │
│   d) 应用掩码和白化                                          │
│                                                               │
│   Output: token_level_advantages                              │
└──────────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────┐
│ 5. PPO训练（PPO Training）                                     │
│                                                               │
│   使用token_level_advantages进行策略优化                      │
└──────────────────────────────────────────────────────────────┘
```

### 关键依赖关系

1. **all_nodes_dict 的依赖**：
   - 在 `_build_leaf_path_info` 中：
     - 向上遍历时查找父节点：`all_nodes_dict[parent_id]`
     - 计算token边界时访问节点：`all_nodes_dict[node_id].prompt_ids`
   - **BUG**: 如果某个节点在 `all_leaves` 中但不在 `all_nodes` 中，会导致KeyError

2. **node_to_leaves 的构建**：
   - 依赖 `parent_to_children` 关系
   - 递归计算每个节点的后代叶子
   - 用于映射节点到全局叶子索引

3. **hierarchical_sibling_groups 的使用**：
   - 结构：`Dict[depth -> List[List[leaf_indices]]]`
   - 每个深度层级独立计算兄弟组
   - 每个兄弟组包含多个节点的后代叶子列表

4. **leaf_paths 的使用**：
   - 包含从根到叶子的完整路径
   - 每个节点记录token边界（token_start, token_end）
   - 用于将节点优势精确分配到token

---

## 第六部分：BUG分析与修复

### BUG原因

在emergency generation场景（第180-182行）：

```python
child = await self._expand_branch(root, 0, sampling_params, ...)
all_leaves = [child]
# ❌ 缺少：all_nodes.append(child)
```

**问题链**：
1. `child` 被添加到 `all_leaves`，但**没有**添加到 `all_nodes`
2. 后续 `_build_tree_structure` 创建 `all_nodes_dict = {node.node_id: node for node in all_nodes}`
3. `all_nodes_dict` 只包含 `root`，不包含 `child`
4. `_build_leaf_path_info(child, all_nodes_dict)` 尝试访问 `all_nodes_dict[child.node_id]`
5. **KeyError**: `child.node_id` 不存在

### 修复方案

```python
# tree_agent_loop.py: 180-183行
child = await self._expand_branch(root, 0, sampling_params, {"parent_node": root, "branch_idx": 0})
all_leaves = [child]
all_nodes.append(child)  # ← 添加这一行
logger.info(f"[TreeAgentLoop] Emergency generation successful: {len(child.response_mask)} response tokens")
```

### 一致性检查

确保所有场景都满足：**`all_leaves` 中的所有节点必须也在 `all_nodes` 中**

- ✅ 正常BFS扩展：`all_nodes.extend(next_layer)` 包含了 `new_leaves`
- ✅ 循环结束后：`all_leaves.extend(current_layer)` - `current_layer` 中的节点已在 `all_nodes` 中
- ❌ Emergency generation：需要手动添加到 `all_nodes`

---

## 总结

### 核心数据结构的作用

| 数据结构 | 作用 | 关键用途 |
|---------|------|---------|
| `all_nodes` | 保存树中所有节点 | 构建树拓扑、计算父子关系 |
| `all_leaves` | 保存所有叶子节点 | 转换为训练样本、计算奖励 |
| `all_nodes_dict` | 节点ID→节点对象映射 | 快速查找、路径重建、token边界计算 |

### 数据流关键阶段

1. **采样阶段**：BFS扩展构建 `all_nodes` 和 `all_leaves`
2. **结构构建**：从 `all_nodes` 生成 `all_nodes_dict`、父子关系、节点到叶子映射
3. **层次化分组**：计算每层深度的兄弟组和叶子路径
4. **优势计算**：基于树结构计算节点优势，分配到token
5. **训练**：使用token级优势进行PPO更新

### 关键不变量

- **完整性**：`all_leaves ⊆ all_nodes`（所有叶子必须在节点集合中）
- **连通性**：每个非根节点都有有效的 `parent_id` 指向 `all_nodes` 中的节点
- **一致性**：`node_to_leaves` 的叶子索引必须与 `all_leaves` 的索引一致


