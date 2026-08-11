# Tree Search 路由机制详解

## 🎯 核心问题

**问题：修复bug之后，Prefix复用是通过request_id来路由吗？**

**答案：❌ 不是！而是通过 `TreeAwareLLMServerManager` 主动维护的树形元数据来路由。**

---

## 📊 verl 原生的 Sticky Session vs 我们的 Tree-Aware 路由

### verl 原生机制（线性对话）

```python
# verl/verl/experimental/agent_loop/agent_loop.py
class AsyncLLMServerManager:
    def _choose_server(self, request_id: str):
        # Sticky session: 同一个request_id总是去同一个server
        if request_id in self.request_id_to_server:
            return self.request_id_to_server[request_id]  # cache命中
        
        # 第一次请求：负载均衡选择server
        server = self.weighted_serveres[0][1][1]
        self.request_id_to_server[request_id] = server
        return server
```

**适用场景：线性对话**
```
Turn 1: request_id="conversation_123" → server 0
Turn 2: request_id="conversation_123" → server 0 (cache命中)
Turn 3: request_id="conversation_123" → server 0 (cache命中)
```

**局限性：**
- ❌ 只适用于同一 `request_id` 的连续请求
- ❌ 不适用于树形结构（父子节点有不同的 request_id）

---

## 🌲 Tree Search 的 request_id 结构

### request_id 命名规则

```python
# tree_search/tree_agent_loop.py:337
branch_request_id = f"{parent_node.node_id}_b{branch_idx}"
```

**实际生成的 request_id：**
```
                    root
                     ↓ (request_id = "sample_uuid_root")
        ┌────────────┼────────────┬────────────┐
        ↓            ↓            ↓            ↓
  "root_b0"    "root_b1"    "root_b2"    "root_b3"
        ↓
  "root_b0_b0"
  "root_b0_b1"
  "root_b0_b2"
```

**关键观察：**
1. 每个节点有**唯一的 request_id**
2. 父子节点的 request_id **不同**
3. verl 的 sticky session **无法识别**父子关系
4. 如果只用 verl 原生机制，父子节点会被分配到**不同的 server**

**如果只用 verl 原生路由会发生什么：**
```
root (request_id="root")
  → 第一次请求，负载均衡 → server 0
  → 缓存: {"root": server 0}

root_b0 (request_id="root_b0")
  → 第一次请求，负载均衡 → server 1  ❌ 不同的server!
  → 缓存: {"root": server 0, "root_b0": server 1}
  → ❌ 无法复用 root 在 server 0 的 KV cache
```

---

## ✅ TreeAwareLLMServerManager 的解决方案

### 核心机制：主动的树形元数据追踪

```python
# tree_search/tree_server_manager.py

@dataclass
class TreeNodeMetadata:
    """每个树节点的元数据"""
    request_id: str        # 例如: "root_b0"
    parent_id: Optional[str] = None  # 例如: "root"
    depth: int = 0
    branch_idx: int = 0
    server: Optional[ray.actor.ActorHandle] = None  # 分配的server
```

**TreeAwareLLMServerManager 维护了两个关键数据结构：**

1. **`tree_metadata`**: `request_id` → `TreeNodeMetadata`
   ```python
   {
       "root": TreeNodeMetadata(
           request_id="root",
           parent_id=None,
           server=server_0
       ),
       "root_b0": TreeNodeMetadata(
           request_id="root_b0",
           parent_id="root",  # ✅ 记录父节点
           server=server_0    # ✅ 继承父节点的server
       ),
       "root_b1": TreeNodeMetadata(
           request_id="root_b1",
           parent_id="root",
           server=server_0
       ),
   }
   ```

2. **`parent_to_children`**: `parent_id` → `[child_ids]`
   ```python
   {
       "root": ["root_b0", "root_b1", "root_b2", "root_b3"],
       "root_b0": ["root_b0_b0", "root_b0_b1", ...],
   }
   ```

---

## 🔄 完整的路由流程

### Step 1: TreeAgentLoop 生成子节点

```python
# tree_search/tree_agent_loop.py:337-356
async def _expand_branch(self, parent_node, branch_idx, sampling_params, task_info):
    # 1. 生成子节点的 request_id
    branch_request_id = f"{parent_node.node_id}_b{branch_idx}"
    # 例如: "root_b0"
    
    # 2. 调用 _generate_with_prefix
    response_ids = await self._generate_with_prefix(
        request_id=branch_request_id,       # "root_b0"
        parent_request_id=parent_node.node_id,  # "root"
        prompt_ids=parent_node.prompt_ids,
        sampling_params=sampling_params
    )
```

**传递给 server_manager 的信息：**
- `request_id`: 当前节点的唯一ID
- `parent_request_id`: 父节点的ID（用于查找父节点的server）

### Step 2: server_manager.generate_with_parent

```python
# tree_search/tree_server_manager.py:194-203
async def generate_with_parent(self, request_id, parent_request_id, ...):
    # 1. 注册树节点元数据
    if parent_request_id:
        parent_metadata = self.tree_metadata.get(parent_request_id)
        if parent_metadata:
            self.register_tree_node(
                request_id=request_id,       # "root_b0"
                parent_id=parent_request_id,  # "root"
                depth=parent_metadata.depth + 1,
                branch_idx=len(self.parent_to_children.get(parent_request_id, [])),
            )
```

**这一步建立了树形关系：**
```python
# 注册后的状态
tree_metadata = {
    "root": TreeNodeMetadata(..., server=server_0),
    "root_b0": TreeNodeMetadata(
        request_id="root_b0",
        parent_id="root",  # ✅ 关键：记录父节点
        depth=1,
        branch_idx=0,
        server=None  # 尚未分配
    )
}
```

### Step 3: 选择 server（核心路由逻辑）

```python
# tree_search/tree_server_manager.py:205-207
# 2. 选择 server
server = self._choose_server_for_tree(request_id)
```

**`_choose_server_for_tree` 的详细逻辑：**

```python
# tree_search/tree_server_manager.py:97-149
def _choose_server_for_tree(self, request_id: str):
    """
    三层策略：
    1. 继承父节点的server (优先级最高)
    2. Sibling分散（负载均衡）
    3. 标准负载均衡
    """
    metadata = self.tree_metadata.get(request_id)
    
    # 策略1: 继承父节点的server
    if metadata.parent_id:
        # 查找父节点的元数据
        parent_metadata = self.tree_metadata.get(metadata.parent_id)
        
        if parent_metadata and parent_metadata.server:
            parent_server = parent_metadata.server
            server_load = self._get_server_load(parent_server)
            
            # 如果父节点的server不过载
            if server_load < self.max_load_threshold:
                # ✅ 继承父节点的server
                metadata.server = parent_server
                self.request_id_to_server[request_id] = parent_server
                
                logger.debug(
                    f"Node {request_id} inherits parent's server "
                    f"(load={server_load}/{self.max_load_threshold})"
                )
                return parent_server
    
    # 策略2: Sibling分散
    siblings = self.parent_to_children.get(metadata.parent_id, [])
    if len(siblings) >= self.sibling_threshold:
        # Round-robin分配
        server = self._round_robin_sibling_allocation(siblings, metadata.branch_idx)
        metadata.server = server
        self.request_id_to_server[request_id] = server
        return server
    
    # 策略3: 标准负载均衡
    server = self.weighted_serveres[0][1][1]
    # ...
    return server
```

**关键步骤：**

1. **通过 `parent_id` 查找父节点的元数据**
   ```python
   parent_metadata = self.tree_metadata.get(metadata.parent_id)
   ```

2. **获取父节点已分配的 server**
   ```python
   parent_server = parent_metadata.server
   ```

3. **子节点继承父节点的 server**
   ```python
   metadata.server = parent_server
   self.request_id_to_server[request_id] = parent_server
   return parent_server
   ```

### Step 4: 调用 server.generate

```python
# tree_search/tree_server_manager.py:209-216
# 3. 使用选定的 server 生成
output = await server.generate.remote(
    request_id=request_id,  # "root_b0"
    prompt_ids=prompt_ids,
    sampling_params=sampling_params,
    image_data=image_data,
)

return output.token_ids
```

**此时的状态：**
- `request_id="root_b0"` 被发送到 `server_0`
- `server_0` 是父节点 `"root"` 使用的同一个 server
- SGLang 的 RadixAttention 检测到 prompt 有相同的 prefix
- ✅ 自动复用 KV cache

---

## 🎯 路由策略总结

### 不是通过 request_id 的 Sticky Session

**verl 原生的 sticky session：**
```python
# ❌ 在树形结构中不起作用
if request_id in cache:  # "root_b0" 从未见过
    return cached_server  # 不会命中
```

### 而是通过树形元数据的主动追踪

**TreeAwareLLMServerManager：**
```python
# ✅ 主动查找父节点的server
parent_id = metadata.parent_id  # "root"
parent_server = tree_metadata[parent_id].server  # server_0
return parent_server  # 继承父节点的server
```

---

## 📊 完整示例

### 场景：生成一棵树

```
初始状态：
    root (request_id="A123_root")
    → 未分配server

Step 1: 生成 root 节点
    request_id="A123_root", parent_request_id=None
    → 没有父节点，使用负载均衡
    → 分配到 server_0
    → tree_metadata["A123_root"].server = server_0

Step 2: 生成 root 的第一个分支
    request_id="A123_root_b0", parent_request_id="A123_root"
    → 有父节点 "A123_root"
    → 查询: tree_metadata["A123_root"].server = server_0
    → 继承: 分配到 server_0  ✅
    → tree_metadata["A123_root_b0"].server = server_0

Step 3: 生成 root 的第二个分支
    request_id="A123_root_b1", parent_request_id="A123_root"
    → 有父节点 "A123_root"
    → 查询: tree_metadata["A123_root"].server = server_0
    → 继承: 分配到 server_0  ✅
    → tree_metadata["A123_root_b1"].server = server_0

Step 4: 生成 root_b0 的子节点
    request_id="A123_root_b0_b0", parent_request_id="A123_root_b0"
    → 有父节点 "A123_root_b0"
    → 查询: tree_metadata["A123_root_b0"].server = server_0
    → 继承: 分配到 server_0  ✅
    → tree_metadata["A123_root_b0_b0"].server = server_0
```

**最终结果：**
```
所有节点都在 server_0:
    A123_root       → server_0
    A123_root_b0    → server_0 (继承)
    A123_root_b1    → server_0 (继承)
    A123_root_b2    → server_0 (继承)
    A123_root_b0_b0 → server_0 (继承)
    ...

✅ 所有节点在同一 server
✅ SGLang RadixAttention 自动复用 prefix
✅ 无需显式传递 parent_request_id 给 SGLang
```

---

## 🔑 关键设计点

### 1. 分离路由逻辑和生成逻辑

**路由逻辑（TreeAwareLLMServerManager）：**
- 维护树形结构
- 决定哪个节点去哪个 server
- 通过 `parent_id` 追踪父子关系

**生成逻辑（SGLang）：**
- 接收 prompt_ids
- 自动检测 prefix
- 复用 KV cache

**二者通过 "确保在同一 server" 来协同工作。**

### 2. parent_request_id 的真实作用

```python
async def generate_with_parent(
    self,
    request_id: str,
    parent_request_id: Optional[str],  # ✅ 用于我们的路由逻辑
    prompt_ids: list[int],
    sampling_params: dict,
    ...
):
```

**`parent_request_id` 的作用：**
- ✅ 用于 `TreeAwareLLMServerManager` 查找父节点的 server
- ✅ 用于建立树形元数据关系
- ❌ **不会**传递给 SGLang（SGLang不需要也不支持）

### 3. 两层 cache 的协同

**第一层：TreeAwareLLMServerManager 的 tree_metadata**
```python
tree_metadata = {
    "root": TreeNodeMetadata(..., server=server_0),
    "root_b0": TreeNodeMetadata(..., parent_id="root", server=server_0),
}
```
- 作用：追踪树形结构
- 用于：路由决策

**第二层：SGLang 的 RadixAttention KV Cache**
```
Server 0 的 Radix Tree:
    [token_1, token_2, token_3, token_4]  ← root
      ├─ [token_5, token_6]  ← root_b0
      └─ [token_7, token_8]  ← root_b1
```
- 作用：缓存计算结果
- 用于：加速生成

**协同工作：**
1. TreeAwareLLMServerManager 确保父子节点去同一 server
2. SGLang 在该 server 内自动复用 prefix
3. 无需显式声明 parent-child 关系

---

## 🆚 对比：三种路由机制

### 1. verl 原生 Sticky Session（线性对话）

```python
同一个 request_id 的连续请求 → 同一个 server
适用：对话的多轮交互
```

**示例：**
```
request_id="conv_123", turn=1 → server_0
request_id="conv_123", turn=2 → server_0 (cache命中)
request_id="conv_123", turn=3 → server_0 (cache命中)
```

### 2. SGL Router（在线服务，理论方案）

```python
分析 prompt_ids → 预测哪个 server 有最佳 cache → 路由到该 server
适用：多样化的在线请求
```

**示例：**
```
用户A: prompt=[1,2,3,4,5] → Router分析 → server_0
用户B: prompt=[1,2,3,4,6] → Router检测到与server_0有重叠 → server_0
用户C: prompt=[7,8,9,10] → Router分析 → server_1
```

### 3. TreeAwareLLMServerManager（我们的方案）

```python
通过 parent_id 查找父节点的 server → 子节点继承 → 同一 server
适用：树形搜索
```

**示例：**
```
root → server_0 (负载均衡)
root_b0 → 查询 tree_metadata["root"].server → server_0 (继承)
root_b1 → 查询 tree_metadata["root"].server → server_0 (继承)
root_b0_b0 → 查询 tree_metadata["root_b0"].server → server_0 (继承)
```

---

## ✅ 为什么这个设计是正确的

### 1. 充分利用 SGLang 的自动机制

- ✅ SGLang RadixAttention **自动**检测 prefix
- ✅ 我们只需确保父子在同一 server
- ✅ 无需重新实现 prefix 匹配逻辑

### 2. 适配树形结构的特点

- ✅ 每个节点有唯一 request_id（便于追踪）
- ✅ 通过 parent_id 显式维护树形关系
- ✅ 路由决策基于树的结构而非 request_id 字符串

### 3. 灵活的负载均衡

- ✅ 父子节点优先同一 server（prefix 复用）
- ✅ Sibling 可以分散（负载均衡）
- ✅ 可配置阈值和策略

### 4. 清晰的责任分离

```
TreeAgentLoop:
  └─ 管理树的展开和采样

TreeAwareLLMServerManager:
  └─ 决定每个节点去哪个 server

SGLang:
  └─ 执行生成并自动优化 cache
```

---

## 📚 相关代码位置

### 核心文件

1. **`tree_search/tree_agent_loop.py`**
   - `_expand_branch()`: 生成子节点的 request_id
   - `_generate_with_prefix()`: 调用 server_manager

2. **`tree_search/tree_server_manager.py`**
   - `TreeNodeMetadata`: 树节点元数据
   - `register_tree_node()`: 注册树形关系
   - `_choose_server_for_tree()`: 核心路由逻辑
   - `generate_with_parent()`: 生成入口

### 关键代码片段

**生成 request_id：**
```python:337:337:tree_search/tree_agent_loop.py
branch_request_id = f"{parent_node.node_id}_b{branch_idx}"
```

**查找父节点的 server：**
```python:113:127:tree_search/tree_server_manager.py
if metadata.parent_id:
    parent_metadata = self.tree_metadata.get(metadata.parent_id)
    if parent_metadata and parent_metadata.server:
        parent_server = parent_metadata.server
        server_load = self._get_server_load(parent_server)
        
        if server_load < self.max_load_threshold:
            metadata.server = parent_server
            self.request_id_to_server[request_id] = parent_server
            return parent_server
```

**注册树形关系：**
```python:194:203:tree_search/tree_server_manager.py
if parent_request_id:
    parent_metadata = self.tree_metadata.get(parent_request_id)
    if parent_metadata:
        self.register_tree_node(
            request_id=request_id,
            parent_id=parent_request_id,
            depth=parent_metadata.depth + 1,
            branch_idx=len(self.parent_to_children.get(parent_request_id, [])),
        )
```

---

## 🎓 总结

### 核心问题的答案

**Q: Prefix复用是通过request_id来路由吗？**

**A: ❌ 不是！**

- verl 原生的 request_id sticky session 在树形结构中不适用
- 因为父子节点有不同的 request_id

**实际机制：**

1. **TreeAwareLLMServerManager 主动维护树形元数据**
   - 每个节点记录 `parent_id`
   - 每个节点记录分配的 `server`

2. **子节点通过 `parent_id` 查找父节点的 server**
   - `parent_metadata = tree_metadata.get(parent_id)`
   - `parent_server = parent_metadata.server`
   - `child_server = parent_server`  # 继承

3. **SGLang 在同一 server 内自动复用 prefix**
   - 检测 prompt 的相同部分
   - 复用 KV cache
   - 无需显式声明父子关系

**这是一个主动的、基于树形结构的路由策略，而不是被动的、基于 request_id 字符串的 cache 查找。**

