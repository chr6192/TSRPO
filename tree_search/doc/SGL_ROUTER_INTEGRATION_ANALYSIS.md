# SGL Router 集成分析与实现方案

## 📋 目录
1. [SGL Router 工作原理推断](#1-sgl-router-工作原理推断)
2. [verl 框架接入方案](#2-verl-框架接入方案)
3. [Tree Search 路由策略](#3-tree-search-路由策略)
4. [当前问题的修复](#4-当前问题的修复)

---

## 1. SGL Router 工作原理推断

### 1.1 架构推断

基于 SGLang 的设计理念和 verl 的预留接口，SGL Router 应该是一个独立的服务组件：

```
┌─────────────────┐
│   SGL Router    │  独立进程，端口如 30001
│                 │
│ - Worker池管理  │
│ - Cache预测     │
│ - 路由决策      │
└────────┬────────┘
         │ HTTP API
    ┌────┴────┬────────┬────────┐
    ↓         ↓        ↓        ↓
┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
│Worker 0│ │Worker 1│ │Worker 2│ │Worker 3│
│(SGLang)│ │(SGLang)│ │(SGLang)│ │(SGLang)│
└────────┘ └────────┘ └────────┘ └────────┘
```

### 1.2 核心接口（推断）

#### Worker 注册
```bash
POST /add_worker
Params: {
    "url": "http://worker_ip:worker_port"
}
```

#### Worker 注销
```bash
POST /remove_worker
Params: {
    "url": "http://worker_ip:worker_port"
}
```

#### 路由请求（推断）
```bash
POST /route
Body: {
    "prompt_ids": [1, 2, 3, 4, 5, ...],
    "sampling_params": {...}
}
Response: {
    "worker_url": "http://best_worker_ip:port",
    "cache_hit_prediction": 0.85
}
```

### 1.3 路由算法推断

**Cache-Aware Load Balancing 可能的实现：**

```python
class SGLRouter:
    def __init__(self):
        self.workers = []  # [(url, last_requests)]
        self.prefix_cache_tracker = {}  # prefix_hash -> worker_url
    
    def route_request(self, prompt_ids: list[int]):
        """
        路由策略：
        1. 计算 prompt 的多级 prefix hash
        2. 查找哪个 worker 有最长的 prefix 匹配
        3. 考虑 worker 负载
        4. 返回最优 worker
        """
        # 1. 多级 prefix hashing
        prefixes = [
            hash(tuple(prompt_ids[:32])),   # 短前缀
            hash(tuple(prompt_ids[:128])),  # 中前缀
            hash(tuple(prompt_ids[:512])),  # 长前缀
        ]
        
        # 2. 为每个 worker 计算得分
        scores = []
        for worker in self.workers:
            cache_score = 0
            for prefix in prefixes:
                if prefix in self.prefix_cache_tracker:
                    if self.prefix_cache_tracker[prefix] == worker.url:
                        cache_score += 1
            
            load_score = 1.0 / (worker.current_load + 1)
            
            # 综合得分：cache权重高
            total_score = cache_score * 0.7 + load_score * 0.3
            scores.append((total_score, worker))
        
        # 3. 返回最高分的 worker
        best_worker = max(scores, key=lambda x: x[0])[1]
        
        # 4. 更新 cache tracker
        for prefix in prefixes:
            self.prefix_cache_tracker[prefix] = best_worker.url
        
        return best_worker.url
```

### 1.4 启动命令（推断）

```bash
# 启动 Router
python -m sglang.launch_router \
    --host 0.0.0.0 \
    --port 30001 \
    --load-balance-method cache_aware

# 或者可能的其他参数
python -m sglang.router \
    --router-host 0.0.0.0 \
    --router-port 30001 \
    --policy cache_aware \
    --worker-timeout 300
```

---

## 2. verl 框架接入方案

### 2.1 架构对比

#### 现有架构（无 Router）
```
AgentLoopWorker
    ↓ 拥有
AsyncLLMServerManager
    ↓ 管理
[Server0, Server1, Server2, ...]
    ↓ 直接调用
server.generate.remote(...)
```

#### 使用 Router 的架构
```
AgentLoopWorker
    ↓ 拥有
AsyncLLMServerManager (改造)
    ↓ 询问
SGL Router (独立服务)
    ↓ 返回最优 server
server.generate.remote(...)
```

### 2.2 代码改造方案

#### 方案 A：完全Router驱动（不推荐）

**优点：** 完全依赖 Router 的智能决策  
**缺点：** 失去控制，增加延迟  
**工程量：** 3-4周

```python
class AsyncLLMServerManager:
    def __init__(self, config, server_handles):
        self.server_handles = server_handles
        self.use_router = config.get("use_sgl_router", False)
        
        if self.use_router:
            self.router_client = SGLRouterClient(
                router_ip=config.router_ip,
                router_port=config.router_port
            )
    
    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        if self.use_router:
            # 询问 Router
            optimal_server_url = await self.router_client.route(prompt_ids)
            server = self._get_server_by_url(optimal_server_url)
        else:
            # 使用现有逻辑
            server = self._choose_server(request_id)
        
        return await server.generate.remote(...)
```

#### 方案 B：混合策略（推荐）

**优点：** 兼容性好，可配置，有降级  
**缺点：** 代码复杂度增加  
**工程量：** 4-5周

```python
class AsyncLLMServerManager:
    def __init__(self, config, server_handles):
        self.server_handles = server_handles
        self.router_mode = config.get("router_mode", "none")  # none/advisory/mandatory
        
        if self.router_mode != "none":
            self.router_client = SGLRouterClient(...)
    
    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        # 1. 检查 sticky session (优先级最高)
        if request_id in self.request_id_to_server:
            server = self.request_id_to_server[request_id]
            return await server.generate.remote(...)
        
        # 2. Router advisory mode: 参考但不强制
        if self.router_mode == "advisory":
            try:
                router_suggestion = await self.router_client.route_with_timeout(
                    prompt_ids, timeout=0.5
                )
                server = self._get_server_by_url(router_suggestion)
                
                # 验证 server 负载
                if self._get_server_load(server) < threshold:
                    self.request_id_to_server[request_id] = server
                    return await server.generate.remote(...)
            except (TimeoutError, RouterError):
                # Fallback to local decision
                pass
        
        # 3. 使用本地负载均衡
        server = self._choose_server(request_id)
        return await server.generate.remote(...)
```

### 2.3 Router Client 实现

```python
import aiohttp
from typing import Optional

class SGLRouterClient:
    """SGL Router HTTP 客户端"""
    
    def __init__(self, router_ip: str, router_port: int):
        self.router_url = f"http://{router_ip}:{router_port}"
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def route(self, prompt_ids: list[int]) -> str:
        """询问 Router 最优 worker"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        
        payload = {"prompt_ids": prompt_ids}
        
        async with self.session.post(
            f"{self.router_url}/route",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=1.0)
        ) as resp:
            result = await resp.json()
            return result["worker_url"]
    
    async def route_with_timeout(self, prompt_ids: list[int], timeout: float) -> str:
        """带超时的路由请求"""
        try:
            return await asyncio.wait_for(self.route(prompt_ids), timeout=timeout)
        except asyncio.TimeoutError:
            raise RouterError("Router timeout")
    
    async def close(self):
        if self.session:
            await self.session.close()
```

---

## 3. Tree Search 路由策略

### 3.1 Tree Search 的特殊需求

**关键特征：**
1. 父子节点有强关联（共享 prompt prefix）
2. 同一父节点的子节点（siblings）可以分散
3. 需要平衡 cache 命中率和负载均衡

### 3.2 策略对比

#### 策略 1：完全本地决策（现有实现）

```python
class TreeAwareLLMServerManager:
    def _choose_server_for_tree(self, request_id: str):
        """
        本地智能调度：
        1. 继承父节点的 server (优先)
        2. Sibling 超过阈值时分散
        3. 负载均衡
        """
        metadata = self.tree_metadata.get(request_id)
        
        # 策略1: 继承父节点
        if metadata.parent_id:
            parent_server = self.tree_metadata[metadata.parent_id].server
            if server_load < threshold:
                return parent_server  # 确保 prefix 共享
        
        # 策略2: Sibling 分散
        siblings = self.parent_to_children[metadata.parent_id]
        if len(siblings) >= self.sibling_threshold:
            return self.server_handles[branch_idx % len(self.server_handles)]
        
        # 策略3: 负载均衡
        return self.weighted_serveres[0][1][1]
```

**优点：**
- ✅ 确定性强，可预测
- ✅ 无网络延迟
- ✅ 完全可控

**缺点：**
- ⚠️ 无法感知其他 worker 的实际 cache 状态
- ⚠️ Round-robin 可能不是最优

#### 策略 2：Router 辅助决策（推荐）

```python
class TreeAwareLLMServerManager:
    def __init__(self, config, server_handles):
        super().__init__(config, server_handles)
        self.use_router_for_siblings = config.get("use_router_for_siblings", False)
        
        if self.use_router_for_siblings:
            self.router_client = SGLRouterClient(...)
    
    async def generate_with_parent(
        self,
        request_id: str,
        parent_request_id: Optional[str],
        prompt_ids: list[int],
        sampling_params: dict,
        **kwargs
    ):
        # 注册树节点
        if parent_request_id:
            parent_metadata = self.tree_metadata.get(parent_request_id)
            if parent_metadata:
                self.register_tree_node(
                    request_id=request_id,
                    parent_id=parent_request_id,
                    depth=parent_metadata.depth + 1,
                    branch_idx=len(self.parent_to_children.get(parent_request_id, [])),
                )
        
        # 选择 server
        server = await self._choose_server_for_tree_async(request_id, prompt_ids)
        
        # 生成
        output = await server.generate.remote(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            **kwargs
        )
        return output.token_ids
    
    async def _choose_server_for_tree_async(
        self,
        request_id: str,
        prompt_ids: list[int]
    ) -> ray.actor.ActorHandle:
        """异步版本的树形server选择，支持Router"""
        metadata = self.tree_metadata.get(request_id)
        
        if metadata is None:
            return self._choose_server(request_id)
        
        # 策略 1: 继承父节点 (本地决策，快速)
        if metadata.parent_id:
            parent_metadata = self.tree_metadata.get(metadata.parent_id)
            if parent_metadata and parent_metadata.server:
                parent_server = parent_metadata.server
                server_load = self._get_server_load(parent_server)
                
                if server_load < self.max_load_threshold:
                    metadata.server = parent_server
                    self.request_id_to_server[request_id] = parent_server
                    logger.debug(
                        f"Node {request_id} inherits parent's server "
                        f"(local decision, load={server_load})"
                    )
                    return parent_server
        
        # 策略 2: Sibling 分散 - 这里可以使用 Router
        siblings = self.parent_to_children.get(metadata.parent_id, [])
        if len(siblings) >= self.sibling_threshold:
            
            if self.use_router_for_siblings:
                # 询问 Router 获取最优分配
                try:
                    optimal_url = await self.router_client.route_with_timeout(
                        prompt_ids, timeout=0.3
                    )
                    server = self._get_server_by_url(optimal_url)
                    logger.debug(
                        f"Node {request_id} uses Router suggestion for sibling allocation"
                    )
                except (TimeoutError, RouterError) as e:
                    # Fallback: Round-robin
                    logger.warning(f"Router failed, fallback to round-robin: {e}")
                    server = self._round_robin_sibling_allocation(siblings, metadata.branch_idx)
            else:
                # 本地 Round-robin
                server = self._round_robin_sibling_allocation(siblings, metadata.branch_idx)
            
            metadata.server = server
            self.request_id_to_server[request_id] = server
            return server
        
        # 策略 3: 标准负载均衡
        server = self.weighted_serveres[0][1][1]
        self.weighted_serveres[0][0] += 1
        heapq.heapreplace(self.weighted_serveres, self.weighted_serveres[0])
        
        metadata.server = server
        self.request_id_to_server[request_id] = server
        return server
    
    def _get_server_by_url(self, url: str) -> ray.actor.ActorHandle:
        """根据 URL 查找对应的 server handle"""
        # 需要维护一个 url -> server_handle 的映射
        # 这需要在初始化时从 server_handles 获取每个 server 的地址
        for server in self.server_handles:
            # 这里需要查询 server 的实际地址
            # server_url = ray.get(server.get_server_address.remote())
            # if server_url == url:
            #     return server
            pass
        
        # Fallback
        return self.server_handles[0]
```

**优点：**
- ✅ 只在需要时使用 Router（sibling 分配）
- ✅ 关键路径（父子继承）仍用本地决策
- ✅ 有降级方案

**缺点：**
- ⚠️ 代码复杂度增加
- ⚠️ Sibling 分配时有网络延迟（约 0.3-1ms）

### 3.3 性能对比分析

**场景：Tree Search with 4 branches per node, depth=3**

```
                    root
                     ↓
        ┌────────────┼────────────┬────────────┐
        ↓            ↓            ↓            ↓
     branch0      branch1      branch2      branch3
        ↓            ↓            ↓            ↓
    4 children   4 children   4 children   4 children
```

| 决策点 | 本地策略 | Router策略 | 延迟对比 |
|--------|---------|-----------|---------|
| **root → branch0** | 继承 (0µs) | 继承 (0µs) | 相同 |
| **root → branch1-3** | Round-robin (0µs) | Router决策 (~300µs) | +300µs |
| **branch → children** | 继承 (0µs) | 继承 (0µs) | 相同 |

**总延迟增加：** 约 3 × 300µs = 0.9ms per tree

**Cache 命中率提升：** 约 5-10% (Router 能更智能地分配 siblings)

**结论：** 
- 对于延迟敏感的场景：不建议使用 Router
- 对于吞吐优先的场景：可以考虑 Router

---

## 4. 当前问题的修复

### 4.1 问题诊断

**报错原因：**
```python
output = await server.generate.remote(
    parent_request_id=parent_request_id,  # ❌ SGLang 不支持此参数
)
```

SGLang 的 `generate()` 方法签名：
```python
async def generate(
    self,
    request_id: str,
    prompt_ids: list[int],
    sampling_params: dict,
    image_data: Optional[Any] = None,
) -> TokenOutput:
```

**不接受 `parent_request_id` 参数！**

### 4.2 修复方案

#### 立即修复（推荐）

移除 `parent_request_id` 参数，信任 SGLang 的 RadixAttention 自动匹配：

```python
async def generate_with_parent(
    self,
    request_id: str,
    parent_request_id: Optional[str],
    prompt_ids: list[int],
    sampling_params: dict[str, Any],
    image_data: Optional[list[Any]] = None,
) -> list[int]:
    """
    Generate with tree-aware server allocation.
    
    Note: SGLang's RadixAttention automatically detects prefix matches
    within the same server. We don't need to pass parent_request_id.
    """
    # Register tree node (for our own routing logic)
    if parent_request_id:
        parent_metadata = self.tree_metadata.get(parent_request_id)
        if parent_metadata:
            self.register_tree_node(
                request_id=request_id,
                parent_id=parent_request_id,
                depth=parent_metadata.depth + 1,
                branch_idx=len(self.parent_to_children.get(parent_request_id, [])),
            )
    
    # Choose server with tree-aware strategy
    # This ensures parent-child go to same server for prefix sharing
    server = self._choose_server_for_tree(request_id)
    
    # Direct generation (no parent_request_id needed)
    output = await server.generate.remote(
        request_id=request_id,
        prompt_ids=prompt_ids,
        sampling_params=sampling_params,
        image_data=image_data,
    )
    
    return output.token_ids
```

#### 日志优化

移除误导性的 DEBUG 日志：

```python
# 删除这些日志
# logger.debug(f"Parent prefix sharing not supported, using standard generation: {e}")
# logger.debug(f"Using generate_with_parent (prefix sharing enabled)")

# 改为更准确的描述
logger.debug(
    f"Generated {len(output.token_ids)} tokens for {request_id} "
    f"(server={server}, parent={parent_request_id})"
)
```

---

## 5. 总结与建议

### 5.1 当前最优方案

**立即行动（0.5天）：**
1. ✅ 修复 `parent_request_id` 报错
2. ✅ 优化日志输出
3. ✅ 信任现有的 `_choose_server_for_tree` 策略

**短期（1-3个月）：**
- ⚠️ **不建议**接入 SGL Router
- 原因：工程成本高（7-11周），ROI 低（< 10%）

**长期（6个月+）：**
- 观望 verl 官方的 Router 支持
- 如果场景扩展到在线服务，可以考虑混合策略

### 5.2 性能优化建议

**现有实现已经很优秀：**

| 维度 | 评分 | 说明 |
|------|------|------|
| **Prefix 复用** | ⭐⭐⭐⭐⭐ | 父子继承策略确保同server |
| **负载均衡** | ⭐⭐⭐⭐ | Sibling 分散策略合理 |
| **代码简洁** | ⭐⭐⭐⭐⭐ | 逻辑清晰，易维护 |
| **延迟** | ⭐⭐⭐⭐⭐ | 无额外网络开销 |

**可能的优化方向：**

1. **动态调整阈值**
   ```python
   # 根据实际负载动态调整 sibling_threshold
   if avg_server_load > 0.8:
       self.sibling_threshold = 2  # 更早分散
   else:
       self.sibling_threshold = 4  # 更多复用
   ```

2. **Server 健康检查**
   ```python
   async def _choose_server_with_health_check(self, request_id):
       server = self._choose_server_for_tree(request_id)
       
       # 快速健康检查
       if not await self._is_server_healthy(server):
           # 选择备用 server
           server = self._fallback_server_selection(request_id)
       
       return server
   ```

3. **Cache 统计**
   ```python
   def log_cache_statistics(self):
       """定期输出 cache 命中统计"""
       parent_child_same_server = 0
       parent_child_diff_server = 0
       
       for request_id, metadata in self.tree_metadata.items():
           if metadata.parent_id:
               parent_server = self.tree_metadata[metadata.parent_id].server
               if metadata.server == parent_server:
                   parent_child_same_server += 1
               else:
                   parent_child_diff_server += 1
       
       cache_hit_rate = parent_child_same_server / (parent_child_same_server + parent_child_diff_server)
       logger.info(f"Tree prefix sharing rate: {cache_hit_rate:.2%}")
   ```

---

## 附录：相关代码位置

- `tree_search/tree_server_manager.py`: TreeAwareLLMServerManager
- `tree_search/tree_agent_loop.py`: TreeAgentLoop._generate_with_prefix
- `tree_search/tree_rollout_worker.py`: TreeAgentLoopWorker
- `verl/verl/experimental/agent_loop/agent_loop.py`: AsyncLLMServerManager
- `verl/verl/workers/rollout/sglang_rollout/http_server_engine.py`: Router预留接口

