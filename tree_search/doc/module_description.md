## 四个模块的功能分析与对比

### 架构层次对应关系

```
verl 原始架构              tree_search 扩展架构
================          ====================
[Trainer]                 [Trainer] (未修改)
    ↓                         ↓
AgentLoopManager    →    TreeAgentLoopManager (简单继承)
    ↓                         ↓
AgentLoopWorker     →    TreeAgentLoopWorker (核心扩展)
    ↓                         ↓
├─ AsyncLLMServerManager → TreeAwareLLMServerManager (智能调度)
└─ Agent Loop Registry
    ├─ single_turn_agent
    ├─ tool_agent
    └─ tree_agent    →    TreeAgentLoop (新增)
```

---

### 1. **tree_agent_loop.py** - 核心采样逻辑

**对应模块**：`SingleTurnAgentLoop` / `ToolAgentLoop` (verl)

**功能定位**：Agent Loop 实现层

**核心功能**：
- **BFS 树展开**：每个节点生成 `n_branches` 个分支
- **多轮对话**：支持 tool calling 的树形采样
- **前缀共享**：调用 `server_manager.generate_with_parent()` 复用前缀
- **返回多轨迹**：返回所有叶子节点作为独立轨迹

**关键区别**：
| 特性 | verl 标准 Agent Loop | TreeAgentLoop |
|------|---------------------|---------------|
| **返回值** | 1 个 `AgentLoopOutput` | 1 个 `AgentLoopOutput` + `extra_fields["trajectories"]` (N个) |
| **采样策略** | 单轨迹线性采样 | BFS 树形多分支采样 |
| **数据结构** | 无状态 | `TreeNode` 维护父子关系 |
| **Server 调用** | `server_manager.generate()` | `server_manager.generate_with_parent()` |

**作用环节**：
```
Dataset (agent_name="tree_agent")
    ↓
TreeAgentLoop.run() 
    ↓ BFS 层级展开
[root] 
  ├─ [branch_0] → [leaf_0, leaf_1, leaf_2]
  ├─ [branch_1] → [leaf_3, leaf_4, leaf_5]
  └─ [branch_2] → [leaf_6, leaf_7, leaf_8]
    ↓
返回 AgentLoopOutput(extra_fields={
    "trajectories": [9条叶子轨迹],
    "tree_structure": {...}
})
```

---

### 2. **tree_worker.py** - 数据打平与注册

**对应模块**：`AgentLoopWorker` (verl)

**功能定位**：Worker 进程层

**核心功能**：
1. **注册 TreeAgentLoop**：导入触发 `@register("tree_agent")`
2. **替换 Server Manager**：用 `TreeAwareLLMServerManager` 替换标准版
3. **树输出打平**：将 N 条轨迹展开为独立样本
4. **元数据传递**：在 `non_tensor_batch` 中添加树结构信息

**关键区别**：
| 特性 | AgentLoopWorker | TreeAgentLoopWorker |
|------|----------------|---------------------|
| **Server Manager** | `AsyncLLMServerManager` | `TreeAwareLLMServerManager` |
| **输出处理** | 直接 `_postprocess()` | 先展开树 → 再 `_postprocess()` |
| **Batch 扩展** | batch_size = N | batch_size = N × M (M=叶子数) |
| **元数据注入** | 标准字段 | + `__tree_metadata__`, `__is_tree_search__` |

**作用环节**：
```
AgentLoopWorker.generate_sequences(batch[32])
    ↓ 并发执行 32 个 agent loop
[32 个 AgentLoopOutput]
    ↓ TreeAgentLoopWorker 检测树输出
展开：32 个树 × 每树 9 条轨迹 = 288 条
    ↓ _pad_trajectory() 逐条 padding
[288 个 _InternalAgentLoopOutput]
    ↓ _postprocess() 合并
DataProto(batch_size=288, non_tensor_batch={
    "__tree_metadata__": [...],
    "__sample_to_tree_map__": [0,0,0,0,0,0,0,0,0, 1,1,1,...]
})
```

---

### 3. **tree_server_manager.py** - 智能 Server 调度

**对应模块**：`AsyncLLMServerManager` (verl)

**功能定位**：Server 资源管理层

**核心功能**：
1. **父子继承策略**：子节点优先使用父节点的 server（prefix cache 命中）
2. **负载均衡**：父 server 过载时分配到其他 server
3. **兄弟分散**：多个兄弟节点分布到不同 server
4. **树节点追踪**：维护 `tree_metadata` 和 `parent_to_children` 关系

**关键区别**：
| 特性 | AsyncLLMServerManager | TreeAwareLLMServerManager |
|------|----------------------|--------------------------|
| **调度策略** | 轮询 / 最少请求数 | 父子继承 + 负载感知 |
| **新增方法** | - | `register_tree_node()`, `generate_with_parent()` |
| **状态维护** | 无状态（仅请求计数） | 有状态（树结构、父子关系） |
| **Prefix 优化** | SGLang 自动 | 显式 parent_request_id 传递 |

**作用环节**：
```
TreeAgentLoop 生成节点
    ↓
register_tree_node(request_id, parent_id, depth, branch_idx)
    ↓ 记录树结构
generate_with_parent(request_id, parent_request_id, ...)
    ↓ 智能选择 server
策略 1: parent server 未过载 → 继承（命中 prefix cache）
策略 2: parent server 过载 → 负载均衡到其他 server
策略 3: 兄弟数 ≥ threshold → round-robin 分散
    ↓
SGLang Server 生成（自动 prefix sharing）
```

---

### 4. **tree_rollout_manager.py** - Worker 创建委托

**对应模块**：`AgentLoopManager` (verl)

**功能定位**：Manager 层（非常薄的包装）

**核心功能**：
- **唯一变化**：Override `_init_agent_loop_workers()` 创建 `TreeAgentLoopWorker` 而非 `AgentLoopWorker`

**关键区别**：
| 特性 | AgentLoopManager | TreeAgentLoopManager |
|------|-----------------|---------------------|
| **Worker 类型** | `AgentLoopWorker` | `TreeAgentLoopWorker` |
| **其他功能** | 完全继承 | 完全继承 |

**作用环节**：
```
Trainer 初始化
    ↓
创建 TreeAgentLoopManager (通过 monkey patch)
    ↓
_init_agent_loop_workers()
    ↓ 创建 Ray actors
[TreeAgentLoopWorker, TreeAgentLoopWorker, ...]
    ↓
后续调用 generate_sequences() 时使用这些 workers
```

---

## 数据流完整示意

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Trainer 初始化                                           │
│    main_tree_ppo.py monkey patch:                          │
│    AgentLoopManager → TreeAgentLoopManager                 │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. TreeAgentLoopManager._init_agent_loop_workers()        │
│    创建 TreeAgentLoopWorker (Ray actors)                   │
│    └─ __init__: 导入 TreeAgentLoop (注册)                 │
│    └─ __init__: 创建 TreeAwareLLMServerManager            │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. 训练循环 - Rollout 阶段                                 │
│    Dataset: agent_name="tree_agent" (32 samples)          │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. TreeAgentLoopWorker.generate_sequences()               │
│    并发执行 32 个 TreeAgentLoop.run()                      │
│    ├─ TreeAgentLoop: BFS 树展开（每树9条轨迹）             │
│    │   └─ TreeAwareLLMServerManager: 智能调度 + prefix共享 │
│    └─ 返回 32 个 AgentLoopOutput(extra_fields含树信息)    │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. TreeAgentLoopWorker 展开 & 打平                        │
│    32 树 × 9 轨迹 = 288 条独立样本                         │
│    每条添加: tree_metadata, sample_to_tree_map            │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. 返回 DataProto(batch_size=288)                         │
│    batch: {prompts, responses, ...}  # 标准格式           │
│    non_tensor_batch: {                                     │
│        __tree_metadata__: [...],                          │
│        __is_tree_search__: [...],                         │
│        __sample_to_tree_map__: [0,0,...,31,31,...]       │
│    }                                                       │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. 后续 verl 流程（完全兼容）                              │
│    Reward → Advantage (tree-aware) → PPO Update           │
└─────────────────────────────────────────────────────────────┘
```

---

## 设计亮点

### 1. **最小侵入性**
- ✅ 零修改 verl 源码
- ✅ 通过继承扩展功能
- ✅ Monkey patch 仅在启动时

### 2. **完全兼容性**
- ✅ 打平后的 batch 完全符合 verl 标准
- ✅ 通过 `non_tensor_batch` 传递额外信息
- ✅ 混合 batch（tree + non-tree）也能处理

### 3. **模块化清晰**
| 层次 | 职责 | 可替换性 |
|------|------|---------|
| TreeAgentLoop | 采样逻辑 | 可替换为其他树策略 |
| TreeAwareLLMServerManager | Server 调度 | 可替换为其他调度策略 |
| TreeAgentLoopWorker | 数据转换 | 固定（接口适配层） |
| TreeAgentLoopManager | Worker 创建 | 固定（简单委托） |

### 4. **灵活扩展**
- Tree config 独立管理（`TreeConfigManager`）
- 支持不同的 advantage 计算模式
- 可视化、统计功能独立解耦

