# 增强日志系统 - 诊断树扩展失败问题

## 概述

本文档描述了为诊断树搜索生成失败而增强的日志系统。这些日志将帮助定位为什么在验证阶段会出现空 response_ids 导致的 tokenizer.pad 错误。

## 修改的文件

### 1. `tree_agent_loop.py` - 核心生成逻辑
增强了以下函数的日志：

#### `_expand_layer()` - 层级扩展
**新增日志**：
- ✓ 每层扩展任务数量和已终止节点数
- ✓ 并发执行时间统计
- ✓ 详细的成功/失败/终止节点统计
- ✓ 异常类型分类统计（exception_types）
- ✓ 每个失败分支的完整堆栈信息
- ✓ 全部失败时的 CRITICAL 警告

**关键输出示例**：
```
[TreeAgentLoop._expand_layer] Expansion results:
  ✓ Next layer nodes: 0
  ✓ Terminal (leaves): 0
  ✗ Failed: 1
  Exception breakdown: {'ValueError': 1}
CRITICAL: ALL 1 expansion tasks FAILED!
```

#### `_expand_branch()` - 单分支扩展
**新增日志**：
- ✓ 扩展前的详细上下文（parent、depth、prompt长度等）
- ✓ 采样参数完整记录
- ✓ 生成耗时统计
- ✓ **空响应检测**：如果生成了空 response_ids，立即抛出 ValueError
- ✓ 失败时的完整异常信息和堆栈

**关键检查点**：
```python
if len(response_ids) == 0:
    logger.error("ERROR: generated EMPTY response_ids!")
    raise ValueError("LLM generation returned empty response_ids")
```

#### `_generate_with_prefix()` - LLM 生成调用
**新增日志**：
- ✓ 生成前的完整参数（request_id、prompt长度、temperature等）
- ✓ 是否使用前缀共享的标记
- ✓ 生成结果的 token 数量
- ✓ 失败时的详细错误信息和堆栈

#### `run()` - 主入口应急生成逻辑
**新增日志**：
- ✓ 当 all_leaves 为空时的完整诊断信息
- ✓ 树配置状态（enabled、n_branches）
- ✓ 采样参数、root prompt 长度
- ✓ Server manager 类型
- ✓ 应急生成的成功/失败状态
- ✓ 失败时的 5 种可能原因列表：
  1. SGLang/vLLM 服务器未响应
  2. 服务器崩溃或重启
  3. 网络连接问题
  4. 服务器过载（内存/计算）
  5. 模型配置无效

### 2. `tree_ppo_trainer.py` - 验证逻辑
增强了 `_validate_with_standard_rollout()` 函数：

**新增日志**：
- ✓ 进入/退出验证模式的明确标记（带分隔线）
- ✓ n_branches 临时修改的记录
- ✓ 验证成功后的 metrics 输出
- ✓ 验证失败时的异常捕获和记录
- ✓ 配置恢复的确认日志

**输出格式**：
```
================================================
ENTERING VALIDATION MODE
================================================
Temporarily set n_branches=1 (was 2)
Tree expansion effectively disabled for validation
================================================
```

### 3. `tree_rollout_worker.py` - Worker 层
增强了 `_run_agent_loop()` 函数：

**新增日志**：
- ✓ Agent loop 启动时的完整上下文
- ✓ 验证模式标记
- ✓ Agent loop 完成后的输出统计
- ✓ Agent loop 失败时的详细错误
- ✓ tokenizer.pad 失败时的超详细诊断信息

**关键诊断点**：
```
[TreeAgentLoopWorker._run_agent_loop] CRITICAL: tokenizer.pad returned non-tensor!
Sample index: X
Agent name: tree_agent
Validation mode: True
Response IDs length: 0
This indicates TreeAgentLoop returned empty response_ids
Review TreeAgentLoop logs above for root cause
```

---

## 如何使用日志诊断问题

### 步骤 1: 启用详细日志
在运行脚本前设置环境变量：
```bash
export VERL_LOGGING_LEVEL=INFO  # 或 DEBUG 以获得更多信息
```

### 步骤 2: 运行验证并捕获日志
```bash
python tree_search/main_tree_ppo.py [your_args] 2>&1 | tee validation_debug.log
```

### 步骤 3: 分析日志顺序

**日志链路追踪顺序**：
```
1. [TreePPOTrainer] ENTERING VALIDATION MODE
   ↓
2. [TreeAgentLoopWorker._run_agent_loop] Starting agent loop for sample X
   ↓
3. [TreeAgentLoop._expand_layer] Expanding N nodes with n_branches=1
   ↓
4. [TreeAgentLoop._expand_branch] Starting expansion for request_id
   ↓
5. [TreeAgentLoop._generate_with_prefix] Calling LLM generation
   ↓
6. 【关键分支点】生成成功 or 失败？
   
   成功路径:
   [TreeAgentLoop._expand_branch] generated N tokens
   
   失败路径:
   [TreeAgentLoop._generate_with_prefix] LLM generation FAILED
   → [TreeAgentLoop._expand_branch] EXPANSION FAILED
   → [TreeAgentLoop._expand_layer] Branch X FAILED
   → [TreeAgentLoop._expand_layer] CRITICAL: ALL tasks FAILED
   → [TreeAgentLoop] CRITICAL: No leaves generated
   → [TreeAgentLoop] Attempting EMERGENCY generation
   
   应急生成也失败:
   → [TreeAgentLoop] Emergency generation FAILED
   → [TreeAgentLoop] Possible causes: [1-5列表]
   
   最终:
   → [TreeAgentLoopWorker._run_agent_loop] CRITICAL: tokenizer.pad returned non-tensor
```

### 步骤 4: 识别根本原因

查找以下关键错误标记：

#### 模式 A: LLM 服务器问题
```
[TreeAgentLoop._generate_with_prefix] LLM generation FAILED
Exception type: ConnectionError / TimeoutError / RuntimeError
```
**解决方案**: 检查 SGLang/vLLM 服务器状态

#### 模式 B: 生成空响应
```
[TreeAgentLoop._expand_branch] ERROR: generated EMPTY response_ids!
Prompt length: X
Sampling params: {...}
```
**解决方案**: 
- 检查采样参数是否合理（temperature, top_p）
- 检查 prompt 是否过长导致无法生成
- 检查模型配置

#### 模式 C: 所有分支失败
```
[TreeAgentLoop._expand_layer] CRITICAL: ALL X expansion tasks FAILED!
Exception breakdown: {'ValueError': X}
```
**解决方案**: 向上查找第一个 ValueError 的详细堆栈

#### 模式 D: 应急生成失败
```
[TreeAgentLoop] Emergency generation FAILED
Possible causes:
  1. SGLang/vLLM server not responding
  2. Server crashed or restarted
  ...
```
**解决方案**: 逐一排查列出的 5 种可能原因

---

## 预期输出示例

### 正常验证（成功）
```
[TreePPOTrainer] ENTERING VALIDATION MODE
[TreePPOTrainer] Temporarily set n_branches=1 (was 2)
[TreeAgentLoopWorker._run_agent_loop] Starting agent loop for sample 0
[TreeAgentLoopWorker._run_agent_loop]   Validation mode: True
[TreeAgentLoop._expand_layer] Expanding 1 nodes with n_branches=1
[TreeAgentLoop._expand_branch] Starting expansion for xxx_root_b0
[TreeAgentLoop._expand_branch]   Prompt length: 1234 tokens
[TreeAgentLoop._generate_with_prefix] Calling LLM generation
[TreeAgentLoop._generate_with_prefix] Generated 256 tokens
[TreeAgentLoop._expand_branch] generated 256 tokens (time: 2.34s)
[TreeAgentLoop._expand_layer] Expansion results:
  ✓ Next layer nodes: 0
  ✓ Terminal (leaves): 1
  ✗ Failed: 0
[TreeAgentLoop] Tree search completed: 1 leaf trajectories from 1 layers
[TreeAgentLoopWorker._run_agent_loop] Agent loop completed for sample 0
[TreeAgentLoopWorker._run_agent_loop]   Response tokens: 256
[TreePPOTrainer] Validation completed successfully
[TreePPOTrainer] EXITING VALIDATION MODE
```

### 异常验证（失败）
```
[TreePPOTrainer] ENTERING VALIDATION MODE
[TreeAgentLoopWorker._run_agent_loop] Starting agent loop for sample 0
[TreeAgentLoop._expand_layer] Expanding 1 nodes with n_branches=1
[TreeAgentLoop._expand_branch] Starting expansion for xxx_root_b0
[TreeAgentLoop._generate_with_prefix] Calling LLM generation
[TreeAgentLoop._generate_with_prefix] LLM generation FAILED
  Error type: ConnectionError
  Error message: Connection refused to http://localhost:30000
[TreeAgentLoop._expand_branch] ======== EXPANSION FAILED ========
  Exception type: ConnectionError
[TreeAgentLoop._expand_layer] -------- Branch 0 FAILED --------
  Exception type: ConnectionError
[TreeAgentLoop._expand_layer] CRITICAL: ALL 1 expansion tasks FAILED!
[TreeAgentLoop] ===============================================
[TreeAgentLoop] CRITICAL: No leaves generated in tree expansion!
[TreeAgentLoop] Attempting EMERGENCY generation from root...
[TreeAgentLoop] Emergency generation FAILED
[TreeAgentLoop] Possible causes:
  1. SGLang/vLLM server not responding  <-- 最可能
[TreeAgentLoopWorker._run_agent_loop] CRITICAL: tokenizer.pad returned non-tensor!
  This indicates TreeAgentLoop returned empty response_ids
```

---

## 总结

增强的日志系统提供：

1. **完整的调用链追踪** - 从 trainer → worker → agent_loop → generation
2. **多层次的错误捕获** - 每个关键函数都有独立的异常处理
3. **详细的诊断信息** - 参数、状态、耗时、异常堆栈全覆盖
4. **明确的失败原因分析** - 提供可能原因列表
5. **可视化的状态输出** - 使用 ✓/✗ 符号和分隔线

下次遇到问题时，按照本文档的步骤分析日志，应该能快速定位问题根源。

## 下一步行动

1. **运行验证**，收集完整日志
2. **根据日志模式**识别具体失败类型
3. **针对性修复**：
   - 如果是服务器问题 → 重启/检查服务器
   - 如果是参数问题 → 调整采样参数
   - 如果是配置问题 → 检查模型加载
4. 如果仍无法解决，附上完整日志寻求进一步帮助

