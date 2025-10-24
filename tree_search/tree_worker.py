"""
TreeAgentLoopWorker - 独立的 tree-based agent loop worker

不修改 verl 原代码，而是作为一个独立的 worker 实现。
通过 non_tensor_batch 传递树结构信息，与现有数据流兼容。
"""
import asyncio
import logging
import os
from typing import Any, Optional

import numpy as np
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopWorker,
    AsyncLLMServerManager,
    RewardManagerWorker,
    _agent_loop_registry,
    _DummyConfig,
)
from verl.protocol import DataProto
from verl.utils import hf_tokenizer, hf_processor
from verl.utils.fs import copy_to_local
from verl.utils.rollout_trace import RolloutTraceConfig

from .tree_server_manager import TreeAwareLLMServerManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TreeAgentLoopWorker:
    """
    Tree-based Agent Loop Worker - 继承自 AgentLoopWorker
    
    主要差异：
    1. 使用 TreeAwareLLMServerManager 支持 prefix sharing
    2. 处理树形输出，将多个叶子轨迹展平
    3. 在 non_tensor_batch 中携带树结构信息
    """
    
    def __init__(
        self, 
        config: DictConfig, 
        server_handles: list[ray.actor.ActorHandle], 
        rm_executor=None
    ):
        """初始化 TreeAgentLoopWorker"""
        self.config = config
        self.rm_executor = rm_executor
        
        # 初始化 tokenizer 和 processor
        model_path = config.actor_rollout_ref.model.path
        self.model_name = "/".join(model_path.split("/")[-2:])
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
        self.processor = hf_processor(local_path, trust_remote_code=True)
        
        # 加载 agent loop 配置
        agent_loop_config_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        if agent_loop_config_path:
            agent_loop_configs = OmegaConf.load(agent_loop_config_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config
        
        if self.config.actor_rollout_ref.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = self.config.actor_rollout_ref.model.custom_chat_template
            self.tokenizer.chat_template = self.config.actor_rollout_ref.model.custom_chat_template
        
        # ========== 关键差异：使用 TreeAwareLLMServerManager ==========
        multi_turn_config = config.actor_rollout_ref.rollout.multi_turn
        n_branches = multi_turn_config.get('n_branches', 1)
        
        if n_branches > 1:
            logger.info(f"Using TreeAwareLLMServerManager with n_branches={n_branches}")
            self.server_manager = TreeAwareLLMServerManager(
                config=config,
                server_handles=server_handles,
                max_cache_size=10000,
                max_load_threshold=multi_turn_config.get('max_load_threshold', 50),
                sibling_threshold=multi_turn_config.get('sibling_threshold', 2),
            )
        else:
            # 单分支时使用标准 manager
            from verl.experimental.agent_loop.agent_loop import AsyncLLMServerManager
            logger.info("Using standard AsyncLLMServerManager")
            self.server_manager = AsyncLLMServerManager(config, server_handles)
        
        # 初始化 reward manager worker
        self.reward_manager_worker = RewardManagerWorker.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            ),
        ).remote(self.config, local_path, self.rm_executor)
        
        # 初始化 trace config
        trace_config = self.config.actor_rollout_ref.rollout.get("trace", {})
        RolloutTraceConfig.init(
            self.config.trainer.project_name,
            self.config.trainer.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
        )
        
        # Tree-specific 配置
        self.n_branches = n_branches
        self.max_tree_depth = multi_turn_config.get('max_tree_depth', 3)
        self.tree_mode = multi_turn_config.get('tree_mode', 'full')
        
        # Batch size 检查参数（使用 + 前缀）
        self.tree_max_batch_size = config.get('+tree_max_batch_size', None)
        
        logger.info(
            f"TreeAgentLoopWorker initialized: "
            f"n_branches={self.n_branches}, "
            f"max_depth={self.max_tree_depth}, "
            f"mode={self.tree_mode}, "
            f"max_batch_size={self.tree_max_batch_size}"
        )
    
    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """
        生成序列 - 覆盖父类方法以处理树形输出
        
        关键流程：
        1. 运行 agent loop (tree_agent 会返回多个轨迹)
        2. 展平树结构到标准 batch 格式
        3. 在 non_tensor_batch 中保存树结构元数据
        4. 计算 reward
        """
        # 调用父类的 generate_sequences，但会拦截 tree_agent 的输出
        original_postprocess = self._postprocess
        self._postprocess = self._postprocess_with_tree_support
        
        try:
            result = await super().generate_sequences(batch)
            return result
        finally:
            self._postprocess = original_postprocess
    
    def _postprocess_with_tree_support(self, inputs: list) -> DataProto:
        """
        后处理 - 支持树形输出
        
        检测是否是树形输出（dict with 'trajectories'），
        如果是则展平并添加树结构元数据。
        """
        # 检查是否是树形输出
        if inputs and isinstance(inputs[0], dict) and "trajectories" in inputs[0]:
            logger.info(f"Detected tree search output, flattening {len(inputs)} trees")
            return self._postprocess_tree_outputs(inputs)
        else:
            # 标准输出，调用父类方法
            from verl.experimental.agent_loop.agent_loop import _InternalAgentLoopOutput
            return self._postprocess_standard(inputs)
    
    def _postprocess_tree_outputs(self, tree_outputs: list[dict]) -> DataProto:
        """
        处理树形输出 - 核心转换逻辑
        
        输入: [
            {
                "trajectories": [AgentLoopOutput, ...],
                "tree_structure": {...},
                "metrics": {...}
            },
            ...
        ]
        
        输出: DataProto with:
            - batch: 标准张量格式（所有叶子展平）
            - non_tensor_batch: 包含树结构元数据
        """
        from verl.experimental.agent_loop.agent_loop import _InternalAgentLoopOutput
        
        # 展平所有树的所有轨迹
        all_internal_outputs = []
        tree_metadata_list = []
        sample_to_tree_map = []  # [(tree_idx, leaf_idx), ...]
        
        prompt_length = self.config.actor_rollout_ref.rollout.prompt_length
        response_length = self.config.actor_rollout_ref.rollout.response_length
        
        for tree_idx, tree_output in enumerate(tree_outputs):
            trajectories = tree_output["trajectories"]
            tree_structure = tree_output["tree_structure"]
            
            # 记录树结构
            tree_metadata_list.append(tree_structure)
            
            # 转换每个轨迹
            for leaf_idx, traj in enumerate(trajectories):
                # 转换为 _InternalAgentLoopOutput
                internal_output = self._convert_to_internal_output(
                    traj, prompt_length, response_length
                )
                all_internal_outputs.append(internal_output)
                sample_to_tree_map.append((tree_idx, leaf_idx))
        
        if not all_internal_outputs:
            raise ValueError("No trajectories generated from tree search")
        
        # 检查 batch size
        actual_batch_size = len(all_internal_outputs)
        if self.tree_max_batch_size and actual_batch_size > self.tree_max_batch_size:
            logger.warning(
                f"Tree rollout generated {actual_batch_size} samples, "
                f"exceeding max_batch_size={self.tree_max_batch_size}. "
                f"Consider reducing n_branches or max_tree_depth."
            )
        
        logger.info(
            f"Flattened {len(tree_outputs)} trees into {actual_batch_size} trajectories "
            f"(avg {actual_batch_size / len(tree_outputs):.1f} leaves per tree)"
        )
        
        # 调用标准后处理生成 batch
        data_proto = self._postprocess_standard(all_internal_outputs)
        
        # ========== 添加树结构元数据到 non_tensor_batch ==========
        data_proto.non_tensor_batch["__tree_metadata__"] = np.array(tree_metadata_list, dtype=object)
        data_proto.non_tensor_batch["__sample_to_tree_map__"] = np.array(sample_to_tree_map, dtype=object)
        data_proto.non_tensor_batch["__is_tree_search__"] = np.array([True] * actual_batch_size, dtype=bool)
        
        # 添加树统计信息用于监控
        total_leaves = sum(m.get("n_leaves", 0) for m in tree_metadata_list)
        avg_leaves = total_leaves / len(tree_metadata_list) if tree_metadata_list else 0
        max_depth = max(m.get("max_depth", 0) for m in tree_metadata_list) if tree_metadata_list else 0
        
        data_proto.non_tensor_batch["__tree_stats__"] = {
            "n_trees": len(tree_metadata_list),
            "total_leaves": total_leaves,
            "avg_leaves_per_tree": avg_leaves,
            "max_depth": max_depth,
            "n_branches": self.n_branches,
        }
        
        return data_proto
    
    def _postprocess_standard(self, inputs: list) -> DataProto:
        """标准后处理 - 直接复用父类逻辑"""
        # 提取父类的 _postprocess 实现
        # 由于我们继承了 AgentLoopWorker，直接调用原始实现
        
        # Convert lists back to tensors and stack them to create a batch.
        prompt_ids = torch.cat([input.prompt_ids for input in inputs], dim=0)
        response_ids = torch.cat([input.response_ids for input in inputs], dim=0)
        response_mask = torch.cat([input.response_mask for input in inputs], dim=0)
        attention_mask = torch.cat([input.attention_mask for input in inputs], dim=0)
        input_ids = torch.cat([input.input_ids for input in inputs], dim=0)
        position_ids = torch.cat([input.position_ids for input in inputs], dim=0)
        
        optional_outputs = {}
        if inputs[0].response_logprobs is not None:
            optional_outputs["rollout_log_probs"] = torch.cat([input.response_logprobs for input in inputs], dim=0)
        
        batch = TensorDict(
            {
                "prompts": prompt_ids,
                "responses": response_ids,
                "response_mask": response_mask,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                **optional_outputs,
            },
            batch_size=len(inputs),
        )
        
        scores = [input.reward_score for input in inputs]
        if all(score is not None for score in scores):
            prompt_length = prompt_ids.size(1)
            response_length = attention_mask[:, prompt_length:].sum(dim=1) - 1
            rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
            rm_scores[torch.arange(response_mask.size(0)), response_length] = torch.tensor(scores, dtype=torch.float32)
            batch["rm_scores"] = rm_scores
        
        non_tensor_batch = {
            "__num_turns__": np.array([input.num_turns for input in inputs], dtype=np.int32),
        }
        
        # Add reward_extra_info to non_tensor_batch
        reward_extra_infos = [input.extra_fields.get("reward_extra_info", {}) for input in inputs]
        if reward_extra_infos and reward_extra_infos[0]:
            reward_extra_keys = list(reward_extra_infos[0].keys())
            for key in reward_extra_keys:
                non_tensor_batch[key] = np.array([info.get(key) for info in reward_extra_infos])
        
        # Add multi_modal_inputs to non_tensor_batch if any samples have them
        multi_modal_inputs_list = [input.multi_modal_inputs for input in inputs]
        if any(mmi is not None for mmi in multi_modal_inputs_list):
            non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs_list, dtype=object)
        
        metrics = [input.metrics.model_dump() for input in inputs]
        
        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info={"metrics": metrics}
        )
    
    def _convert_to_internal_output(self, traj, prompt_length, response_length):
        """将 AgentLoopOutput 转换为 _InternalAgentLoopOutput"""
        from verl.experimental.agent_loop.agent_loop import _InternalAgentLoopOutput
        
        # Pad prompts (left pad)
        self.tokenizer.padding_side = "left"
        prompt_output = self.tokenizer.pad(
            [{"input_ids": traj.prompt_ids}],
            padding="max_length",
            max_length=prompt_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        prompt_ids_padded = prompt_output["input_ids"]
        prompt_attention_mask = prompt_output["attention_mask"]
        
        # Pad responses (right pad)
        self.tokenizer.padding_side = "right"
        response_output = self.tokenizer.pad(
            [{"input_ids": traj.response_ids}],
            padding="max_length",
            max_length=response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        response_ids_padded = response_output["input_ids"]
        response_attention_mask = response_output["attention_mask"]
        
        # Pad response mask
        response_mask_output = self.tokenizer.pad(
            [{"input_ids": traj.response_mask}],
            padding="max_length",
            max_length=response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        response_mask_padded = response_mask_output["input_ids"]
        response_mask_padded = response_mask_padded * response_attention_mask
        
        # Combine
        input_ids = torch.cat([prompt_ids_padded, response_ids_padded], dim=1)
        attention_mask = torch.cat([prompt_attention_mask, response_attention_mask], dim=1)
        position_ids = (attention_mask.cumsum(dim=1) - 1) * attention_mask
        
        return _InternalAgentLoopOutput(
            prompt_ids=prompt_ids_padded,
            response_ids=response_ids_padded,
            input_ids=input_ids,
            position_ids=position_ids,
            response_mask=response_mask_padded,
            attention_mask=attention_mask,
            response_logprobs=None,
            multi_modal_inputs=traj.multi_modal_data,
            reward_score=traj.reward_score,
            num_turns=traj.num_turns,
            metrics=traj.metrics,
            extra_fields=traj.extra_fields,
        )

