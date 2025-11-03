"""
Tree Agent Loop Worker - Extends verl's AgentLoopWorker with tree-specific features.
"""
import asyncio
import logging
import os
from typing import Any

import hydra
import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopOutput,
    RewardManagerWorker,
    _agent_loop_registry,
    _DummyConfig,
    _InternalAgentLoopOutput,
    get_trajectory_info,
)
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask
from verl.utils.rollout_trace import RolloutTraceConfig, rollout_trace_attr


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@ray.remote
class TreeAgentLoopWorker:
    """Agent Loop Worker with TreeAgentLoop and TreeAwareLLMServerManager support.
    
    Key features:
    - Registers TreeAgentLoop via import
    - Uses TreeAwareLLMServerManager for intelligent server scheduling
    - Supports prefix sharing and load balancing for tree structures
    - Flattens tree rollout (N trajectories) into batch format for verl
    """
    
    def __init__(self, config, server_handles, rm_executor=None):
        """Initialize agent loop worker.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
            rm_executor: Optional reward manager executor.
        """
        # Import TreeAgentLoop to trigger @register("tree_agent") decorator
        from tree_search.tree_agent_loop import TreeAgentLoop
        _ = TreeAgentLoop
        
        self.config = config
        self.rm_executor = rm_executor

        # Use TreeAwareLLMServerManager instead of AsyncLLMServerManager
        from tree_search.tree_server_manager import TreeAwareLLMServerManager
        self.server_manager = TreeAwareLLMServerManager(config, server_handles)

        model_path = config.actor_rollout_ref.model.path
        self.model_name = "/".join(model_path.split("/")[-2:])
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
        self.processor = hf_processor(local_path, trust_remote_code=True)

        agent_loop_config_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        if agent_loop_config_path:
            agent_loop_configs = OmegaConf.load(agent_loop_config_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config
        if self.config.actor_rollout_ref.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = self.config.actor_rollout_ref.model.custom_chat_template
            self.tokenizer.chat_template = self.config.actor_rollout_ref.model.custom_chat_template

        self.reward_manager_worker = RewardManagerWorker.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            ),
        ).remote(self.config, local_path, self.rm_executor)

        trace_config = self.config.actor_rollout_ref.rollout.get("trace", {})
        RolloutTraceConfig.init(
            self.config.trainer.project_name,
            self.config.trainer.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
        )
    
    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """
        Generate sequences with tree rollout expansion support.
        
        When tree_agent returns multiple trajectories, we expand them into separate
        samples before postprocessing.
        """
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )

        # override sampling params for validation
        if batch.meta_info.get("validate", False):
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch.non_tensor_batch:
            default_agent_loop = config.agent.default_agent_loop
            batch.non_tensor_batch["agent_name"] = np.array([default_agent_loop] * len(batch), dtype=object)

        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(batch))

        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1), index.tolist(), batch.meta_info.get("validate", False)
        )

        # Run each agent loop
        tasks = []
        for i in range(len(batch)):
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            tasks.append(asyncio.create_task(self._run_agent_loop(sampling_params, trajectory_info[i], **kwargs)))
        outputs = await asyncio.gather(*tasks)
        
        # Expand tree outputs and ensure proper uid propagation
        expanded_outputs = []
        original_sample_indices = []  # Track which original sample each trajectory came from
        
        for sample_idx, output in enumerate(outputs):
            is_tree_output = output.extra_fields.get("is_tree_output", False)
            
            if is_tree_output:
                # Get all trajectories from tree structure
                trajectories = output.extra_fields.get("trajectories", [])
                tree_structure = output.extra_fields.get("tree_structure", {})
                
                # DEBUG: Log received tree_structure
                logger.info(f"[TreeAgentLoopWorker] Sample {sample_idx}: expanding {len(trajectories)} trajectories")
                logger.info(f"[TreeAgentLoopWorker]   tree_structure keys: {list(tree_structure.keys())}")
                logger.info(f"[TreeAgentLoopWorker]   hierarchical_sibling_groups: {'YES' if tree_structure.get('hierarchical_sibling_groups') else 'NO'}")
                logger.info(f"[TreeAgentLoopWorker]   leaf_paths: {'YES' if tree_structure.get('leaf_paths') else 'NO'}")
                
                # Pad each trajectory and propagate metadata
                for traj_idx, traj in enumerate(trajectories):
                    # Each traj is an AgentLoopOutput with list[int]
                    # We need to convert it to _InternalAgentLoopOutput with padding
                    padded_traj = self._pad_trajectory(
                        traj, sample_idx, traj_idx, tree_structure
                    )
                    
                    # Store tree metadata in extra_fields for each trajectory
                    padded_traj.extra_fields["tree_structure"] = tree_structure
                    padded_traj.extra_fields["original_sample_idx"] = sample_idx
                    padded_traj.extra_fields["trajectory_idx"] = traj_idx
                    padded_traj.extra_fields["n_tree_trajectories"] = len(trajectories)
                    
                    expanded_outputs.append(padded_traj)
                    original_sample_indices.append(sample_idx)
            else:
                # Standard output, add as-is
                expanded_outputs.append(output)
                original_sample_indices.append(sample_idx)
        
        # Now call parent's _postprocess with expanded outputs
        data = self._postprocess(expanded_outputs)
        
        # Propagate uid from original samples to all tree trajectories
        # This ensures that all trajectories from the same tree share the same uid
        if "uid" in batch.non_tensor_batch:
            original_uids = batch.non_tensor_batch["uid"]
            expanded_uids = []
            
            for orig_idx in original_sample_indices:
                expanded_uids.append(original_uids[orig_idx])
            
            data.non_tensor_batch["uid"] = np.array(expanded_uids, dtype=object)
            logger.info(f"[TreeAgentLoopWorker] Propagated {len(original_uids)} uids to {len(expanded_uids)} trajectories")
        
        # Add tree metadata to non_tensor_batch with deduplication
        # Key insight: Same tree's tree_structure is replicated across all its leaves
        # We need to deduplicate by original_sample_idx (each input sample generates one tree)
        
        # Step 1: Collect unique trees by original_sample_idx
        tree_id_to_structure = {}  # original_sample_idx -> tree_structure
        tree_id_to_leaf_indices = {}  # original_sample_idx -> list of global sample indices
        
        is_tree_flags = []
        
        for sample_idx, output in enumerate(expanded_outputs):
            orig_idx = output.extra_fields.get("original_sample_idx", -1)
            traj_idx = output.extra_fields.get("trajectory_idx", -1)
            tree_struct = output.extra_fields.get("tree_structure")
            
            if tree_struct and orig_idx >= 0:
                # This is a tree sample
                is_tree_flags.append(True)
                
                # Store tree_structure (only once per unique tree)
                if orig_idx not in tree_id_to_structure:
                    tree_id_to_structure[orig_idx] = tree_struct
                    tree_id_to_leaf_indices[orig_idx] = []
                
                # Track which samples belong to this tree
                tree_id_to_leaf_indices[orig_idx].append(sample_idx)
            else:
                # Non-tree sample
                is_tree_flags.append(False)
        
        if any(is_tree_flags):
            # Step 2: Build deduplicated unique_tree_structures list
            # Sort by original_sample_idx to ensure deterministic ordering
            unique_tree_structures = []
            orig_idx_to_tree_idx = {}  # original_sample_idx -> tree_idx in unique list
            
            for tree_idx, orig_idx in enumerate(sorted(tree_id_to_structure.keys())):
                unique_tree_structures.append(tree_id_to_structure[orig_idx])
                orig_idx_to_tree_idx[orig_idx] = tree_idx
            
            # Step 3: Build sample_to_tree_map with correct format: (tree_idx, leaf_idx)
            sample_to_tree_map = []
            
            for output in expanded_outputs:
                orig_idx = output.extra_fields.get("original_sample_idx", -1)
                traj_idx = output.extra_fields.get("trajectory_idx", -1)
                
                if orig_idx >= 0 and orig_idx in orig_idx_to_tree_idx:
                    # This sample belongs to a tree
                    tree_idx = orig_idx_to_tree_idx[orig_idx]
                    sample_to_tree_map.append((tree_idx, traj_idx))
                else:
                    # Non-tree sample
                    sample_to_tree_map.append((-1, -1))
            
            # Step 4: Validate consistency
            for tree_idx, tree_struct in enumerate(unique_tree_structures):
                expected_n_leaves = tree_struct.get("n_leaves", 0)
                
                # Count actual leaves for this tree
                actual_n_leaves = sum(1 for t_idx, _ in sample_to_tree_map if t_idx == tree_idx)
                
                if expected_n_leaves != actual_n_leaves:
                    logger.error(
                        f"[TreeAgentLoopWorker] Tree {tree_idx} inconsistency: "
                        f"expected {expected_n_leaves} leaves, got {actual_n_leaves}"
                    )
                    logger.error(f"[TreeAgentLoopWorker]   Tree structure keys: {list(tree_struct.keys())}")
                    logger.error(f"[TreeAgentLoopWorker]   Sample_to_tree_map for this tree: "
                                f"{[(i, l) for i, (t, l) in enumerate(sample_to_tree_map) if t == tree_idx]}")
            
            # Step 5: Store deduplicated metadata
            data.non_tensor_batch["__tree_metadata__"] = np.array(unique_tree_structures, dtype=object)
            data.non_tensor_batch["__is_tree_search__"] = np.array(is_tree_flags, dtype=bool)
            data.non_tensor_batch["__sample_to_tree_map__"] = np.array(sample_to_tree_map, dtype=object)
            
            # Logging
            logger.info(f"[TreeAgentLoopWorker] Added deduplicated tree metadata:")
            logger.info(f"[TreeAgentLoopWorker]   Unique trees: {len(unique_tree_structures)}")
            logger.info(f"[TreeAgentLoopWorker]   Total samples: {len(expanded_outputs)}")
            logger.info(f"[TreeAgentLoopWorker]   Tree samples: {sum(is_tree_flags)}")
            
            # Debug: Log first few trees
            for i, tree_struct in enumerate(unique_tree_structures[:3]):
                logger.info(f"[TreeAgentLoopWorker]   Tree {i}: n_leaves={tree_struct.get('n_leaves', 'MISSING')}, "
                           f"has_hierarchical_groups={bool(tree_struct.get('hierarchical_sibling_groups'))}, "
                           f"has_leaf_paths={bool(tree_struct.get('leaf_paths'))}")
            
            # Debug: Log sample_to_tree_map format
            logger.info(f"[TreeAgentLoopWorker]   sample_to_tree_map[:5]: {sample_to_tree_map[:5]}")
        
        return data
    
    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        *,
        agent_name: str,
        **kwargs,
    ) -> _InternalAgentLoopOutput:
        """Run agent loop and pad the output."""
        is_validation = trajectory.get("validate", False)
        sample_idx = trajectory.get("sample_index", -1)
        
        logger.info(f"[TreeAgentLoopWorker._run_agent_loop] Starting agent loop for sample {sample_idx}")
        logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Agent: {agent_name}")
        logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Validation mode: {is_validation}")
        logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Sampling params: {sampling_params}")
        
        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            logger.debug(f"[TreeAgentLoopWorker._run_agent_loop] Instantiating {agent_name}...")
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=_DummyConfig(config=self.config),
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
            
            logger.debug(f"[TreeAgentLoopWorker._run_agent_loop] Running agent loop...")
            try:
                output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)
                logger.info(f"[TreeAgentLoopWorker._run_agent_loop] Agent loop completed for sample {sample_idx}")
                logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Prompt tokens: {len(output.prompt_ids)}")
                logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Response tokens: {len(output.response_ids)}")
                logger.info(f"[TreeAgentLoopWorker._run_agent_loop]   Response mask length: {len(output.response_mask)}")
            except Exception as e:
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Agent loop FAILED for sample {sample_idx}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop]   Agent: {agent_name}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop]   Validation: {is_validation}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop]   Exception: {type(e).__name__}: {e}")
                raise

            # Pad prompt and response - with edge case handling for empty sequences
            self.tokenizer.padding_side = "left"
            prompt_output = self.tokenizer.pad(
                {"input_ids": output.prompt_ids},
                padding="max_length",
                max_length=self.config.actor_rollout_ref.rollout.prompt_length,
                return_tensors="pt",
                return_attention_mask=True,
            )
            # Handle edge case: tokenizer.pad should return tensor, not list
            if not isinstance(prompt_output["input_ids"], torch.Tensor):
                raise ValueError(
                    f"tokenizer.pad returned {type(prompt_output['input_ids'])} instead of torch.Tensor "
                    f"for prompt_ids (length={len(output.prompt_ids)}). "
                    f"This likely indicates an issue with the AgentLoop output. "
                    f"Check if TreeAgentLoop is generating valid prompt_ids."
                )
            if prompt_output["input_ids"].dim() == 1:
                prompt_output["input_ids"] = prompt_output["input_ids"].unsqueeze(0)
                prompt_output["attention_mask"] = prompt_output["attention_mask"].unsqueeze(0)

            self.tokenizer.padding_side = "right"
            response_output = self.tokenizer.pad(
                {"input_ids": output.response_ids},
                padding="max_length",
                max_length=self.config.actor_rollout_ref.rollout.response_length,
                return_tensors="pt",
                return_attention_mask=True,
            )
            # Handle edge case: tokenizer.pad should return tensor, not list
            if not isinstance(response_output["input_ids"], torch.Tensor):
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] ===============================================")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] CRITICAL: tokenizer.pad returned non-tensor!")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] ===============================================")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Sample index: {sample_idx}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Agent name: {agent_name}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Validation mode: {is_validation}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Response IDs type: {type(output.response_ids)}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Response IDs length: {len(output.response_ids)}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Response IDs content: {output.response_ids[:50] if len(output.response_ids) > 0 else '(empty)'}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Tokenizer.pad returned: {type(response_output['input_ids'])}")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] ")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] This indicates TreeAgentLoop returned empty response_ids")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] Review TreeAgentLoop logs above for root cause")
                logger.error(f"[TreeAgentLoopWorker._run_agent_loop] ===============================================")
                raise ValueError(
                    f"tokenizer.pad returned {type(response_output['input_ids'])} instead of torch.Tensor "
                    f"for response_ids (length={len(output.response_ids)}). "
                    f"This likely indicates TreeAgentLoop generated empty or invalid response_ids. "
                    f"Check if tree expansion is working correctly during validation. "
                    f"Sample: {sample_idx}, Agent: {agent_name}, Validation: {is_validation}"
                )
            if response_output["input_ids"].dim() == 1:
                response_output["input_ids"] = response_output["input_ids"].unsqueeze(0)
                response_output["attention_mask"] = response_output["attention_mask"].unsqueeze(0)

            response_mask_output = self.tokenizer.pad(
                {"input_ids": output.response_mask},
                padding="max_length",
                max_length=self.config.actor_rollout_ref.rollout.response_length,
                return_tensors="pt",
                return_attention_mask=False,
            )
            # Handle edge case: tokenizer.pad should return tensor, not list
            if not isinstance(response_mask_output["input_ids"], torch.Tensor):
                raise ValueError(
                    f"tokenizer.pad returned {type(response_mask_output['input_ids'])} instead of torch.Tensor "
                    f"for response_mask (length={len(output.response_mask)}). "
                    f"This likely indicates TreeAgentLoop generated empty response_mask. "
                    f"Check if tree expansion failed or root node was used as fallback."
                )
            if response_mask_output["input_ids"].dim() == 1:
                response_mask_output["input_ids"] = response_mask_output["input_ids"].unsqueeze(0)

            response_logprobs = None
            if output.response_logprobs is not None:
                pad_size = self.config.actor_rollout_ref.rollout.response_length - len(output.response_logprobs)
                response_logprobs = torch.tensor(output.response_logprobs + [0.0] * pad_size).unsqueeze(0)

            response_mask = response_mask_output["input_ids"] * response_output["attention_mask"]
            attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
            input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)

            # Handle multi-modal inputs and position_ids calculation
            multi_modal_inputs = None
            if (
                self.processor is not None
                and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__
            ):
                from verl.models.transformers.qwen2_vl import get_rope_index

                images = output.multi_modal_data.get("image", None)
                current_text = self.tokenizer.decode(input_ids.squeeze(0), skip_special_tokens=True)
                multi_modal_inputs = self.processor(text=[current_text], images=images, return_tensors="pt")
                multi_modal_inputs.pop("input_ids", None)
                multi_modal_inputs.pop("attention_mask", None)
                multi_modal_inputs = dict(multi_modal_inputs)

                image_grid_thw = multi_modal_inputs.get("image_grid_thw")
                video_grid_thw = multi_modal_inputs.get("video_grid_thw")
                second_per_grid_ts = multi_modal_inputs.get("second_per_grid_ts")

                vision_position_ids = get_rope_index(
                    self.processor,
                    input_ids=input_ids.squeeze(0),
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask.squeeze(0),
                ).unsqueeze(0)

                valid_mask = attention_mask[0].bool()
                text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
                text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
                text_position_ids = text_position_ids.unsqueeze(0)
                position_ids = torch.cat((text_position_ids, vision_position_ids), dim=1)
            else:
                position_ids = compute_position_id_with_mask(attention_mask)

            # Handle async reward computation
            enable_async_reward = (
                self.rm_executor is not None and self.config.reward_model.enable_resource_pool
            ) or not self.config.reward_model.enable
            if output.reward_score is None and enable_async_reward:
                batch = TensorDict(
                    {
                        "prompts": prompt_output["input_ids"],
                        "responses": response_output["input_ids"],
                        "attention_mask": attention_mask,
                        "input_ids": input_ids,
                        "position_ids": position_ids,
                    },
                    batch_size=1,
                )
                non_tensor_batch = {
                    **{k: np.array([v]) for k, v in kwargs.items()},
                    "__num_turns__": np.array([output.num_turns]),
                }
                extra_fields = {}
                for key, val in output.extra_fields.items():
                    extra_fields[key] = np.array([val], dtype=object)

                non_tensor_batch.update(extra_fields)
                data = DataProto(
                    batch=batch,
                    non_tensor_batch=non_tensor_batch,
                )
                result = await self.reward_manager_worker.compute_score.remote(data)
                output.reward_score = result["reward_score"]
                output.extra_fields["reward_extra_info"] = result["reward_extra_info"]

            return _InternalAgentLoopOutput(
                prompt_ids=prompt_output["input_ids"],
                response_ids=response_output["input_ids"],
                input_ids=input_ids,
                position_ids=position_ids,
                response_mask=response_mask,
                attention_mask=attention_mask,
                response_logprobs=response_logprobs,
                multi_modal_inputs=multi_modal_inputs,
                multi_modal_data=output.multi_modal_data,
                reward_score=output.reward_score,
                num_turns=output.num_turns,
                metrics=output.metrics,
                extra_fields=output.extra_fields,
            )

    def _postprocess(self, inputs: list[_InternalAgentLoopOutput]) -> DataProto:
        """Process the padded outputs from _run_agent_loop and combine them into a batch."""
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

        # add reward_extra_info to non_tensor_batch
        reward_extra_infos = [input.extra_fields.get("reward_extra_info", {}) for input in inputs]
        reward_extra_keys = list(reward_extra_infos[0].keys())
        for key in reward_extra_keys:
            non_tensor_batch[key] = np.array([info[key] for info in reward_extra_infos])

        # Add multi_modal_inputs to non_tensor_batch if any samples have them
        multi_modal_inputs_list = [input.multi_modal_inputs for input in inputs]
        if any(mmi is not None for mmi in multi_modal_inputs_list):
            non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs_list, dtype=object)

        metrics = [input.metrics.model_dump() for input in inputs]
        # Collect extra fields from all inputs and convert them to np.ndarray
        extra_fields = {}
        all_keys = set(key for input_item in inputs for key in input_item.extra_fields)
        for key in all_keys:
            temp_arr = np.empty(len(inputs), dtype=object)
            temp_arr[:] = [input.extra_fields.get(key) for input in inputs]
            extra_fields[key] = temp_arr

        non_tensor_batch.update(extra_fields)
        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info={"metrics": metrics, "reward_extra_keys": reward_extra_keys},
        )
    
    def _pad_trajectory(self, traj, sample_idx, traj_idx, tree_structure):
        """
        Convert AgentLoopOutput (from TreeAgentLoop) to _InternalAgentLoopOutput with padding.
        
        This mimics the padding logic in parent's _run_agent_loop.
        Follows verl's original design: single sequence format with dim() check.
        """
        # Pad prompt - follow verl's original format
        self.tokenizer.padding_side = "left"
        prompt_output = self.tokenizer.pad(
            {"input_ids": traj.prompt_ids},  # Single sequence, not batch
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.prompt_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        # Handle edge case: tokenizer.pad should return tensor, not list
        if not isinstance(prompt_output["input_ids"], torch.Tensor):
            raise ValueError(
                f"tokenizer.pad returned {type(prompt_output['input_ids'])} instead of torch.Tensor "
                f"for trajectory prompt_ids (length={len(traj.prompt_ids)}). "
                f"This indicates TreeAgentLoop._node_to_output generated invalid output. "
                f"Check tree expansion logic and node-to-output conversion."
            )
        if prompt_output["input_ids"].dim() == 1:
            prompt_output["input_ids"] = prompt_output["input_ids"].unsqueeze(0)
            prompt_output["attention_mask"] = prompt_output["attention_mask"].unsqueeze(0)
        
        # Pad response - follow verl's original format
        self.tokenizer.padding_side = "right"
        response_output = self.tokenizer.pad(
            {"input_ids": traj.response_ids},  # Single sequence, not batch
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        # Handle edge case: tokenizer.pad should return tensor, not list
        if not isinstance(response_output["input_ids"], torch.Tensor):
            raise ValueError(
                f"tokenizer.pad returned {type(response_output['input_ids'])} instead of torch.Tensor "
                f"for trajectory response_ids (length={len(traj.response_ids)}). "
                f"This indicates TreeAgentLoop returned empty response. "
                f"Likely causes: tree expansion failed, or root node used as fallback with empty response_mask."
            )
        if response_output["input_ids"].dim() == 1:
            response_output["input_ids"] = response_output["input_ids"].unsqueeze(0)
            response_output["attention_mask"] = response_output["attention_mask"].unsqueeze(0)
        
        # Pad response_mask - follow verl's original format
        response_mask_output = self.tokenizer.pad(
            {"input_ids": traj.response_mask},  # Single sequence, not batch
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        # Handle edge case: tokenizer.pad should return tensor, not list
        if not isinstance(response_mask_output["input_ids"], torch.Tensor):
            raise ValueError(
                f"tokenizer.pad returned {type(response_mask_output['input_ids'])} instead of torch.Tensor "
                f"for trajectory response_mask (length={len(traj.response_mask)}). "
                f"This indicates TreeAgentLoop returned empty response_mask. "
                f"Check TreeAgentLoop._node_to_output: likely root node with empty response_mask."
            )
        if response_mask_output["input_ids"].dim() == 1:
            response_mask_output["input_ids"] = response_mask_output["input_ids"].unsqueeze(0)
        
        # Build final tensors
        response_mask = response_mask_output["input_ids"] * response_output["attention_mask"]
        attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)
        
        # Position IDs
        position_ids = compute_position_id_with_mask(attention_mask)
        
        return _InternalAgentLoopOutput(
            prompt_ids=prompt_output["input_ids"],
            response_ids=response_output["input_ids"],
            input_ids=input_ids,
            position_ids=position_ids,
            response_mask=response_mask,
            attention_mask=attention_mask,
            response_logprobs=None,  # TODO: handle logprobs if available
            multi_modal_inputs=traj.multi_modal_data,
            reward_score=traj.reward_score,
            num_turns=traj.num_turns,
            metrics=traj.metrics,
            extra_fields={
                "tree_metadata": tree_structure,
                "tree_traj_idx": traj_idx,
                "tree_sample_idx": sample_idx,
            }
        )
