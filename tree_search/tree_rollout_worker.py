"""
Tree Agent Loop Worker - Extends verl's AgentLoopWorker with tree-specific features.
"""
import asyncio
from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker, _InternalAgentLoopOutput


class TreeAgentLoopWorker(AgentLoopWorker):
    """Agent Loop Worker with TreeAgentLoop and TreeAwareLLMServerManager support.
    
    Key features:
    - Registers TreeAgentLoop via import
    - Uses TreeAwareLLMServerManager for intelligent server scheduling
    - Supports prefix sharing and load balancing for tree structures
    - Flattens tree rollout (N trajectories) into batch format for verl
    """
    
    def __init__(self, config, server_handles, rm_executor=None):
        # Import TreeAgentLoop to trigger @register("tree_agent") decorator
        from tree_search.tree_agent_loop import TreeAgentLoop
        _ = TreeAgentLoop
        
        # Initialize parent class but we'll override server_manager
        super().__init__(config, server_handles, rm_executor)
        
        # Replace standard AsyncLLMServerManager with TreeAwareLLMServerManager
        from tree_search.tree_server_manager import TreeAwareLLMServerManager
        self.server_manager = TreeAwareLLMServerManager(config, server_handles)
    
    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """
        Override to handle tree rollout expansion.
        
        When tree_agent returns multiple trajectories, we expand them into separate
        samples before postprocessing.
        """
        # Call parent's logic to get agent loop outputs
        sampling_params = self._get_sampling_params(batch)
        
        # Check if this batch contains tree_agent samples
        agent_names = batch.non_tensor_batch.get("agent_name", [])
        has_tree_agent = any(name == "tree_agent" for name in agent_names)
        
        if not has_tree_agent:
            # No tree agent, use standard flow
            return await super().generate_sequences(batch)
        
        # Run agent loops
        config = self.config.actor_rollout_ref.rollout
        if batch.meta_info.get("validate", False):
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["temperature"] = config.val_kwargs.temperature
        
        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(batch))
        
        from verl.utils.rollout_trace import get_trajectory_info
        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1), index.tolist(), batch.meta_info.get("validate", False)
        )
        
        # Run each agent loop
        tasks = []
        for i in range(len(batch)):
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            tasks.append(asyncio.create_task(self._run_agent_loop(sampling_params, trajectory_info[i], **kwargs)))
        outputs = await asyncio.gather(*tasks)
        
        # Expand tree outputs
        expanded_outputs = []
        for sample_idx, output in enumerate(outputs):
            is_tree_output = output.extra_fields.get("is_tree_output", False)
            
            if is_tree_output:
                # Get all trajectories from tree structure
                trajectories = output.extra_fields.get("trajectories", [])
                tree_structure = output.extra_fields.get("tree_structure", {})
                
                # Note: trajectories are AgentLoopOutput, need to convert to _InternalAgentLoopOutput
                # But they've already been through padding in _run_agent_loop
                # Actually, the output itself IS already _InternalAgentLoopOutput (first trajectory)
                # We need to re-call _run_agent_loop for each trajectory? No, that doesn't make sense.
                
                # The issue: TreeAgentLoop.run() returns AgentLoopOutput with extra_fields containing
                # more AgentLoopOutputs. But _run_agent_loop converts AgentLoopOutput to 
                # _InternalAgentLoopOutput with padding.
                
                # Solution: We need to manually pad each trajectory
                for traj_idx, traj in enumerate(trajectories):
                    # Each traj is an AgentLoopOutput with list[int]
                    # We need to convert it to _InternalAgentLoopOutput with padding
                    padded_traj = self._pad_trajectory(traj, sample_idx, traj_idx, tree_structure)
                    expanded_outputs.append(padded_traj)
            else:
                # Standard output, add as-is
                expanded_outputs.append(output)
        
        # Now call parent's _postprocess with expanded outputs
        data = self._postprocess(expanded_outputs)
        
        # Add tree metadata to non_tensor_batch
        tree_metadata_list = []
        is_tree_search_flags = []
        sample_to_tree_map = []
        
        for output in expanded_outputs:
            tree_metadata = output.extra_fields.get("tree_metadata")
            if tree_metadata:
                tree_metadata_list.append(tree_metadata)
                is_tree_search_flags.append(True)
                sample_to_tree_map.append(output.extra_fields.get("tree_sample_idx", -1))
            else:
                tree_metadata_list.append({})
                is_tree_search_flags.append(False)
                sample_to_tree_map.append(-1)
        
        if any(is_tree_search_flags):
            data.non_tensor_batch["__tree_metadata__"] = np.array(tree_metadata_list, dtype=object)
            data.non_tensor_batch["__is_tree_search__"] = np.array(is_tree_search_flags, dtype=bool)
            data.non_tensor_batch["__sample_to_tree_map__"] = np.array(sample_to_tree_map, dtype=np.int32)
        
        return data
    
    def _get_sampling_params(self, batch: DataProto) -> dict[str, Any]:
        """Extract sampling parameters from config"""
        config = self.config.actor_rollout_ref.rollout
        return {
            "n": config.n,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_new_tokens": config.response_length,
        }
    
    def _pad_trajectory(self, traj, sample_idx, traj_idx, tree_structure):
        """
        Convert AgentLoopOutput (from TreeAgentLoop) to _InternalAgentLoopOutput with padding.
        
        This mimics the padding logic in parent's _run_agent_loop.
        """
        # Simplified padding - use tokenizer to pad
        prompt_output = self.tokenizer.pad(
            {"input_ids": [traj.prompt_ids]},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.prompt_length,
            return_tensors="pt",
        )
        
        response_output = self.tokenizer.pad(
            {"input_ids": [traj.response_ids]},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
        )
        
        # Pad response_mask
        response_mask = traj.response_mask + [0] * (
            self.config.actor_rollout_ref.rollout.response_length - len(traj.response_mask)
        )
        response_mask = torch.tensor([response_mask], dtype=torch.long)
        
        # Concatenate prompt and response
        input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)
        attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        
        # Position IDs
        position_ids = torch.arange(input_ids.size(1)).unsqueeze(0)
        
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
