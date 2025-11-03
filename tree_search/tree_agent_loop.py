"""
Tree-structured agent loop with prefix sharing support.

This module implements tree search sampling for multi-turn conversations,
where each LLM generation creates multiple branches, forming a tree structure.
Designed to work with SGLang's cross-request prefix sharing for efficiency.
"""
import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import ToolResponse
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

from tree_search.config import get_tree_config

import traceback

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class TreeNode:
    """Tree node for tree search sampling."""
    
    node_id: str
    """Unique identifier for this node."""
    
    prompt_ids: list[int]
    """Full prompt token ids up to this node."""
    
    response_mask: list[int]
    """Response mask: 1 for LLM tokens, 0 for tool/observation tokens."""
    
    depth: int
    """Depth in the tree (0 for root)."""
    
    parent_id: Optional[str] = None
    """Parent node ID for prefix sharing."""
    
    branch_idx: int = 0
    """Branch index among siblings."""
    
    messages: list[dict] = field(default_factory=list)
    """Chat messages up to this node."""
    
    is_terminal: bool = False
    """Whether this node is a leaf (no more tool calls)."""
    
    metrics: dict = field(default_factory=dict)
    """Performance metrics for this branch."""
    
    user_turns: int = 0
    """Number of user turns."""
    
    assistant_turns: int = 0
    """Number of assistant turns."""
    
    tool_rewards: list[float] = field(default_factory=list)
    """Tool rewards collected during this branch."""
    
    image_data: Optional[Any] = None
    """Multi-modal image data (if any tools return images)."""


@register("tree_agent")
class TreeAgentLoop(AgentLoopBase):
    """
    Tree-structured agent loop with prefix sharing support.
    
    Each LLM generation creates n_branches, forming a tree structure.
    All leaf trajectories are returned for downstream RL training.
    """
    
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        logger.info("Performing class-level TreeAgentLoop initialization")
        
        # Initialize tools
        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.max_user_turns = config.actor_rollout_ref.rollout.multi_turn.max_user_turns
        cls.max_assistant_turns = config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns
        cls.max_parallel_calls = config.actor_rollout_ref.rollout.multi_turn.max_parallel_calls
        cls.max_tool_response_length = config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length
        cls.tool_response_truncate_side = config.actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side
        
        tool_config_path = config.actor_rollout_ref.rollout.multi_turn.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        cls.tools = {tool.name: tool for tool in tool_list}
        cls.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
        cls.tool_parser = ToolParser.get_tool_parser(config.actor_rollout_ref.rollout.multi_turn.format, cls.tokenizer)
        
        # Tree-specific parameters - directly from config (no global singleton needed)
        # config.tree_search is automatically serialized and passed to worker processes by Ray
        from tree_search.config import TreeConfigManager
        from omegaconf import OmegaConf
        
        if hasattr(config, 'tree_search') and config.tree_search:
            # Initialize TreeConfigManager from config (works in both main and worker processes)
            tree_config_dict = OmegaConf.to_container(config.tree_search, resolve=True)
            TreeConfigManager.initialize(tree_config_dict)
            
            cls.n_branches = config.tree_search.get('n_branches', 1)
            cls.max_tree_depth = config.tree_search.get('max_tree_depth', 1)
            cls.tree_mode = config.tree_search.get('tree_mode', 'full')
            logger.info(f"[TreeAgentLoop.init_class] Initialized tree config from config.tree_search: "
                       f"n_branches={cls.n_branches}, max_tree_depth={cls.max_tree_depth}, tree_mode={cls.tree_mode}")
        else:
            # Fallback: use default values
            TreeConfigManager.initialize()
            cls.n_branches = 1
            cls.max_tree_depth = 1
            cls.tree_mode = 'full'
            logger.warning("[TreeAgentLoop.init_class] No config.tree_search found, using defaults: n_branches=1")
        
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.system_prompt = tokenizer.apply_chat_template([{}], add_generation_prompt=False, tokenize=True)
        
        logger.info(f"TreeAgentLoop initialized: n_branches={cls.n_branches}, max_depth={cls.max_tree_depth}, mode={cls.tree_mode}")
    
    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        """
        Run tree search sampling.
        
        Args:
            sampling_params: Sampling parameters for generation
            **kwargs: Additional arguments including:
                - raw_prompt: list of chat messages
                - tools_kwargs: tool-specific kwargs (optional)
                - multi_modal_data: multi-modal data (optional)
        
        Returns:
            AgentLoopOutput with tree structure in extra_fields
        """
        # Extract messages from kwargs (following standard agent loop pattern)
        messages = list(kwargs["raw_prompt"])
        self.tools_kwargs = kwargs.get("tools_kwargs", {})
        
        metrics = {"total": {}}
        base_request_id = uuid4().hex
        
        # Initialize root node
        root_prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages, tools=self.tool_schemas, add_generation_prompt=True, tokenize=True
            ),
        )
        
        root = TreeNode(
            node_id=f"{base_request_id}_root",
            prompt_ids=root_prompt_ids,
            response_mask=[],
            depth=0,
            messages=messages.copy(),
        )
        
        # BFS traversal - 保存所有节点以支持多层级信用分配
        current_layer = [root]
        all_leaves = []
        all_nodes = [root]  # 保存所有节点（包括中间节点）
        layer_idx = 0
        
        while current_layer and layer_idx < self.max_tree_depth:
            with simple_timer(f"layer_{layer_idx}", metrics["total"]):
                next_layer, new_leaves = await self._expand_layer(current_layer, sampling_params, metrics)
            
            all_leaves.extend(new_leaves)
            all_nodes.extend(next_layer)  # 保存这一层的非终止节点
            all_nodes.extend(new_leaves)  # 保存这一层的终止节点（叶子）
            current_layer = [node for node in next_layer if not node.is_terminal]
            layer_idx += 1
        
        # All remaining nodes are leaves
        all_leaves.extend(current_layer)
        
        if not all_leaves:
            # Fallback: root is the only trajectory
            # CRITICAL: root has no response yet, we must generate one to satisfy AgentLoop contract
            logger.error(f"[TreeAgentLoop] ===============================================")
            logger.error(f"[TreeAgentLoop] CRITICAL: No leaves generated in tree expansion!")
            logger.error(f"[TreeAgentLoop] ===============================================")
            logger.error(f"[TreeAgentLoop] Root node has {len(root.response_mask)} response tokens (expected: at least 1)")
            logger.error(f"[TreeAgentLoop] This means ALL expansion attempts failed in layer 0")
            logger.error(f"[TreeAgentLoop] Tree config - enabled: {get_tree_config().enabled}, n_branches: {get_tree_config().n_branches if get_tree_config().enabled else self.n_branches}")
            logger.error(f"[TreeAgentLoop] Sampling params: {sampling_params}")
            logger.error(f"[TreeAgentLoop] Root prompt length: {len(root.prompt_ids)} tokens")
            logger.error(f"[TreeAgentLoop] Total layers attempted: {layer_idx}")
            logger.error(f"[TreeAgentLoop] Server manager: {type(self.server_manager).__name__}")
            logger.error(f"[TreeAgentLoop] ")
            logger.error(f"[TreeAgentLoop] Attempting EMERGENCY generation from root...")
            logger.error(f"[TreeAgentLoop] ===============================================")
            
            # Generate at least one response from root to avoid empty response_ids
            try:
                logger.info(f"[TreeAgentLoop] Calling _expand_branch for emergency generation...")
                child = await self._expand_branch(root, 0, sampling_params, {"parent_node": root, "branch_idx": 0})
                all_leaves = [child]
                all_nodes.append(child)  # CRITICAL: Add child to all_nodes to maintain invariant (all_leaves ⊆ all_nodes)
                logger.info(f"[TreeAgentLoop] ✓ Emergency generation SUCCESSFUL!")
                logger.info(f"[TreeAgentLoop]   Response tokens: {len(child.response_mask)}")
                logger.info(f"[TreeAgentLoop]   Total tokens: {len(child.prompt_ids)}")
            except Exception as e:
                logger.error(f"[TreeAgentLoop] ===============================================")
                logger.error(f"[TreeAgentLoop] ✗ Emergency generation FAILED!")
                logger.error(f"[TreeAgentLoop] ===============================================")
                logger.error(f"[TreeAgentLoop] This is a CRITICAL failure - LLM generation is completely broken")
                logger.error(f"[TreeAgentLoop] Exception type: {type(e).__name__}")
                logger.error(f"[TreeAgentLoop] Exception message: {e}")
                logger.error(f"[TreeAgentLoop] Full traceback:")
                logger.error(''.join(traceback.format_exception(type(e), e, e.__traceback__)))
                logger.error(f"[TreeAgentLoop] ")
                logger.error(f"[TreeAgentLoop] Returning root with EMPTY response - will cause downstream failure")
                logger.error(f"[TreeAgentLoop] ===============================================")
                # Last resort: return root anyway and let it fail with clear error
                all_leaves = [root]
        
        logger.info(f"[TreeAgentLoop] Tree search completed: {len(all_leaves)} leaf trajectories from {layer_idx} layers")
        
        # Convert leaves to AgentLoopOutput format
        trajectories = [self._node_to_output(leaf) for leaf in all_leaves]
        
        # Build tree structure for multi-level credit assignment
        tree_structure = self._build_tree_structure(all_leaves, all_nodes, root.node_id)
        
        # DEBUG: Log tree_structure generation
        logger.info(f"[TreeAgentLoop.run] Generated tree_structure with keys: {list(tree_structure.keys())}")
        logger.info(f"[TreeAgentLoop.run]   n_leaves: {tree_structure.get('n_leaves', 'MISSING')}")
        logger.info(f"[TreeAgentLoop.run]   hierarchical_sibling_groups: {list(tree_structure.get('hierarchical_sibling_groups', {}).keys())}")
        logger.info(f"[TreeAgentLoop.run]   leaf_paths length: {len(tree_structure.get('leaf_paths', []))}")
        
        # Return the first trajectory as the main output, but include all trajectories
        # and tree structure in extra_fields for tree-aware processing
        main_output = trajectories[0]
        main_output.extra_fields = {
            "trajectories": trajectories,
            "tree_structure": tree_structure,
            "tree_metrics": metrics,
            "is_tree_output": True,
            "num_leaves": len(all_leaves),
        }
        
        return main_output
    
    async def _expand_layer(
        self, 
        nodes: list[TreeNode], 
        sampling_params: dict,
        metrics: dict
    ) -> tuple[list[TreeNode], list[TreeNode]]:
        """
        Expand one layer of the tree.
        
        Returns:
            (next_layer, new_leaves): Next layer nodes and newly found terminal nodes
        """
        all_tasks = []
        
        # Get current n_branches from tree config (supports dynamic updates)
        # This allows validation to use n_branches=1 without creating a separate manager
        current_tree_config = get_tree_config()
        n_branches = current_tree_config.n_branches if current_tree_config.enabled else self.n_branches
        
        logger.debug(f"[TreeAgentLoop._expand_layer] Expanding {len(nodes)} nodes with n_branches={n_branches}")
        
        # Create expansion tasks for all nodes and their branches
        terminated_nodes = 0
        for node in nodes:
            # Check termination conditions at node level
            if self._should_terminate_node(node):
                node.is_terminal = True
                terminated_nodes += 1
                logger.info(f"[TreeAgentLoop._expand_layer] Node {node.node_id} terminated: "
                           f"response_mask={len(node.response_mask)}/{self.response_length}, "
                           f"assistant_turns={node.assistant_turns}/{self.max_assistant_turns}, "
                           f"user_turns={node.user_turns}/{self.max_user_turns}")
                continue
            
            # Create n_branches for this node
            for branch_idx in range(n_branches):
                task_info = {
                    'parent_node': node,
                    'branch_idx': branch_idx,
                }
                task = self._expand_branch(node, branch_idx, sampling_params, task_info)
                all_tasks.append(task)
        
        logger.info(f"[TreeAgentLoop._expand_layer] Created {len(all_tasks)} expansion tasks ({terminated_nodes} nodes terminated)")
        
        if len(all_tasks) == 0:
            logger.warning(f"[TreeAgentLoop._expand_layer] No tasks created - all nodes terminated or no nodes to expand")
            return [], []
        
        # Execute all branches concurrently
        logger.debug(f"[TreeAgentLoop._expand_layer] Starting concurrent execution of {len(all_tasks)} tasks...")
        with simple_timer("concurrent_expansion", metrics["total"]):
            results = await asyncio.gather(*all_tasks, return_exceptions=True)
        logger.debug(f"[TreeAgentLoop._expand_layer] Concurrent execution completed in {metrics['total'].get('concurrent_expansion', 0):.2f}s")
        
        # Process results
        next_layer = []
        new_leaves = []
        failed_expansions = 0
        exception_types = {}
        
        for idx, result in enumerate(results):
            if isinstance(result, Exception):
                failed_expansions += 1
                exc_type = type(result).__name__
                exception_types[exc_type] = exception_types.get(exc_type, 0) + 1
                
                # Log full traceback for debugging
                logger.error(f"[TreeAgentLoop._expand_layer] -------- Branch {idx} FAILED --------")
                logger.error(f"[TreeAgentLoop._expand_layer] Exception type: {exc_type}")
                logger.error(f"[TreeAgentLoop._expand_layer] Exception message: {result}")
                logger.error(f"[TreeAgentLoop._expand_layer] Full traceback:")
                logger.error(''.join(traceback.format_exception(type(result), result, result.__traceback__)))
                logger.error(f"[TreeAgentLoop._expand_layer] ------------------------------------")
                continue
            
            child_node = result
            if child_node.is_terminal:
                new_leaves.append(child_node)
            else:
                next_layer.append(child_node)
        
        logger.info(f"[TreeAgentLoop._expand_layer] Expansion results:")
        logger.info(f"[TreeAgentLoop._expand_layer]   ✓ Next layer nodes: {len(next_layer)}")
        logger.info(f"[TreeAgentLoop._expand_layer]   ✓ Terminal (leaves): {len(new_leaves)}")
        logger.info(f"[TreeAgentLoop._expand_layer]   ✗ Failed: {failed_expansions}")
        if exception_types:
            logger.info(f"[TreeAgentLoop._expand_layer]   Exception breakdown: {exception_types}")
        
        # Critical warning if all expansions failed
        if failed_expansions > 0 and len(next_layer) == 0 and len(new_leaves) == 0:
            logger.error(f"[TreeAgentLoop._expand_layer] CRITICAL: ALL {len(all_tasks)} expansion tasks FAILED!")
            logger.error(f"[TreeAgentLoop._expand_layer] This will result in empty leaves and downstream failures")
        
        return next_layer, new_leaves
    
    async def _expand_branch(
        self,
        parent_node: TreeNode,
        branch_idx: int,
        sampling_params: dict,
        task_info: dict
    ) -> TreeNode:
        """Expand a single branch from parent node."""
        
        branch_request_id = f"{parent_node.node_id}_b{branch_idx}"
        metrics = {}
        
        # Log detailed context before generation
        logger.info(f"[TreeAgentLoop._expand_branch] Starting expansion for {branch_request_id}")
        logger.info(f"[TreeAgentLoop._expand_branch]   Parent: {parent_node.node_id}, depth={parent_node.depth}")
        logger.info(f"[TreeAgentLoop._expand_branch]   Prompt length: {len(parent_node.prompt_ids)} tokens")
        logger.info(f"[TreeAgentLoop._expand_branch]   Response mask length: {len(parent_node.response_mask)} tokens")
        logger.info(f"[TreeAgentLoop._expand_branch]   Sampling params: {sampling_params}")
        
        try:
            # LLM generation with parent prefix sharing
            logger.debug(f"[TreeAgentLoop._expand_branch] {branch_request_id} calling _generate_with_prefix...")
            with simple_timer("generate", metrics):
                response_ids = await self._generate_with_prefix(
                    request_id=branch_request_id,
                    parent_request_id=parent_node.node_id,
                    prompt_ids=parent_node.prompt_ids,
                    sampling_params=sampling_params
                )
            
            logger.info(f"[TreeAgentLoop._expand_branch] {branch_request_id} generated {len(response_ids)} tokens (time: {metrics.get('generate', 0):.2f}s)")
            
            # Check if generation produced empty result
            if len(response_ids) == 0:
                logger.error(f"[TreeAgentLoop._expand_branch] ERROR: {branch_request_id} generated EMPTY response_ids!")
                logger.error(f"[TreeAgentLoop._expand_branch]   This is the root cause of downstream tokenizer.pad failure")
                logger.error(f"[TreeAgentLoop._expand_branch]   Prompt length: {len(parent_node.prompt_ids)}")
                logger.error(f"[TreeAgentLoop._expand_branch]   Sampling params: {sampling_params}")
                logger.error(f"[TreeAgentLoop._expand_branch]   Server manager type: {type(self.server_manager).__name__}")
                raise ValueError(f"LLM generation returned empty response_ids for {branch_request_id}")
            
            # Update prompt and mask
            new_prompt_ids = parent_node.prompt_ids + response_ids
            new_response_mask = parent_node.response_mask + [1] * len(response_ids)
            
            # Parse tool calls
            with simple_timer("parse_tools", metrics):
                _, tool_calls = await self.tool_parser.extract_tool_calls(response_ids)
            
            logger.debug(f"[TreeAgentLoop._expand_branch] {branch_request_id} found {len(tool_calls)} tool calls")
            
            # Execute tools if any (following ToolAgentLoop pattern)
            tool_response_ids = []
            child_tool_rewards = list(parent_node.tool_rewards)  # Inherit parent's rewards
            child_image_data = parent_node.image_data
            new_images_this_turn = []
            
            if tool_calls:
                with simple_timer("execute_tools", metrics):
                    responses = await self._execute_tools_parallel(tool_calls)
                    
                    # Process tool responses (following ToolAgentLoop pattern)
                    tool_responses_list = []
                    for tool_response, tool_reward, tool_metrics in responses:
                        tool_responses_list.append(tool_response)
                        
                        # Collect tool rewards
                        if tool_reward is not None:
                            child_tool_rewards.append(tool_reward)
                        
                        # Handle image data (following ToolAgentLoop pattern)
                        if tool_response.image:
                            if child_image_data is None:
                                child_image_data = []
                            elif not isinstance(child_image_data, list):
                                child_image_data = [child_image_data]
                            
                            # Add new image data
                            if isinstance(tool_response.image, list):
                                for img in tool_response.image:
                                    if img is not None:
                                        child_image_data.append(img)
                                        new_images_this_turn.append(img)
                            else:
                                if tool_response.image is not None:
                                    child_image_data.append(tool_response.image)
                                    new_images_this_turn.append(tool_response.image)
                        
                        # Handle video data
                        if tool_response.video:
                            logger.warning("Tool returned video data, but TreeAgentLoop doesn't fully support video yet")
                    
                    # Tokenize tool responses
                    tool_response_ids = await self._tokenize_tool_responses(
                        tool_responses_list, 
                        image_data=new_images_this_turn if new_images_this_turn else None
                    )
                    new_prompt_ids += tool_response_ids
                    new_response_mask += [0] * len(tool_response_ids)
            
            # Create child node
            child_node = TreeNode(
                node_id=branch_request_id,
                prompt_ids=new_prompt_ids,
                response_mask=new_response_mask,
                depth=parent_node.depth + 1,
                parent_id=parent_node.node_id,
                branch_idx=branch_idx,
                messages=[],  # Can be reconstructed if needed
                is_terminal=len(tool_calls) == 0 or len(new_response_mask) >= self.response_length,
                metrics=metrics,
                user_turns=parent_node.user_turns + (1 if tool_calls else 0),
                assistant_turns=parent_node.assistant_turns + 1,
                tool_rewards=child_tool_rewards,
                image_data=child_image_data,
            )
            
            logger.debug(f"[TreeAgentLoop._expand_branch] {branch_request_id} expansion complete: "
                        f"is_terminal={child_node.is_terminal}, response_mask_len={len(child_node.response_mask)}")
            
            return child_node
            
        except Exception as e:
            logger.error(f"[TreeAgentLoop._expand_branch] ======== EXPANSION FAILED ========")
            logger.error(f"[TreeAgentLoop._expand_branch] Branch ID: {branch_request_id}")
            logger.error(f"[TreeAgentLoop._expand_branch] Parent: {parent_node.node_id}, depth={parent_node.depth}")
            logger.error(f"[TreeAgentLoop._expand_branch] Prompt length: {len(parent_node.prompt_ids)} tokens")
            logger.error(f"[TreeAgentLoop._expand_branch] Response mask length: {len(parent_node.response_mask)} tokens")
            logger.error(f"[TreeAgentLoop._expand_branch] Sampling params: {sampling_params}")
            logger.error(f"[TreeAgentLoop._expand_branch] Exception type: {type(e).__name__}")
            logger.error(f"[TreeAgentLoop._expand_branch] Exception message: {e}")
            logger.error(f"[TreeAgentLoop._expand_branch] Full traceback:")
            logger.error(''.join(traceback.format_exception(type(e), e, e.__traceback__)))
            logger.error(f"[TreeAgentLoop._expand_branch] ===================================")
            raise  # Re-raise to be caught by asyncio.gather
    
    async def _generate_with_prefix(
        self,
        request_id: str,
        parent_request_id: str,
        prompt_ids: list[int],
        sampling_params: dict
    ) -> list[int]:
        """
        Generate with parent prefix sharing.
        
        Note: This assumes server_manager has been extended to support parent_request_id.
        For now, falls back to standard generate if not available.
        """
        logger.debug(f"[TreeAgentLoop._generate_with_prefix] Calling LLM generation for {request_id}")
        logger.debug(f"[TreeAgentLoop._generate_with_prefix]   Parent request: {parent_request_id}")
        logger.debug(f"[TreeAgentLoop._generate_with_prefix]   Prompt tokens: {len(prompt_ids)}")
        logger.debug(f"[TreeAgentLoop._generate_with_prefix]   Params: temperature={sampling_params.get('temperature')}, top_p={sampling_params.get('top_p')}")
        
        try:
            # Check if server_manager supports prefix sharing
            if hasattr(self.server_manager, 'generate_with_parent'):
                logger.debug(f"[TreeAgentLoop._generate_with_prefix] Using generate_with_parent (prefix sharing enabled)")
                response_ids = await self.server_manager.generate_with_parent(
                    request_id=request_id,
                    parent_request_id=parent_request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                )
            else:
                logger.debug(f"[TreeAgentLoop._generate_with_prefix] Using standard generate (no prefix sharing)")
                response_ids = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                )
            
            logger.debug(f"[TreeAgentLoop._generate_with_prefix] Generated {len(response_ids)} tokens for {request_id}")
            return response_ids
            
        except Exception as e:
            logger.error(f"[TreeAgentLoop._generate_with_prefix] LLM generation FAILED for {request_id}")
            logger.error(f"[TreeAgentLoop._generate_with_prefix]   Error type: {type(e).__name__}")
            logger.error(f"[TreeAgentLoop._generate_with_prefix]   Error message: {e}")
            logger.error(f"[TreeAgentLoop._generate_with_prefix]   Prompt length: {len(prompt_ids)}")
            logger.error(f"[TreeAgentLoop._generate_with_prefix]   Sampling params: {sampling_params}")
            logger.error(f"[TreeAgentLoop._generate_with_prefix] Traceback:")
            logger.error(''.join(traceback.format_exception(type(e), e, e.__traceback__)))
            raise
    
    async def _execute_tools_parallel(self, tool_calls: list) -> list[tuple[ToolResponse, float, dict]]:
        """Execute multiple tools in parallel.
        
        Returns:
            List of (ToolResponse, tool_reward, tool_metrics) tuples
        """
        tasks = [self._call_tool(tc) for tc in tool_calls[:self.max_parallel_calls]]
        return await asyncio.gather(*tasks)
    
    async def _call_tool(self, tool_call) -> tuple[ToolResponse, float, dict]:
        """Execute a single tool call.
        
        Returns:
            (ToolResponse, tool_reward, tool_metrics): Aligned with ToolAgentLoop
        """
        tool, instance_id = None, None
        try:
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = self.tools[tool_name]
            
            # Get tool-specific kwargs (following ToolAgentLoop pattern)
            tool_specific_kwargs = self.tools_kwargs.get(tool_name, {})
            instance_id, _ = await tool.create(create_kwargs=tool_specific_kwargs.get("create_kwargs", {}))
            tool_execution_response, tool_reward, tool_metrics = await tool.execute(instance_id, tool_args)
        except Exception as e:
            logger.warning(f"Error when executing tool: {e}")
            # Return error as ToolResponse (following ToolAgentLoop pattern)
            return (
                ToolResponse(
                    text=f"Error when executing tool: {e}",
                ),
                0.0,
                {},
            )
        finally:
            if tool and instance_id:
                await tool.release(instance_id)
        
        # Extract and truncate text from ToolResponse (following ToolAgentLoop pattern)
        tool_response_text = tool_execution_response.text
        if tool_response_text and len(tool_response_text) > self.max_tool_response_length:
            if self.tool_response_truncate_side == "left":
                tool_response_text = tool_response_text[:self.max_tool_response_length] + "...(truncated)"
            elif self.tool_response_truncate_side == "right":
                tool_response_text = "(truncated)..." + tool_response_text[-self.max_tool_response_length:]
            else:
                length = self.max_tool_response_length // 2
                tool_response_text = tool_response_text[:length] + "...(truncated)..." + tool_response_text[-length:]
        
        # Create ToolResponse with truncated text (following ToolAgentLoop pattern)
        tool_response_kwargs = {"text": tool_response_text}
        
        # Add multimedia data if present (following ToolAgentLoop pattern)
        for attr_name in ["image", "video"]:
            if hasattr(tool_execution_response, attr_name):
                attr_value = getattr(tool_execution_response, attr_name)
                if attr_value is not None:
                    tool_response_kwargs[attr_name] = attr_value
        
        return ToolResponse(**tool_response_kwargs), tool_reward, tool_metrics
    
    async def _tokenize_tool_responses(self, tool_responses: list[ToolResponse], image_data: Optional[Any] = None) -> list[int]:
        """Tokenize tool responses.
        
        Args:
            tool_responses: List of ToolResponse objects
            image_data: Optional image data for multimodal processing
            
        Returns:
            Token IDs for the tool responses
        """
        # Convert ToolResponse objects to message format
        add_messages = []
        for tool_response in tool_responses:
            if tool_response.image or tool_response.video:
                # Multi-modal content with structured format
                if not getattr(self.processor, "image_processor", None):
                    logger.warning(
                        "Tool returned multimedia data, but processor doesn't support it. "
                        "Falling back to text-only content."
                    )
                    # Fallback to text-only
                    message = {"role": "tool", "content": tool_response.text or ""}
                else:
                    content = []
                    if tool_response.image:
                        content.append({"type": "image"})
                    if tool_response.video:
                        content.append({"type": "video"})
                    if tool_response.text:
                        content.append({"type": "text", "text": tool_response.text})
                    message = {"role": "tool", "content": content}
            else:
                # Text-only content
                message = {"role": "tool", "content": tool_response.text or ""}
            
            add_messages.append(message)
        
        # Tokenize using processor or tokenizer
        if self.processor is not None and image_data is not None:
            tool_response_ids = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    add_messages, add_generation_prompt=True, tokenize=True
                ),
            )
        else:
            tool_response_ids = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.apply_chat_template(
                    add_messages, add_generation_prompt=True, tokenize=True
                ),
            )
        
        # Remove system prompt
        return tool_response_ids[len(self.system_prompt):]
    
    def _should_terminate_node(self, node: TreeNode) -> bool:
        """Check if node should terminate (not expand further)."""
        if len(node.response_mask) >= self.response_length:
            return True
        if self.max_assistant_turns and node.assistant_turns >= self.max_assistant_turns:
            return True
        if self.max_user_turns and node.user_turns >= self.max_user_turns:
            return True
        return False
    
    def _node_to_output(self, node: TreeNode) -> AgentLoopOutput:
        """Convert tree node to AgentLoopOutput format."""
        # Split into prompt and response
        # Assume first len(root_prompt) tokens are prompt, rest are response
        # For simplicity, we use a heuristic: find where response_mask starts
        if node.response_mask:
            # The response starts where we have mask
            total_len = len(node.prompt_ids)
            response_len = len(node.response_mask)
            prompt_len = total_len - response_len
            
            prompt_ids = node.prompt_ids[:prompt_len]
            response_ids = node.prompt_ids[prompt_len:]
        else:
            # No response - this violates AgentLoop contract and will cause errors downstream
            logger.error(f"[TreeAgentLoop] ERROR: Node {node.node_id} has empty response_mask!")
            logger.error(f"[TreeAgentLoop]   - depth={node.depth}, is_terminal={node.is_terminal}")
            logger.error(f"[TreeAgentLoop]   - prompt_ids length={len(node.prompt_ids)}")
            logger.error(f"[TreeAgentLoop]   - This indicates tree expansion completely failed")
            logger.error(f"[TreeAgentLoop]   - Check _expand_branch for exceptions or termination issues")
            prompt_ids = node.prompt_ids
            response_ids = []
            node.response_mask = []
        
        # Pass metrics as dict (Pydantic will auto-convert to AgentLoopMetrics)
        # This is consistent with SingleTurnAgentLoop and ToolAgentLoop
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[:self.response_length],
            response_mask=node.response_mask[:self.response_length],
            num_turns=node.user_turns + node.assistant_turns + 1,
            metrics=node.metrics,
        )
    
    def _build_leaf_path_info(self, leaf: TreeNode, all_nodes_dict: dict[str, TreeNode]) -> list[dict]:
        """
        Build path information for a leaf trajectory.
        
        Returns list of node info along the path from root to leaf,
        including token boundaries for each node's contribution.
        
        Returns:
            List[dict]: [{node_id, depth, token_start, token_end, parent_id}, ...]
        """
        path_info = []
        current_node = leaf
        
        # Build path from leaf to root (will reverse later)
        while current_node:
            node_info = {
                "node_id": current_node.node_id,
                "depth": current_node.depth,
                "parent_id": current_node.parent_id,
            }
            path_info.append(node_info)
            
            # Move to parent
            if current_node.parent_id and current_node.parent_id in all_nodes_dict:
                current_node = all_nodes_dict[current_node.parent_id]
            else:
                break
        
        # Reverse to get root → leaf order
        path_info.reverse()
        
        # Compute token boundaries
        # Each node's tokens = tokens added from parent to this node
        for i, node_info in enumerate(path_info):
            if i == 0:
                # Root node: all initial prompt tokens
                node_info["token_start"] = 0
                node_info["token_end"] = len(all_nodes_dict[node_info["node_id"]].prompt_ids)
            else:
                # Non-root: tokens from parent's end to this node's end
                parent_info = path_info[i-1]
                current = all_nodes_dict[node_info["node_id"]]
                node_info["token_start"] = parent_info["token_end"]
                node_info["token_end"] = len(current.prompt_ids)
        
        return path_info
    
    def _build_tree_structure(self, leaves: list[TreeNode], all_nodes: list[TreeNode], root_id: str) -> dict:
        """
        Build complete tree structure metadata for multi-level credit assignment.
        
        Args:
            leaves: Leaf nodes (trajectories)
            all_nodes: All nodes in the tree (including intermediate nodes)
            root_id: Root node ID
            
        Returns:
            Dict with complete tree topology for multi-level advantage computation
        """
        # 1. Build complete node map and dict for path reconstruction
        node_map = {}
        node_id_to_idx = {}  # node_id -> index in all_nodes
        all_nodes_dict = {node.node_id: node for node in all_nodes}  # For path reconstruction
        
        for idx, node in enumerate(all_nodes):
            node_id_to_idx[node.node_id] = idx
            node_map[node.node_id] = {
                "id": node.node_id,
                "parent_id": node.parent_id,
                "children": [],
                "depth": node.depth,
                "branch_idx": node.branch_idx,
                "is_leaf": node.is_terminal or node in leaves,
                "is_root": node.node_id == root_id,
            }
        
        # 2. Build parent-child relationships
        parent_to_children = {}
        for node in all_nodes:
            if node.parent_id:
                if node.parent_id not in parent_to_children:
                    parent_to_children[node.parent_id] = []
                parent_to_children[node.parent_id].append(node.node_id)
                # Update children in node_map
                if node.parent_id in node_map:
                    node_map[node.parent_id]["children"].append(node.node_id)
        
        # 3. Build leaf-to-node mapping (which leaf indices correspond to which node)
        leaf_id_to_idx = {leaf.node_id: idx for idx, leaf in enumerate(leaves)}
        node_to_leaves = {}  # node_id -> list of leaf indices descended from this node
        
        def collect_descendant_leaves(node_id: str) -> list[int]:
            """Recursively collect all leaf indices descended from node_id"""
            if node_id in leaf_id_to_idx:
                # This is a leaf
                return [leaf_id_to_idx[node_id]]
            
            # Collect from all children
            leaf_indices = []
            for child_id in parent_to_children.get(node_id, []):
                leaf_indices.extend(collect_descendant_leaves(child_id))
            return leaf_indices
        
        for node_id in node_map.keys():
            node_to_leaves[node_id] = collect_descendant_leaves(node_id)
        
        # 4. Compute multi-level sibling groups (for each depth level)
        hierarchical_sibling_groups = self._compute_hierarchical_sibling_groups(
            all_nodes, leaves, node_to_leaves, parent_to_children
        )
        
        # DEBUG: Log hierarchical_sibling_groups generation
        logger.info(f"[_build_tree_structure] hierarchical_sibling_groups: {hierarchical_sibling_groups}")
        logger.info(f"[_build_tree_structure]   all_nodes count: {len(all_nodes)}, leaves count: {len(leaves)}")
        logger.info(f"[_build_tree_structure]   parent_to_children: {parent_to_children}")
        
        # 5. Build path information for each leaf (for turn-level advantage assignment)
        leaf_paths = []
        for leaf in leaves:
            path_info = self._build_leaf_path_info(leaf, all_nodes_dict)
            
            # Store complete metadata for accurate token mapping and truncation detection
            leaf_path_entry = {
                "path": path_info,  # Token boundaries for each node in the path
                "prompt_len": len(leaf.prompt_ids) - len(leaf.response_mask),  # Initial prompt length
                "original_response_len": len(leaf.response_mask),  # Response length before truncation
                "original_total_len": len(leaf.prompt_ids),  # Total length before truncation
            }
            leaf_paths.append(leaf_path_entry)
            
            # DEBUG: Log first leaf path info
            if len(leaf_paths) == 1:
                logger.info(f"[_build_tree_structure] First leaf path: prompt_len={leaf_path_entry['prompt_len']}, "
                           f"original_response_len={leaf_path_entry['original_response_len']}, path_nodes={len(path_info)}")
        
        # 6. Get actual n_branches used
        current_tree_config = get_tree_config()
        actual_n_branches = current_tree_config.n_branches if current_tree_config.enabled else self.n_branches
        
        tree_metadata = {
            # Basic info
            "n_leaves": len(leaves),
            "n_branches": actual_n_branches,
            "max_depth": max(node.depth for node in all_nodes) if all_nodes else 0,
            
            # Node information
            "leaf_ids": [leaf.node_id for leaf in leaves],
            "node_map": node_map,
            "parent_to_children": parent_to_children,
            "node_to_leaves": node_to_leaves,
            
            # Multi-level sibling groups for advantage computation
            "hierarchical_sibling_groups": hierarchical_sibling_groups,
            
            # Turn-level path information for each leaf
            "leaf_paths": leaf_paths,  # List[List[{node_id, depth, token_start, token_end}]]
            
            # Backward compatibility: leaf-level sibling groups
            "sibling_groups": hierarchical_sibling_groups.get(max(node.depth for node in leaves) if leaves else 0, []),
        }
        
        return tree_metadata
    
    def _compute_hierarchical_sibling_groups(
        self, 
        all_nodes: list[TreeNode], 
        leaves: list[TreeNode],
        node_to_leaves: dict[str, list[int]],
        parent_to_children: dict[str, list[str]]
    ) -> dict[int, list[list[int]]]:
        """
        Compute multi-level sibling groups for hierarchical credit assignment.
        
        For each depth level, group nodes by their parent and map to leaf indices.
        This enables computing relative advantages at every decision point in the tree.
        
        Args:
            all_nodes: All nodes in tree
            leaves: Leaf nodes
            node_to_leaves: Mapping from node_id to descendant leaf indices
            parent_to_children: Mapping from parent_id to child node_ids
            
        Returns:
            Dict[depth -> List[List[leaf_idx]]]
            For each depth, a list of sibling groups (each group is list of leaf indices)
        """
        from collections import defaultdict
        
        # Group nodes by depth and parent
        depth_parent_to_nodes = defaultdict(lambda: defaultdict(list))
        
        for node in all_nodes:
            if node.parent_id:  # Skip root
                depth_parent_to_nodes[node.depth][node.parent_id].append(node.node_id)
        
        # Convert to leaf-index-based sibling groups
        hierarchical_groups = {}
        
        for depth, parent_groups in depth_parent_to_nodes.items():
            groups_at_depth = []
            
            for parent_id, sibling_node_ids in parent_groups.items():
                # Collect all leaf indices descended from these siblings
                sibling_leaf_groups = []
                
                for sibling_id in sibling_node_ids:
                    descendant_leaves = node_to_leaves.get(sibling_id, [])
                    if descendant_leaves:
                        sibling_leaf_groups.append(descendant_leaves)
                
                # Add this sibling group if it has multiple branches
                if len(sibling_leaf_groups) > 1:
                    groups_at_depth.append(sibling_leaf_groups)
            
            if groups_at_depth:
                hierarchical_groups[depth] = groups_at_depth
        
        return hierarchical_groups
    
    def _compute_sibling_groups(self, leaves: list[TreeNode]) -> list[list[int]]:
        """
        Group leaf indices by their parent (siblings).
        
        Returns: List of sibling groups, where each group is a list of leaf indices.
        This enables computing relative advantages among sibling trajectories.
        """
        from collections import defaultdict
        parent_to_leaves = defaultdict(list)
        
        for idx, leaf in enumerate(leaves):
            parent_id = leaf.parent_id if leaf.parent_id else "root"
            parent_to_leaves[parent_id].append(idx)
        
        return list(parent_to_leaves.values())

