"""
Tree-aware LLM server manager with prefix sharing support.

Extends AsyncLLMServerManager to support tree-structured sampling
with intelligent server allocation and cross-request prefix sharing.
"""
import heapq
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import ray
from cachetools import LRUCache
from omegaconf import DictConfig

from verl.experimental.agent_loop.agent_loop import AsyncLLMServerManager
from verl.utils.rollout_trace import rollout_trace_op

from tree_search.config import get_tree_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class TreeNodeMetadata:
    """Metadata for a tree node in the server manager."""
    
    request_id: str
    parent_id: Optional[str] = None
    depth: int = 0
    branch_idx: int = 0
    server: Optional[ray.actor.ActorHandle] = None
    allocated_at: float = 0.0


class TreeAwareLLMServerManager(AsyncLLMServerManager):
    """
    Tree-aware LLM server manager with intelligent scheduling.
    
    Key features:
    - Inherits parent's server for prefix cache reuse
    - Load balancing when parent server is overloaded
    - Sibling distribution across servers
    """
    
    def __init__(
        self, 
        config: DictConfig, 
        server_handles: list[ray.actor.ActorHandle],
        max_cache_size: int = 10000,
    ):
        """
        Initialize tree-aware server manager.
        
        Args:
            config: Configuration
            server_handles: List of LLM server handles
            max_cache_size: Max LRU cache size
        """
        super().__init__(config, server_handles, max_cache_size)
        
        # Tree-specific tracking
        self.tree_metadata = {}  # request_id -> TreeNodeMetadata
        self.parent_to_children = defaultdict(list)  # parent_id -> [child_ids]
        
        # Scheduling parameters from TreeConfigManager
        tree_config = get_tree_config()
        self.max_load_threshold = tree_config.max_load_threshold
        self.sibling_threshold = tree_config.sibling_threshold
        
        logger.info(
            f"TreeAwareLLMServerManager initialized with {len(server_handles)} servers, "
            f"load_threshold={self.max_load_threshold}, sibling_threshold={self.sibling_threshold}"
        )
    
    def register_tree_node(
        self,
        request_id: str,
        parent_id: Optional[str] = None,
        depth: int = 0,
        branch_idx: int = 0,
    ):
        """Register a tree node before generation."""
        self.tree_metadata[request_id] = TreeNodeMetadata(
            request_id=request_id,
            parent_id=parent_id,
            depth=depth,
            branch_idx=branch_idx,
        )
        
        if parent_id:
            self.parent_to_children[parent_id].append(request_id)
    
    def _choose_server_for_tree(self, request_id: str) -> ray.actor.ActorHandle:
        """
        Choose server for tree node with intelligent strategy.
        
        Strategy:
        1. If has parent and parent's server load is acceptable, inherit it
        2. If siblings exist and threshold exceeded, distribute across servers
        3. Otherwise use standard least-request load balancing
        """
        metadata = self.tree_metadata.get(request_id)
        
        if metadata is None:
            # Not a tree node, use default strategy
            return self._choose_server(request_id)
        
        # Strategy 1: Try to inherit parent's server
        if metadata.parent_id:
            parent_metadata = self.tree_metadata.get(metadata.parent_id)
            if parent_metadata and parent_metadata.server:
                parent_server = parent_metadata.server
                server_load = self._get_server_load(parent_server)
                
                # Check if parent server is not overloaded
                if server_load < self.max_load_threshold:
                    metadata.server = parent_server
                    self.request_id_to_server[request_id] = parent_server
                    logger.debug(
                        f"Node {request_id} inherits parent's server "
                        f"(load={server_load}/{self.max_load_threshold})"
                    )
                    return parent_server
        
        # Strategy 2: Distribute siblings if threshold exceeded
        siblings = self.parent_to_children.get(metadata.parent_id, [])
        if len(siblings) >= self.sibling_threshold:
            server = self._round_robin_sibling_allocation(siblings, metadata.branch_idx)
            metadata.server = server
            self.request_id_to_server[request_id] = server
            logger.debug(
                f"Node {request_id} uses round-robin allocation "
                f"(sibling {metadata.branch_idx}/{len(siblings)})"
            )
            return server
        
        # Strategy 3: Standard least-request load balancing
        server = self.weighted_serveres[0][1][1]
        self.weighted_serveres[0][0] += 1
        heapq.heapreplace(self.weighted_serveres, self.weighted_serveres[0])
        
        metadata.server = server
        self.request_id_to_server[request_id] = server
        logger.debug(f"Node {request_id} uses standard load balancing")
        return server
    
    def _get_server_load(self, server: ray.actor.ActorHandle) -> int:
        """Get current load for a specific server."""
        for weight, (_, s) in self.weighted_serveres:
            if s == server:
                return weight
        return 0
    
    def _round_robin_sibling_allocation(
        self, 
        siblings: list[str],
        branch_idx: int
    ) -> ray.actor.ActorHandle:
        """Round-robin allocation for siblings."""
        server_idx = branch_idx % len(self.server_handles)
        return self.server_handles[server_idx]
    
    @rollout_trace_op
    async def generate_with_parent(
        self,
        request_id: str,
        parent_request_id: Optional[str],
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
    ) -> list[int]:
        """
        Generate with explicit parent for prefix sharing.
        
        This method should be called by tree agent loop to enable
        cross-request prefix sharing. Falls back gracefully if backend
        doesn't support it.
        
        Args:
            request_id: Current request ID
            parent_request_id: Parent request ID for prefix sharing
            prompt_ids: Input token IDs
            sampling_params: Sampling parameters
            image_data: Optional image data for multi-modal models
            
        Returns:
            Generated token IDs
        """
        # Register this node before generation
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
        server = self._choose_server_for_tree(request_id)
        
        # Try to use parent-aware generation if supported (SGLang with prefix caching)
        try:
            # SGLang supports parent_request_id for prefix sharing
            # Reference: https://github.com/sgl-project/sglang
            output = await server.generate.remote(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                # SGLang-specific parameters for prefix sharing
                # Note: These may not be supported by all backends
                parent_request_id=parent_request_id,
            )
            logger.debug(f"Generated with parent prefix sharing: {request_id} -> {parent_request_id}")
            return output.token_ids  # Return token IDs, not TokenOutput object
        except (TypeError, AttributeError) as e:
            # Fallback: server doesn't support parent_request_id
            # This is expected for non-SGLang backends
            logger.debug(f"Parent prefix sharing not supported, using standard generation: {e}")
            output = await server.generate.remote(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
            )
            return output.token_ids  # Return token IDs, not TokenOutput object
    
    def get_tree_statistics(self) -> dict:
        """Get statistics about tree structure and server allocation."""
        depth_distribution = defaultdict(int)
        server_distribution = defaultdict(int)
        
        for metadata in self.tree_metadata.values():
            depth_distribution[metadata.depth] += 1
            if metadata.server:
                server_idx = self.server_handles.index(metadata.server)
                server_distribution[server_idx] += 1
        
        return {
            "total_nodes": len(self.tree_metadata),
            "depth_distribution": dict(depth_distribution),
            "server_distribution": dict(server_distribution),
            "max_depth": max(depth_distribution.keys()) if depth_distribution else 0,
        }
    
    def clear_tree_metadata(self):
        """Clear tree metadata after tree search completes."""
        self.tree_metadata.clear()
        self.parent_to_children.clear()

