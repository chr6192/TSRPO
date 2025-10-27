"""
Tree Agent Loop Manager - Uses TreeAgentLoopWorker instead of standard AgentLoopWorker.
"""
import ray
from verl.experimental.agent_loop.agent_loop import AgentLoopManager

from tree_search.tree_rollout_worker import TreeAgentLoopWorker


class TreeAgentLoopManager(AgentLoopManager):
    """Agent Loop Manager that uses TreeAgentLoopWorker for tree search support."""
    
    def _init_agent_loop_workers(self):
        """Override to use TreeAgentLoopWorker instead of AgentLoopWorker."""
        self.agent_loop_workers = []
        num_workers = self.config.actor_rollout_ref.rollout.agent.num_workers

        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        for i in range(num_workers):
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                TreeAgentLoopWorker.options(
                    name=f"tree_agent_loop_worker_{i}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(self.config, self.server_handles, self.rm_executor)
            )

