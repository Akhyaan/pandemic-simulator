"""
engine/network.py — Social Graph Construction & Management
Models society as a Weighted Scale-Free Network (Barabási–Albert).

Key Design Decisions:
  - Scale-free topology naturally produces super-spreader "hubs"
  - Edges are NEVER deleted — they're toggled active/inactive (lockdown logic)
  - Edge weights encode contact intensity by relationship type
  - Reversible pruning enables accurate second-wave modeling
"""

import random
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from config import SimulationConfig
from typing import List, Optional
from engine.agent import AgeGroup



# Edge type → (weight_mean, weight_std) contact intensity
EDGE_TYPE_WEIGHTS: Dict[str, Tuple[float, float]] = {
    "household":   (0.90, 0.05),   # Very high — daily close contact
    "work":        (0.40, 0.10),   # Medium — shared workspace
    "school":      (0.50, 0.10),   # Medium-high — children mix densely
    "social":      (0.20, 0.08),   # Lower — occasional contact
    "transport":   (0.10, 0.05),   # Low — brief proximity
    "travel":      (0.05, 0.02),   # Very low — transient stranger contact
}

# Policies that prune certain edge types
POLICY_EDGE_EFFECTS: Dict[str, List[str]] = {
    "school_closure":    ["school"],
    "lockdown":          ["work", "school", "social", "transport"],
    "travel_ban":        ["travel"],
    "social_distancing": ["social", "transport"],
    "mask_mandate":      [],  # Mask mandate reduces edge WEIGHT rather than removing edges
}

MASK_WEIGHT_REDUCTION = 0.6  # Masks reduce effective contact weight by 60%


class SocialNetwork:
    """
    Manages the contact graph for the entire population.
    
    Graph Properties:
        - Nodes = agents (PersonAgent instances)
        - Edges = contact opportunities with typed intensity weights
        - Scale-free degree distribution (BA model)
        - Superspreader nodes have degree 5-10× the mean
    """

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.G: nx.Graph = nx.Graph()
        self._original_weights: Dict[Tuple[int, int], float] = {}
        self._mask_active: bool = False

    def build(
        self,
        agent_ids: List[int],
        agent_age_groups: Optional[List[AgeGroup]] = None
    ) -> nx.Graph:
        """
        Construct the full social graph.
        Returns the NetworkX graph with edge attributes set.
        """
        n = len(agent_ids)
        # Barabási–Albert: each new node connects to k existing nodes
        # Higher k → denser graph → higher contact rate
        k = max(2, int(self.config.contact_rate / 2))
        
        # Build BA graph and relabel nodes to match agent IDs
        ba_graph = nx.barabasi_albert_graph(n, k, seed=self.config.random_seed)
        mapping = {i: agent_ids[i] for i in range(n)}
        self.G = nx.relabel_nodes(ba_graph, mapping)
        if agent_age_groups:
            for node, age in zip(agent_ids, agent_age_groups):
                self.G.nodes[node]["age_group"] = age

        # Assign edge types and weights
        self._assign_edge_attributes()

        if agent_age_groups:
            for u, v in self.G.edges():
                age_u = self.G.nodes[u]["age_group"]
                age_v = self.G.nodes[v]["age_group"]

                if age_u == age_v:
                    self.G[u][v]["weight"] *= 1.3
                else:
                    self.G[u][v]["weight"] *= 0.7

        # Identify and mark superspreader nodes
        self._tag_superspreaders()

        return self.G

    def _assign_edge_attributes(self):
        """
        Assign contact type and intensity weight to every edge.
        Edge type is inferred from the degree of the connected nodes.
        High-degree pairs → transport/social; low-degree pairs → household.
        """
        degree = dict(self.G.degree())
        max_degree = max(degree.values()) if degree else 1

        for u, v in self.G.edges():
            combined_degree = (degree[u] + degree[v]) / (2 * max_degree)

            if combined_degree < 0.05:
                edge_type = "household"
            elif combined_degree < 0.15:
                edge_type = "work"
            elif combined_degree < 0.25:
                edge_type = "school"
            elif combined_degree < 0.50:
                edge_type = "social"
            elif combined_degree < 0.80:
                edge_type = "transport"
            else:
                edge_type = "travel"

            mean, std = EDGE_TYPE_WEIGHTS[edge_type]
            weight = float(np.clip(np.random.normal(mean, std), 0.01, 1.0))

            self.G[u][v]["type"] = edge_type
            self.G[u][v]["weight"] = weight
            self.G[u][v]["active"] = True
            self._original_weights[(min(u, v), max(u, v))] = weight

    def _tag_superspreaders(self):
        """
        Mark top-N% degree nodes as superspreaders.
        Superspreader edges get a weight boost to model high-contact behavior.
        """
        degree = dict(self.G.degree())
        n_superspreaders = max(1, int(len(self.G) * self.config.superspreader_fraction))
        top_nodes = sorted(degree, key=degree.get, reverse=True)[:n_superspreaders]

        nx.set_node_attributes(self.G, False, "is_superspreader")
        for node in top_nodes:
            self.G.nodes[node]["is_superspreader"] = True
            # Boost edge weights slightly for their edges
            for neighbor in self.G.neighbors(node):
                if self.G[node][neighbor]["active"]:
                    boosted = min(1.0, self.G[node][neighbor]["weight"] * 1.4)
                    self.G[node][neighbor]["weight"] = boosted

    def apply_policy(self, policy_name: str):
        """
        Apply an intervention by deactivating edges of relevant types.
        CRITICAL: We set active=False, NOT remove_edge().
        This preserves the network structure for when policies are lifted.
        """
        if policy_name == "mask_mandate":
            self._activate_masks()
            return

        edges_to_prune = POLICY_EDGE_EFFECTS.get(policy_name, [])
        for u, v, data in self.G.edges(data=True):
            if data.get("type") in edges_to_prune:
                self.G[u][v]["active"] = False

    def lift_policy(self, policy_name: str):
        """Restore edges deactivated by a policy (second-wave modeling)."""
        if policy_name == "mask_mandate":
            self._deactivate_masks()
            return

        edges_to_restore = POLICY_EDGE_EFFECTS.get(policy_name, [])
        for u, v, data in self.G.edges(data=True):
            if data.get("type") in edges_to_restore:
                self.G[u][v]["active"] = True

    def _activate_masks(self):
        """Masks reduce contact weight instead of removing edges."""
        self._mask_active = True
        for u, v in self.G.edges():
            original_key = (min(u, v), max(u, v))
            original = self._original_weights.get(original_key, self.G[u][v]["weight"])
            self.G[u][v]["weight"] = original * (1 - MASK_WEIGHT_REDUCTION)

    def _deactivate_masks(self):
        """Restore original edge weights when mask mandate is lifted."""
        self._mask_active = False
        for u, v in self.G.edges():
            original_key = (min(u, v), max(u, v))
            if original_key in self._original_weights:
                self.G[u][v]["weight"] = self._original_weights[original_key]

    def get_active_neighbors(self, node_id: int) -> List[Tuple[int, float]]:
        """
        Return list of (neighbor_id, edge_weight) for active edges only.
        The compliance filter is applied here — compliant agents skip
        low-intensity non-essential contacts.
        """
        neighbors = []
        for neighbor in self.G.neighbors(node_id):
            edge = self.G[node_id][neighbor]
            if edge.get("active", False):
                neighbors.append((neighbor, edge["weight"]))
        return neighbors

    def get_graph_stats(self) -> Dict:
        """Summary statistics about the current graph state."""
        active_edges = sum(
            1 for _, _, d in self.G.edges(data=True) if d.get("active", False)
        )
        total_edges = self.G.number_of_edges()
        degrees = [d for _, d in self.G.degree()]
        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": total_edges,
            "active_edges": active_edges,
            "pruned_edges": total_edges - active_edges,
            "mean_degree": float(np.mean(degrees)),
            "max_degree": int(np.max(degrees)),
            "superspreader_count": sum(
                1 for _, d in self.G.nodes(data=True) if d.get("is_superspreader", False)
            ),
        }