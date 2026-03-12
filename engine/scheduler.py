"""
engine/scheduler.py — Lightweight Agent Scheduler (Mesa replacement)
A minimal, dependency-free scheduler that replicates Mesa's RandomActivation.
Agents are stepped in random order each tick to avoid positional bias.
"""

import random
from typing import List, Any


class RandomActivation:
    """
    Activates all agents once per step, in a random order.
    Mirrors Mesa's RandomActivation exactly so the model logic is unchanged.
    """

    def __init__(self):
        self._agents: dict = {}
        self.time: int = 0

    def add(self, agent: Any):
        self._agents[agent.unique_id] = agent

    def remove(self, agent: Any):
        self._agents.pop(agent.unique_id, None)

    def step(self):
        """Advance all agents by one step in random order."""
        agent_ids = list(self._agents.keys())
        random.shuffle(agent_ids)
        for uid in agent_ids:
            if uid in self._agents:  # Agent may have been removed during step
                self._agents[uid].step()
        self.time += 1

    @property
    def agents(self) -> List[Any]:
        return list(self._agents.values())

    def __len__(self):
        return len(self._agents)
