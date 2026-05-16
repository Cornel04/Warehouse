"""
Simulation — the application entry point.

Creates the Environment and the N WorkerRobot agents, runs the
synchronous step loop, dispatches asynchronous broadcast messages
between agents, and collects the four performance indicators required
by the PEAS performance measure (Table 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .environment import Environment
from .messages import Message
from .types import Coord
from .worker_robot import WorkerRobot


@dataclass
class Metrics:
    """The four performance indicators of Table 2 in the design doc."""
    steps: int = 0
    messages: int = 0
    avoided_collisions: int = 0
    delivered_ratio: float = 0.0
    delivered: int = 0
    total_items: int = 0

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "messages": self.messages,
            "avoided_collisions": self.avoided_collisions,
            "delivered": self.delivered,
            "total_items": self.total_items,
            "delivered_ratio": self.delivered_ratio,
        }

    def pretty(self) -> str:
        return (
            f"steps={self.steps}  "
            f"messages={self.messages}  "
            f"avoided_collisions={self.avoided_collisions}  "
            f"delivered={self.delivered}/{self.total_items} "
            f"({self.delivered_ratio:.1%})"
        )


@dataclass
class TraceEntry:
    step: int
    agent_id: int
    position_before: Coord
    action: str
    position_after: Coord
    result: str = ""


class Simulation:
    """Drives the simulation of an MAS warehouse."""

    def __init__(
        self,
        environment: Environment,
        agent_positions: List[Coord],
        max_steps: int = 500,
        seed: Optional[int] = None,
        on_trace: Optional[Callable[[TraceEntry], None]] = None,
    ) -> None:
        self.env = environment
        self.step_counter: int = 0
        self.max_steps = max_steps
        self.trace: List[TraceEntry] = []
        self._on_trace = on_trace

        # Total messages exchanged across the system
        self.total_messages: int = 0

        # Build agents
        self.agents: List[WorkerRobot] = []
        for idx, pos in enumerate(agent_positions):
            agent = WorkerRobot(
                agent_id=idx,
                position=pos,
                environment=self.env,
                broadcast_fn=self._broadcast,
                clock_fn=lambda: self.step_counter,
            )
            self.env.register_agent(idx, pos)
            self.agents.append(agent)

    # ------------------------------------------------------------------
    # Broadcast dispatcher (called by an agent)
    # ------------------------------------------------------------------
    def _broadcast(self, message: Message) -> None:
        self.total_messages += 1
        for agent in self.agents:
            if agent.id == message.sender_id:
                continue
            agent.receive(message)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self, verbose: bool = False) -> Metrics:
        """Run until the warehouse is cleared or max_steps is reached."""
        while not self.env.is_cleared() and self.step_counter < self.max_steps:
            self.step_counter += 1
            for agent in self.agents:
                position_before = agent.position
                action = agent.step()
                entry = TraceEntry(
                    step=self.step_counter,
                    agent_id=agent.id,
                    position_before=position_before,
                    action=action,
                    position_after=agent.position,
                )
                self.trace.append(entry)
                if self._on_trace is not None:
                    self._on_trace(entry)
            if verbose:
                print(f"--- step {self.step_counter} ---")
                print(self.env.render(self.agents))

        return self.collect_metrics()

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def collect_metrics(self) -> Metrics:
        avoided = sum(a.avoided_collisions for a in self.agents)
        total = self.env.total_items
        delivered = self.env.delivered_count
        ratio = (delivered / total) if total > 0 else 1.0
        return Metrics(
            steps=self.step_counter,
            messages=self.total_messages,
            avoided_collisions=avoided,
            delivered=delivered,
            total_items=total,
            delivered_ratio=ratio,
        )
