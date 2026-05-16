"""
The three architectural layers of a Worker Robot Agent.

Following the hybrid (layered) architecture in Figure 1 of the design
document, with strict precedence:

    Reactive → Coordination → Deliberative

The Reactive layer can short-circuit the cycle by returning an action
when an imminent collision is detected; otherwise the Coordination
layer processes the inbox and updates the claim state; finally the
Deliberative layer picks/maintains a goal and produces the next move.
"""

from __future__ import annotations

from typing import List, Optional, Set, TYPE_CHECKING

from .knowledge_base import KnowledgeBase
from .messages import (
    ClaimItemMsg,
    DeliveredMsg,
    Message,
    PathIntentMsg,
    ReleaseItemMsg,
)
from .pathfinding import a_star
from .types import CellType, Coord, Direction, MsgType

if TYPE_CHECKING:  # pragma: no cover
    from .environment import Percept
    from .worker_robot import WorkerRobot


# ----------------------------------------------------------------------
# Reactive layer
# ----------------------------------------------------------------------
class ReactiveLayer:
    """Operates on the shortest cycle: collision avoidance only.

    Inspects the most recent PATH_INTENT messages and the proximity
    percept. If the agent's *intended* next cell is also intended by a
    peer with higher priority (lower id), it overrides the planned
    action with a WAIT.
    """

    def __init__(self, agent: "WorkerRobot") -> None:
        self.agent = agent

    def check(
        self,
        intended_cell: Optional[Coord],
        percept: "Percept",
    ) -> Optional[str]:
        """Return 'WAIT' if a collision is imminent, else None."""
        if intended_cell is None:
            return None

        kb = self.agent.kb
        own_id = self.agent.id

        # 1. Another agent is currently in the intended cell (proximity sensor).
        if intended_cell in percept.adjacent_agents:
            return "WAIT"

        # 2. A peer has broadcast an intent for the same cell with higher
        # priority (lower id) → we must yield. This counts as an avoided
        # collision in the metrics.
        contender_id = kb.recent_intents.get(intended_cell)
        if contender_id is not None and contender_id != own_id:
            if contender_id < own_id:
                self.agent.avoided_collisions += 1
                return "WAIT"
            # else: we have priority, peer will yield.

        return None


# ----------------------------------------------------------------------
# Coordination layer
# ----------------------------------------------------------------------
class CoordinationLayer:
    """Handles message I/O and the claim table.

    Reads the inbox, updates the KnowledgeBase, and is responsible for
    broadcasting the agent's own CLAIM_ITEM, RELEASE_ITEM, PATH_INTENT
    and DELIVERED messages. The deterministic tie-breaking rule for
    contested cells is applied here as a fallback (the reactive layer
    also uses it).
    """

    def __init__(self, agent: "WorkerRobot") -> None:
        self.agent = agent

    def handle_messages(self, inbox: List[Message]) -> None:
        kb = self.agent.kb
        own_id = self.agent.id

        # Fresh per-step view of path intents.
        kb.recent_intents = {}

        for msg in inbox:
            t = msg.type()
            if t == MsgType.CLAIM_ITEM:
                assert isinstance(msg, ClaimItemMsg)
                kb.update_claim(msg.target, msg.sender_id)
                # If we were targeting the same item and our id is
                # higher (lower priority), release our goal so the
                # deliberative layer picks an alternative.
                if (
                    kb.goal == msg.target
                    and msg.sender_id != own_id
                    and msg.sender_id < own_id
                    and not kb.carrying
                ):
                    kb.goal = None
            elif t == MsgType.RELEASE_ITEM:
                assert isinstance(msg, ReleaseItemMsg)
                # Only release if it was the same agent that claimed it
                owner = kb.claims.get(msg.target)
                if owner == msg.sender_id:
                    kb.release_claim(msg.target)
            elif t == MsgType.PATH_INTENT:
                assert isinstance(msg, PathIntentMsg)
                # Last-write-wins for a given cell — only one peer can
                # be heading there next step.
                kb.recent_intents[msg.intended_cell] = msg.sender_id
            elif t == MsgType.DELIVERED:
                assert isinstance(msg, DeliveredMsg)
                kb.forget_item(msg.original_position)
                self.agent.delivered_seen.add(msg.original_position)

    def broadcast_claim(self, target: Coord) -> None:
        self.agent.broadcast(
            ClaimItemMsg(
                sender_id=self.agent.id,
                timestamp=self.agent.now(),
                target=target,
            )
        )

    def broadcast_release(self, target: Coord) -> None:
        self.agent.broadcast(
            ReleaseItemMsg(
                sender_id=self.agent.id,
                timestamp=self.agent.now(),
                target=target,
            )
        )

    def broadcast_intent(self, intended: Coord, direction: Direction) -> None:
        self.agent.broadcast(
            PathIntentMsg(
                sender_id=self.agent.id,
                timestamp=self.agent.now(),
                intended_cell=intended,
                direction=direction,
            )
        )

    def broadcast_delivered(self, original: Coord) -> None:
        self.agent.broadcast(
            DeliveredMsg(
                sender_id=self.agent.id,
                timestamp=self.agent.now(),
                original_position=original,
            )
        )


# ----------------------------------------------------------------------
# Deliberative layer
# ----------------------------------------------------------------------
class DeliberativeLayer:
    """Target selection and path planning (A* on the locally-known map).

    Invoked whenever the goal is reached, abandoned, or invalidated by
    a new claim from a peer.
    """

    def __init__(self, agent: "WorkerRobot") -> None:
        self.agent = agent

    def select_target(self) -> Optional[Coord]:
        kb = self.agent.kb
        if kb.carrying:
            return self.agent.shipping_zone
        return kb.pick_target(self.agent.id, self.agent.position)

    def plan_path(
        self,
        goal: Coord,
        blocked: Optional[Set[Coord]] = None,
    ) -> Optional[List[Coord]]:
        kb = self.agent.kb
        return a_star(
            start=self.agent.position,
            goal=goal,
            known_map=kb.known_map,
            width=self.agent.world_width,
            height=self.agent.world_height,
            blocked=blocked,
        )
