"""
KnowledgeBase — the agent's mutable belief store.

Holds:
  - knownMap: discovered map cells (Coord -> CellType)
  - knownItems: set of coordinates where items are known to exist
  - claims: Coord -> sender_id (who has claimed which item)
  - goal: current target coordinate (item position or shipping zone)
  - carrying: whether the agent is carrying an item

All three architectural layers (Reactive, Coordination, Deliberative)
read from and write to this object.
"""

from __future__ import annotations

from typing import Dict, Optional, Set

from .types import CellType, Coord


class KnowledgeBase:
    """Per-agent mutable belief store. See class diagram in the design doc."""

    def __init__(self) -> None:
        self.known_map: Dict[Coord, CellType] = {}
        self.known_items: Set[Coord] = set()
        # Map of itemCoord -> agentId that claimed it
        self.claims: Dict[Coord, int] = {}
        self.goal: Optional[Coord] = None
        self.carrying: bool = False
        # Most recent path intents received from peers, keyed by their cell.
        # Cleared each step by the agent before processing the new inbox.
        self.recent_intents: Dict[Coord, int] = {}

    # ------------------------------------------------------------------
    # Map updates
    # ------------------------------------------------------------------
    def update_cell(self, coord: Coord, cell_type: CellType) -> None:
        self.known_map[coord] = cell_type
        if cell_type == CellType.ITEM:
            self.known_items.add(coord)
        else:
            # If a cell we thought had an item no longer has one,
            # forget it.
            self.known_items.discard(coord)

    def cell(self, coord: Coord, default: CellType = CellType.UNKNOWN) -> CellType:
        return self.known_map.get(coord, default)

    # ------------------------------------------------------------------
    # Claim management
    # ------------------------------------------------------------------
    def update_claim(self, target: Coord, agent_id: int) -> None:
        self.claims[target] = agent_id

    def release_claim(self, target: Coord) -> None:
        self.claims.pop(target, None)

    def is_claimed_by_other(self, target: Coord, own_id: int) -> bool:
        owner = self.claims.get(target)
        return owner is not None and owner != own_id

    def my_claim(self, own_id: int) -> Optional[Coord]:
        for coord, owner in self.claims.items():
            if owner == own_id:
                return coord
        return None

    # ------------------------------------------------------------------
    # Target selection helper
    # ------------------------------------------------------------------
    def pick_target(self, own_id: int, position: Coord) -> Optional[Coord]:
        """Return the closest known item that is not claimed by another agent.

        Selection rule (Section 2.1 of the design doc):
        'select a target item to transport based on proximity and on the
         current set of claims it has received from peers.'
        """
        candidates = [
            c for c in self.known_items
            if not self.is_claimed_by_other(c, own_id)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda c: position.manhattan(c))

    # ------------------------------------------------------------------
    # Item-known bookkeeping
    # ------------------------------------------------------------------
    def forget_item(self, coord: Coord) -> None:
        self.known_items.discard(coord)
        if self.known_map.get(coord) == CellType.ITEM:
            self.known_map[coord] = CellType.FREE
        self.release_claim(coord)
