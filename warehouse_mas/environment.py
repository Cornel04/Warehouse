"""
Environment — the non-agent simulation world.

Holds the grid state, the items, the shipping zone, and is the only
object that mutates the *physical* state of the world. Provides
`perceive` for each agent (returning a local Percept) and `apply` to
execute an agent's action with proper collision semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, TYPE_CHECKING

from .types import CellType, Coord, Direction

if TYPE_CHECKING:  # pragma: no cover
    from .worker_robot import WorkerRobot


# ----------------------------------------------------------------------
# Item
# ----------------------------------------------------------------------
@dataclass
class Item:
    position: Coord
    claimed_by: Optional[int] = None
    delivered: bool = False
    original_position: Coord = field(init=False)

    def __post_init__(self) -> None:
        self.original_position = self.position


# ----------------------------------------------------------------------
# Percept — what an agent receives from the environment each step
# ----------------------------------------------------------------------
@dataclass
class Percept:
    position: Coord
    carrying: bool
    # Coord -> CellType for the four adjacent cells (and the agent's own cell)
    adjacent_cells: Dict[Coord, CellType]
    # Coordinates of adjacent cells currently occupied by other agents
    adjacent_agents: Set[Coord]
    # Coordinates of adjacent cells that contain items
    adjacent_items: Set[Coord]
    # Whether the agent stands on the shipping zone
    on_shipping: bool


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------
class Environment:
    """A finite discrete 2D grid with obstacles, items, and a shipping zone."""

    def __init__(
        self,
        width: int,
        height: int,
        obstacles: Optional[List[Coord]] = None,
        item_positions: Optional[List[Coord]] = None,
        shipping_zone: Optional[Coord] = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Grid dimensions must be positive.")
        self.width = width
        self.height = height
        self.obstacles: Set[Coord] = set(obstacles or [])
        self.shipping_zone: Coord = (
            shipping_zone if shipping_zone is not None else Coord(width - 1, height - 1)
        )
        if self.shipping_zone in self.obstacles:
            raise ValueError("Shipping zone cannot be an obstacle.")
        # Items, keyed by their *current* position (an item only ever sits
        # on its original cell — once picked up it is carried by an agent).
        self.items: Dict[Coord, Item] = {}
        for p in item_positions or []:
            if p in self.obstacles:
                raise ValueError(f"Item placed on an obstacle at {p}.")
            if p == self.shipping_zone:
                raise ValueError(f"Item placed on the shipping zone at {p}.")
            self.items[p] = Item(position=p)

        self.delivered_count: int = 0
        self.total_items: int = len(self.items)
        # Tracking agent positions for collision semantics
        self._agent_positions: Dict[int, Coord] = {}

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def register_agent(self, agent_id: int, position: Coord) -> None:
        if not self.in_bounds(position):
            raise ValueError(f"Agent {agent_id} placed out of bounds at {position}.")
        if position in self.obstacles:
            raise ValueError(f"Agent {agent_id} placed on an obstacle at {position}.")
        if position in self._agent_positions.values():
            raise ValueError(f"Two agents placed on the same cell {position}.")
        self._agent_positions[agent_id] = position

    def in_bounds(self, coord: Coord) -> bool:
        return 0 <= coord.x < self.width and 0 <= coord.y < self.height

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
    def cell_type(self, coord: Coord) -> CellType:
        if not self.in_bounds(coord):
            return CellType.OBSTACLE
        if coord in self.obstacles:
            return CellType.OBSTACLE
        if coord == self.shipping_zone:
            return CellType.SHIPPING
        if coord in self.items and not self.items[coord].delivered:
            return CellType.ITEM
        return CellType.FREE

    def perceive(self, agent: "WorkerRobot") -> Percept:
        pos = agent.position
        agent_cells = {p for aid, p in self._agent_positions.items() if aid != agent.id}

        adjacent_cells: Dict[Coord, CellType] = {pos: self.cell_type(pos)}
        adjacent_agents: Set[Coord] = set()
        adjacent_items: Set[Coord] = set()

        for d in Direction.all():
            n = pos + d.delta
            ct = self.cell_type(n)
            adjacent_cells[n] = ct
            if n in agent_cells:
                adjacent_agents.add(n)
            if ct == CellType.ITEM:
                adjacent_items.add(n)

        return Percept(
            position=pos,
            carrying=agent.carrying is not None,
            adjacent_cells=adjacent_cells,
            adjacent_agents=adjacent_agents,
            adjacent_items=adjacent_items,
            on_shipping=(pos == self.shipping_zone),
        )

    # ------------------------------------------------------------------
    # Action application
    # ------------------------------------------------------------------
    def apply(self, agent: "WorkerRobot", action: str) -> str:
        """Execute the given action on behalf of the agent.

        Returns a short result code, used both for the trace and for
        the agent's internal bookkeeping. Possible results:
            'MOVED', 'BLOCKED', 'PICKED_UP', 'DROPPED', 'WAIT',
            'INVALID'.
        """
        if action == "WAIT":
            return "WAIT"

        if action == "PICK_UP":
            return self._do_pickup(agent)

        if action == "DROP":
            return self._do_drop(agent)

        if action in {"MOVE_NORTH", "MOVE_SOUTH", "MOVE_EAST", "MOVE_WEST"}:
            direction = {
                "MOVE_NORTH": Direction.NORTH,
                "MOVE_SOUTH": Direction.SOUTH,
                "MOVE_EAST": Direction.EAST,
                "MOVE_WEST": Direction.WEST,
            }[action]
            return self._do_move(agent, direction)

        return "INVALID"

    def _do_move(self, agent: "WorkerRobot", direction: Direction) -> str:
        target = agent.position + direction.delta
        if not self.in_bounds(target) or target in self.obstacles:
            return "BLOCKED"
        # Another agent occupies the cell — physical collision avoided.
        if target in self._agent_positions.values():
            return "BLOCKED"
        # An item sits there: an agent that is *not* carrying may step
        # onto an item (to then pick it up next step); but a carrying
        # agent may not (cannot stack items).
        if target in self.items and not self.items[target].delivered:
            if agent.carrying is not None:
                return "BLOCKED"
        # Perform the move
        self._agent_positions[agent.id] = target
        agent.position = target
        return "MOVED"

    def _do_pickup(self, agent: "WorkerRobot") -> str:
        if agent.carrying is not None:
            return "INVALID"
        item = self.items.get(agent.position)
        if item is None or item.delivered:
            return "INVALID"
        agent.carrying = item
        # Mark the cell as no longer holding an item — remove from items map.
        # We keep the Item object on the agent.
        del self.items[agent.position]
        return "PICKED_UP"

    def _do_drop(self, agent: "WorkerRobot") -> str:
        if agent.carrying is None:
            return "INVALID"
        if agent.position != self.shipping_zone:
            return "INVALID"
        agent.carrying.delivered = True
        agent.carrying.position = self.shipping_zone
        agent.carrying = None
        self.delivered_count += 1
        return "DROPPED"

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------
    def is_cleared(self) -> bool:
        """True when every spawned item has been delivered."""
        return self.delivered_count >= self.total_items

    # ------------------------------------------------------------------
    # Diagnostics / rendering helpers
    # ------------------------------------------------------------------
    def render(self, agents: List["WorkerRobot"]) -> str:
        """Return a simple ASCII representation of the grid."""
        agent_at = {a.position: a for a in agents}
        rows: List[str] = []
        for y in range(self.height):
            row_chars: List[str] = []
            for x in range(self.width):
                c = Coord(x, y)
                if c in agent_at:
                    a = agent_at[c]
                    row_chars.append(
                        f"\033[1m{a.id % 10}\033[0m" if a.carrying else str(a.id % 10)
                    )
                elif c in self.obstacles:
                    row_chars.append("#")
                elif c == self.shipping_zone:
                    row_chars.append("S")
                elif c in self.items and not self.items[c].delivered:
                    row_chars.append("*")
                else:
                    row_chars.append(".")
            rows.append(" ".join(row_chars))
        return "\n".join(rows)
