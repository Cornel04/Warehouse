"""
WorkerRobot — the homogeneous Worker Robot Agent.

Owns a KnowledgeBase, a Reactive layer, a Coordination layer, and a
Deliberative layer. On every simulation tick the agent:

    1. Perceives its local environment (provided by Environment).
    2. Updates its knowledge base with the new percept.
    3. Coordination layer processes the inbox of asynchronous messages.
    4. Deliberative layer (re-)selects a target and plans a path.
    5. Reactive layer can override the planned move with a WAIT to
       avoid collisions.
    6. The chosen action is sent back to the Environment, plus possibly
       a broadcast of CLAIM_ITEM / PATH_INTENT / RELEASE_ITEM / DELIVERED.

Every Worker Robot is functionally equivalent — no managerial role.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Set, TYPE_CHECKING

from .knowledge_base import KnowledgeBase
from .layers import CoordinationLayer, DeliberativeLayer, ReactiveLayer
from .messages import Message
from .types import CellType, Coord, Direction

if TYPE_CHECKING:  # pragma: no cover
    from .environment import Environment, Item, Percept


# Map from a Direction to the corresponding action name string used by
# the Environment.
_DIR_TO_ACTION = {
    Direction.NORTH: "MOVE_NORTH",
    Direction.SOUTH: "MOVE_SOUTH",
    Direction.EAST: "MOVE_EAST",
    Direction.WEST: "MOVE_WEST",
}


class WorkerRobot:
    """A single Worker Robot Agent."""

    def __init__(
        self,
        agent_id: int,
        position: Coord,
        environment: "Environment",
        broadcast_fn: Callable[[Message], None],
        clock_fn: Callable[[], int],
    ) -> None:
        self.id = agent_id
        self.position = position
        self.environment = environment
        self.world_width = environment.width
        self.world_height = environment.height
        self.shipping_zone = environment.shipping_zone

        self.kb = KnowledgeBase()
        # Seed the knowledge base with the shipping-zone position (it is
        # public knowledge per the problem statement).
        self.kb.update_cell(self.shipping_zone, CellType.SHIPPING)

        self.reactive = ReactiveLayer(self)
        self.coord = CoordinationLayer(self)
        self.delib = DeliberativeLayer(self)

        # Carrying state holds the Item object (not just a flag) for clarity
        self.carrying: Optional["Item"] = None

        # Inbox: messages collected during this step, drained at the
        # start of the next step.
        self.inbox: List[Message] = []

        # Metrics local to this agent
        self.avoided_collisions: int = 0
        self.messages_sent: int = 0

        # Bookkeeping
        self._broadcast_fn = broadcast_fn
        self._clock_fn = clock_fn
        self.delivered_seen: Set[Coord] = set()

        # The current cached A* path (list of upcoming coordinates).
        self._planned_path: List[Coord] = []

        # Cells the agent has stood on at least once — used to drive
        # exploration toward unseen frontiers.
        self._visited: Set[Coord] = {position}
        # Current exploration target (a frontier cell), if any.
        self._explore_target: Optional[Coord] = None
        # Consecutive WAITs caused by a peer blocking the path.
        self._stuck_count: int = 0

    # ------------------------------------------------------------------
    # Public messaging API
    # ------------------------------------------------------------------
    def now(self) -> int:
        return self._clock_fn()

    def receive(self, message: Message) -> None:
        self.inbox.append(message)

    def broadcast(self, message: Message) -> None:
        self.messages_sent += 1
        self._broadcast_fn(message)

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------
    def step(self) -> str:
        """Compute and execute the next action. Returns the action name."""
        # 1) Perceive
        percept = self.environment.perceive(self)
        self._integrate_percept(percept)
        # Keep KB carrying flag in sync (carrying is the truth)
        self.kb.carrying = self.carrying is not None

        # 2) Drain inbox into the Coordination layer
        inbox_snapshot = self.inbox
        self.inbox = []
        self.coord.handle_messages(inbox_snapshot)

        # 3) Decide the next high-level action
        action, intended_cell, direction = self._decide(percept)

        # 4) Reactive override: avoid collisions before executing a move
        if intended_cell is not None:
            override = self.reactive.check(intended_cell, percept)
            if override == "WAIT":
                self._stuck_count += 1
                # If stuck repeatedly, try a sidestep into any free cell
                # to break the symmetry / yield more decisively.
                if self._stuck_count >= 2:
                    sidestep = self._find_sidestep(percept)
                    if sidestep is not None:
                        side_dir, side_cell = sidestep
                        action = _DIR_TO_ACTION[side_dir]
                        intended_cell = side_cell
                        direction = side_dir
                        # Sidestep invalidates our planned path
                        self._planned_path = []
                        # Also abandon the current explore target so we
                        # re-evaluate next tick.
                        self._explore_target = None
                    else:
                        action = "WAIT"
                        intended_cell = None
                        direction = None
                        self._planned_path = []
                else:
                    action = "WAIT"
                    intended_cell = None
                    direction = None
                    # We must invalidate the planned path so that on the next
                    # cycle the deliberative layer can re-plan if needed.
                    self._planned_path = []
            else:
                self._stuck_count = 0
        else:
            self._stuck_count = 0

        # 5) Broadcast our path intent BEFORE moving (so peers can react
        # next step). Only relevant for moves.
        if intended_cell is not None and direction is not None:
            self.coord.broadcast_intent(intended_cell, direction)

        # 6) Apply the action through the environment
        result = self.environment.apply(self, action)

        # 7) Post-action bookkeeping (claims, deliveries)
        self._post_action(action, result)

        return action

    # ------------------------------------------------------------------
    # Decision-making
    # ------------------------------------------------------------------
    def _decide(self, percept: "Percept"):
        """Return (action_name, intended_cell_or_None, direction_or_None)."""
        # Standing on an item, not carrying anything → pick it up
        if (
            not self.carrying
            and percept.adjacent_cells.get(self.position) == CellType.ITEM
        ):
            return ("PICK_UP", None, None)

        # Carrying an item and standing on the shipping zone → drop it
        if self.carrying and percept.on_shipping:
            return ("DROP", None, None)

        # (Re)select target if needed
        if self.kb.goal is None or not self._goal_still_valid():
            target = self.delib.select_target()
            self.kb.goal = target
            self._planned_path = []
            # If we just claimed a fresh item, announce it
            if target is not None and not self.carrying and target != self.shipping_zone:
                # Only claim if no peer with lower id already claims it
                owner = self.kb.claims.get(target)
                if owner is None or owner == self.id:
                    self.kb.update_claim(target, self.id)
                    self.coord.broadcast_claim(target)

        if self.kb.goal is None:
            # Nothing to do this step — explore or wait
            return self._explore_step(percept)

        # Need a path?
        if not self._planned_path:
            blocked = set(percept.adjacent_agents)
            path = self.delib.plan_path(self.kb.goal, blocked=blocked)
            if path is None or len(path) == 0:
                return ("WAIT", None, None)
            self._planned_path = path

        # Take the next step on the path
        next_cell = self._planned_path[0]
        direction = self._direction_to(next_cell)
        if direction is None:
            # Path lost coherence — wipe and wait one tick to re-plan
            self._planned_path = []
            return ("WAIT", None, None)

        # Pop the cell off the path; if the move fails the path is
        # invalidated by _post_action.
        self._planned_path = self._planned_path[1:]
        return (_DIR_TO_ACTION[direction], next_cell, direction)

    def _explore_step(self, percept: "Percept"):
        """When no target is known, head toward the nearest frontier.

        A *frontier* cell is a cell we know is FREE (or where we already
        stood) and which has at least one UNKNOWN neighbour inside the
        grid. We A*-plan a path to the nearest such cell, which
        guarantees forward progress as long as unknown areas exist.
        """
        from .pathfinding import a_star, neighbours as nb

        kb = self.kb

        def is_frontier(c: Coord) -> bool:
            ct = kb.cell(c)
            if ct == CellType.OBSTACLE:
                return False
            for n in nb(c, self.world_width, self.world_height):
                if kb.cell(n) == CellType.UNKNOWN:
                    return True
            return False

        # If we still have a valid exploration target, keep going.
        if self._explore_target is not None and is_frontier(self._explore_target):
            target = self._explore_target
        else:
            # Find the nearest known frontier by simple BFS over visited
            # + observed cells.
            target = self._nearest_frontier(is_frontier)
            self._explore_target = target

        if target is None or target == self.position:
            # Nothing left to explore from here — try a random valid
            # move so we don't deadlock; fall back to WAIT.
            for d in Direction.all():
                n = self.position + d.delta
                if not self.environment.in_bounds(n):
                    continue
                if kb.cell(n) == CellType.OBSTACLE:
                    continue
                if n in percept.adjacent_agents:
                    continue
                return (_DIR_TO_ACTION[d], n, d)
            return ("WAIT", None, None)

        # Plan an A* path to the frontier.
        blocked = set(percept.adjacent_agents)
        path = a_star(
            start=self.position,
            goal=target,
            known_map=kb.known_map,
            width=self.world_width,
            height=self.world_height,
            blocked=blocked,
        )
        if not path:
            # Drop this target and try a different direction next tick.
            self._explore_target = None
            return ("WAIT", None, None)

        next_cell = path[0]
        direction = self._direction_to(next_cell)
        if direction is None:
            self._explore_target = None
            return ("WAIT", None, None)
        return (_DIR_TO_ACTION[direction], next_cell, direction)

    def _nearest_frontier(self, is_frontier) -> Optional[Coord]:
        """BFS over the known-passable graph to find the closest frontier."""
        from collections import deque
        from .pathfinding import neighbours as nb

        kb = self.kb
        if is_frontier(self.position):
            return self.position

        seen: Set[Coord] = {self.position}
        queue: "deque[Coord]" = deque([self.position])
        while queue:
            cur = queue.popleft()
            for n in nb(cur, self.world_width, self.world_height):
                if n in seen:
                    continue
                seen.add(n)
                ct = kb.cell(n)
                if ct == CellType.OBSTACLE:
                    continue
                if ct == CellType.UNKNOWN:
                    # The current cell is a frontier and we already
                    # checked it above; but if we reach an unknown,
                    # we treat its predecessor as the frontier target.
                    return cur
                if is_frontier(n):
                    return n
                queue.append(n)
        return None

    def _goal_still_valid(self) -> bool:
        g = self.kb.goal
        if g is None:
            return False
        if self.carrying:
            return g == self.shipping_zone
        # Item must still be known to exist and not claimed by a
        # higher-priority peer.
        if g not in self.kb.known_items:
            return False
        owner = self.kb.claims.get(g)
        if owner is not None and owner != self.id and owner < self.id:
            return False
        return True

    def _direction_to(self, cell: Coord) -> Optional[Direction]:
        delta = cell - self.position
        for d in Direction.all():
            if d.delta == delta:
                return d
        return None

    def _find_sidestep(self, percept: "Percept") -> Optional[tuple]:
        """Find any free adjacent cell to step into. Returns (Direction, Coord)."""
        kb = self.kb
        for d in Direction.all():
            n = self.position + d.delta
            if not self.environment.in_bounds(n):
                continue
            ct = kb.cell(n)
            if ct == CellType.OBSTACLE:
                continue
            if n in percept.adjacent_agents:
                continue
            # Don't sidestep into an item cell when carrying.
            if self.carrying and ct == CellType.ITEM:
                continue
            return (d, n)
        return None

    # ------------------------------------------------------------------
    # Percept integration
    # ------------------------------------------------------------------
    def _integrate_percept(self, percept: "Percept") -> None:
        for coord, ct in percept.adjacent_cells.items():
            self.kb.update_cell(coord, ct)

    # ------------------------------------------------------------------
    # Post-action bookkeeping
    # ------------------------------------------------------------------
    def _post_action(self, action: str, result: str) -> None:
        kb = self.kb

        if result == "PICKED_UP":
            # The cell where we picked the item is no longer an item cell.
            kb.update_cell(self.position, CellType.FREE)
            kb.known_items.discard(self.position)
            # We may keep our claim until delivery, but the goal is now
            # the shipping zone.
            kb.goal = self.shipping_zone
            self._planned_path = []
            kb.carrying = True
            return

        if result == "DROPPED":
            assert self.carrying is None  # set by Environment
            original = None
            # We need to find what we just dropped — Environment cleared
            # `agent.carrying` already, so grab the most recent delivered.
            # Instead we maintain it ourselves: kb has the claim record.
            my_claim = kb.my_claim(self.id)
            if my_claim is not None:
                original = my_claim
                kb.release_claim(my_claim)
            else:
                # Fall back: use last delivered original position from env.
                # (Items deliver in shipping zone — we use position.)
                original = self.position
            self.coord.broadcast_release(original)
            self.coord.broadcast_delivered(original)
            kb.carrying = False
            kb.goal = None
            self._planned_path = []
            return

        if result == "BLOCKED":
            # Our planned next step is no longer valid — re-plan next tick.
            self._planned_path = []
            return

        if result == "MOVED":
            # Successful move — keep the rest of the planned path.
            self._visited.add(self.position)
            return

        if result == "WAIT":
            return

        # INVALID — wipe planning state and continue.
        self._planned_path = []
