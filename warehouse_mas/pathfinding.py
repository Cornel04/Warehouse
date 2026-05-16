"""
A* pathfinding on the agent's locally-known map.

Treats CellType.OBSTACLE as blocked and CellType.UNKNOWN as
optimistically passable (the agent will discover the truth as it walks).
The destination cell is always considered passable so that we can plan
into an item cell or a shipping cell. Cells currently believed to be
occupied by *other* agents are passed in as a blocked set.
"""

from __future__ import annotations

import heapq
from typing import Dict, Iterable, List, Optional, Set

from .types import CellType, Coord, Direction


def neighbours(coord: Coord, width: int, height: int) -> Iterable[Coord]:
    for d in Direction.all():
        n = coord + d.delta
        if 0 <= n.x < width and 0 <= n.y < height:
            yield n


def a_star(
    start: Coord,
    goal: Coord,
    known_map: Dict[Coord, CellType],
    width: int,
    height: int,
    blocked: Optional[Set[Coord]] = None,
) -> Optional[List[Coord]]:
    """Return a list of coordinates from start (exclusive) to goal (inclusive).

    Returns None if no path is found. The start cell itself is *not*
    included in the returned path (callers want the next step).
    """
    if start == goal:
        return []

    blocked = blocked or set()

    def passable(c: Coord) -> bool:
        if c == goal:
            return True
        if c in blocked:
            return False
        cell = known_map.get(c, CellType.UNKNOWN)
        return cell != CellType.OBSTACLE

    open_heap: List = []
    counter = 0
    heapq.heappush(open_heap, (start.manhattan(goal), 0, counter, start))
    came_from: Dict[Coord, Coord] = {}
    g_score: Dict[Coord, int] = {start: 0}

    while open_heap:
        _, g, _, current = heapq.heappop(open_heap)
        if current == goal:
            # Reconstruct path
            path: List[Coord] = []
            node = current
            while node != start:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        for n in neighbours(current, width, height):
            if not passable(n):
                continue
            tentative = g + 1
            if tentative < g_score.get(n, 10**9):
                came_from[n] = current
                g_score[n] = tentative
                f = tentative + n.manhattan(goal)
                counter += 1
                heapq.heappush(open_heap, (f, tentative, counter, n))

    return None
