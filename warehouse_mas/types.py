"""
Basic type definitions shared across the MAS.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple


@dataclass(frozen=True)
class Coord:
    """An immutable (x, y) grid coordinate."""
    x: int
    y: int

    def __add__(self, other: "Coord") -> "Coord":
        return Coord(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Coord") -> "Coord":
        return Coord(self.x - other.x, self.y - other.y)

    def manhattan(self, other: "Coord") -> int:
        return abs(self.x - other.x) + abs(self.y - other.y)

    def as_tuple(self) -> Tuple[int, int]:
        return (self.x, self.y)

    def __repr__(self) -> str:  # compact repr for traces
        return f"({self.x},{self.y})"


class CellType(Enum):
    """What occupies a single grid cell, as far as the environment knows."""
    FREE = auto()
    OBSTACLE = auto()
    ITEM = auto()
    SHIPPING = auto()
    UNKNOWN = auto()  # used only inside an agent's local map


class Direction(Enum):
    """The four orthogonal moves available to an agent."""
    NORTH = Coord(0, -1)
    SOUTH = Coord(0, 1)
    EAST = Coord(1, 0)
    WEST = Coord(-1, 0)

    @classmethod
    def all(cls):
        return [cls.NORTH, cls.SOUTH, cls.EAST, cls.WEST]

    @property
    def delta(self) -> Coord:
        return self.value


class MsgType(Enum):
    """Performatives used in the MAS communication language."""
    CLAIM_ITEM = "CLAIM_ITEM"
    RELEASE_ITEM = "RELEASE_ITEM"
    PATH_INTENT = "PATH_INTENT"
    DELIVERED = "DELIVERED"
