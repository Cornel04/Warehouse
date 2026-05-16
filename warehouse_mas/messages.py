"""
Messages exchanged between Worker Robot Agents.

Mirrors Table 3 of the design document. All messages are immutable
dataclasses. Each message carries a sender id and the simulation
timestamp at which it was broadcast. Concrete message types add
their own semantic fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .types import Coord, Direction, MsgType


@dataclass(frozen=True)
class Message:
    """Abstract base class for every message in the MAS."""
    sender_id: int
    timestamp: int

    def type(self) -> MsgType:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True)
class ClaimItemMsg(Message):
    """'I am committing to transport the item at (x, y).'"""
    target: Coord = Coord(0, 0)

    def type(self) -> MsgType:
        return MsgType.CLAIM_ITEM


@dataclass(frozen=True)
class ReleaseItemMsg(Message):
    """'I am no longer transporting the item at (x, y).'

    Sent on item delivery or on goal abandonment. Receivers remove
    the entry from their claim table.
    """
    target: Coord = Coord(0, 0)

    def type(self) -> MsgType:
        return MsgType.RELEASE_ITEM


@dataclass(frozen=True)
class PathIntentMsg(Message):
    """'In my next step I intend to enter cell (x', y').'

    Carries both the intended cell and the direction of movement,
    used by the reactive layer to negotiate right-of-way.
    """
    intended_cell: Coord = Coord(0, 0)
    direction: Optional[Direction] = None

    def type(self) -> MsgType:
        return MsgType.PATH_INTENT


@dataclass(frozen=True)
class DeliveredMsg(Message):
    """'The item originally at (x, y) has been delivered to the shipping zone.'"""
    original_position: Coord = Coord(0, 0)

    def type(self) -> MsgType:
        return MsgType.DELIVERED
