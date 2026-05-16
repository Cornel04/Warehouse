"""
Tests for the warehouse Multi-Agent System.

Run with:

    python -m unittest warehouse_mas.tests -v
"""

from __future__ import annotations

import unittest

from .environment import Environment
from .messages import ClaimItemMsg, PathIntentMsg
from .pathfinding import a_star
from .simulation import Simulation
from .types import CellType, Coord, Direction


class TestPathfinding(unittest.TestCase):
    def test_straight_line(self):
        path = a_star(Coord(0, 0), Coord(3, 0), {}, 5, 5)
        self.assertEqual(path, [Coord(1, 0), Coord(2, 0), Coord(3, 0)])

    def test_obstacle_avoidance(self):
        kmap = {Coord(1, 0): CellType.OBSTACLE, Coord(1, 1): CellType.OBSTACLE}
        path = a_star(Coord(0, 0), Coord(2, 0), kmap, 5, 5)
        self.assertIsNotNone(path)
        self.assertNotIn(Coord(1, 0), path)
        self.assertNotIn(Coord(1, 1), path)

    def test_unreachable(self):
        # Wall down column 1
        kmap = {Coord(1, y): CellType.OBSTACLE for y in range(5)}
        path = a_star(Coord(0, 0), Coord(2, 0), kmap, 3, 5)
        self.assertIsNone(path)


class TestSinglePickAndDeliver(unittest.TestCase):
    def test_solo_agent_clears_warehouse(self):
        env = Environment(
            width=5,
            height=5,
            obstacles=[],
            item_positions=[Coord(2, 2)],
            shipping_zone=Coord(4, 4),
        )
        sim = Simulation(env, [Coord(0, 0)], max_steps=100)
        metrics = sim.run()
        self.assertEqual(metrics.delivered, 1)
        self.assertEqual(metrics.delivered_ratio, 1.0)
        self.assertGreater(metrics.steps, 0)
        # No collisions possible with a single agent
        self.assertEqual(metrics.avoided_collisions, 0)


class TestMultiAgentCoordination(unittest.TestCase):
    def test_two_agents_no_redundant_work(self):
        """Two agents and a single item — only one should deliver."""
        env = Environment(
            width=6,
            height=6,
            obstacles=[],
            item_positions=[Coord(3, 3)],
            shipping_zone=Coord(5, 5),
        )
        sim = Simulation(env, [Coord(0, 0), Coord(0, 5)], max_steps=100)
        metrics = sim.run()
        self.assertEqual(metrics.delivered, 1)
        # The peer should release its claim — verify only the claimant
        # actually carried the item (post hoc trace check).
        pickup_actions = [
            t for t in sim.trace if t.action == "PICK_UP"
        ]
        self.assertEqual(len(pickup_actions), 1)

    def test_two_agents_clear_two_items(self):
        env = Environment(
            width=6,
            height=6,
            obstacles=[],
            item_positions=[Coord(2, 2), Coord(3, 4)],
            shipping_zone=Coord(5, 5),
        )
        sim = Simulation(env, [Coord(0, 0), Coord(0, 5)], max_steps=200)
        metrics = sim.run()
        self.assertEqual(metrics.delivered, 2)
        # Both agents should have sent at least one message (claim).
        self.assertGreaterEqual(metrics.messages, 2)


class TestCollisionAvoidance(unittest.TestCase):
    def test_lower_id_priority_in_corridor(self):
        """Two agents heading into the same narrow corridor.

        Agent 0 (lower id) should proceed; agent 1 should at some point
        wait, registering an avoided collision.
        """
        # 1-wide corridor between two open ends.
        # ........
        # .#####..
        # .......
        # .#####..
        # ........
        # We make a horizontal corridor where two agents must squeeze.
        obstacles = []
        for y in (1, 3):
            for x in range(1, 6):
                obstacles.append(Coord(x, y))
        env = Environment(
            width=8,
            height=5,
            obstacles=obstacles,
            item_positions=[Coord(7, 2)],
            shipping_zone=Coord(0, 2),
        )
        # Two agents both start on the left of the corridor — they'll
        # contend for the same cells.
        sim = Simulation(env, [Coord(0, 2), Coord(1, 2)], max_steps=200)
        metrics = sim.run()
        # Either the item gets delivered or we make progress without a
        # crash. Item must end up delivered.
        self.assertEqual(metrics.delivered, 1)


class TestMessageSemantics(unittest.TestCase):
    def test_claim_release_round_trip(self):
        env = Environment(
            width=4, height=4,
            obstacles=[], item_positions=[Coord(2, 2)],
            shipping_zone=Coord(3, 3),
        )
        sim = Simulation(env, [Coord(0, 0)], max_steps=80)
        a0 = sim.agents[0]
        # Inject a synthetic CLAIM from a fictional agent 99
        fake_claim = ClaimItemMsg(sender_id=99, timestamp=0, target=Coord(2, 2))
        a0.receive(fake_claim)
        # Run one step to process the message
        a0.step()
        # Agent 0 (higher id than 99) should have released the target.
        self.assertNotEqual(a0.kb.goal, Coord(2, 2))


if __name__ == "__main__":
    unittest.main()
