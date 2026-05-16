"""
Runnable demonstration of the warehouse Multi-Agent System.

Run with:

    python -m warehouse_mas.demo

Produces a step-by-step trace on stdout, followed by the four
performance metrics required by the PEAS performance measure.
"""

from __future__ import annotations

from .environment import Environment
from .simulation import Simulation
from .types import Coord


def build_demo_scenario():
    """A 10×8 warehouse with internal walls, 6 items, 3 agents.

    Map legend:
        . free       # obstacle      S shipping zone
        * item       digit  agent id
    """
    width, height = 10, 8

    # Internal walls — two vertical shelves with a gap, plus a cross-piece.
    obstacles = [
        # Left shelf
        Coord(3, 1), Coord(3, 2), Coord(3, 3),
        Coord(3, 5), Coord(3, 6),
        # Right shelf
        Coord(6, 1), Coord(6, 2),
        Coord(6, 4), Coord(6, 5), Coord(6, 6),
    ]

    items = [
        Coord(1, 1),
        Coord(1, 6),
        Coord(4, 4),
        Coord(5, 1),
        Coord(8, 2),
        Coord(8, 6),
    ]

    shipping = Coord(9, 0)

    env = Environment(
        width=width,
        height=height,
        obstacles=obstacles,
        item_positions=items,
        shipping_zone=shipping,
    )

    agent_positions = [Coord(0, 0), Coord(0, 7), Coord(9, 7)]
    sim = Simulation(env, agent_positions, max_steps=400)
    return env, sim


def main() -> None:
    env, sim = build_demo_scenario()

    print("=" * 60)
    print("Automated Warehouse MAS — demo scenario")
    print(f"Grid: {env.width}×{env.height}  "
          f"items: {env.total_items}  "
          f"agents: {len(sim.agents)}  "
          f"shipping: {env.shipping_zone}")
    print("=" * 60)
    print("Initial state:")
    print(env.render(sim.agents))
    print()

    metrics = sim.run(verbose=False)

    print("Final state:")
    print(env.render(sim.agents))
    print()
    print("Per-agent stats:")
    for a in sim.agents:
        print(f"  agent {a.id}: "
              f"avoided_collisions={a.avoided_collisions}, "
              f"messages_sent={a.messages_sent}")
    print()
    print("PEAS performance measure:")
    print(f"  {metrics.pretty()}")
    print()

    # Short trace summary — last 40 actions, for readability
    print("Last 40 trace entries:")
    for entry in sim.trace[-40:]:
        print(f"  step {entry.step:>3}  agent {entry.agent_id}  "
              f"{entry.position_before} -> {entry.position_after:}  "
              f"action={entry.action}")


if __name__ == "__main__":
    main()
