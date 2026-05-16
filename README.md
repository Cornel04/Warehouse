# Automated Warehouse — Multi-Agent System

Reference implementation of the laboratory assignment
*Automated Warehouse Material Handling using MAS* (Components 4, 5 and 6),
ICA1 group, authored by Giuroiu Tudor and Gunescu Cornel.

A homogeneous team of cooperative `WorkerRobot` agents collect scattered
items in a discrete 2D grid warehouse and transport them to a shipping
zone. Coordination is fully decentralized and based on asynchronous
broadcast messages: `CLAIM_ITEM`, `RELEASE_ITEM`, `PATH_INTENT`,
`DELIVERED`. There is no central dispatcher.

## How it maps to the design documents

The code follows the class diagram in Section 2.4 of *Components 5 & 6*
one-to-one:

| Design element                | File                          |
|-------------------------------|-------------------------------|
| `Simulation`                  | `warehouse_mas/simulation.py` |
| `Environment` / `Item` / `Percept` | `warehouse_mas/environment.py` |
| `WorkerRobot`                 | `warehouse_mas/worker_robot.py` |
| `KnowledgeBase`               | `warehouse_mas/knowledge_base.py` |
| `ReactiveLayer`, `CoordinationLayer`, `DeliberativeLayer` | `warehouse_mas/layers.py` |
| `Message` and subclasses      | `warehouse_mas/messages.py`   |
| A* used by deliberative layer | `warehouse_mas/pathfinding.py` |
| Shared types (`Coord`, `Direction`, `CellType`, `MsgType`) | `warehouse_mas/types.py` |

Each `WorkerRobot` is a **hybrid (layered) reactive–deliberative agent**.
Each simulation tick the three layers run in the order **Reactive →
Coordination → Deliberative** (the Reactive layer is invoked last in
code so that it can override a deliberative decision before it is
executed, which is the correct precedence semantics — the *reactive*
layer has the highest priority over the chosen action).

The four indicators required by the PEAS performance measure are
collected in the `Metrics` dataclass returned by `Simulation.run()`:

1. total simulation steps,
2. total messages exchanged,
3. number of avoided collisions,
4. ratio of items delivered to items spawned.

## Running the demo

```bash
python -m warehouse_mas
```

This builds a 10×8 warehouse with internal shelves, 6 items, 3 agents
and a shipping zone at the top-right. It prints the initial and final
grid, the per-agent message count, and the four PEAS performance
indicators.

## Running the visual GUI

```bash
pip install pygame
python -m warehouse_mas.gui
```

A pygame window opens with:

- **Live grid** — agents are colored circles that glide between cells,
  obstacles are dark slabs, items pulse in orange, the shipping zone is
  gold. An item gains a colored ring when an agent claims it, so the
  `CLAIM_ITEM` protocol is visible in real time. Agents carrying an
  item get a white outline and a small dot in the corner. Faded trails
  show each agent's recent path.
- **Side panel** — running status pill, live PEAS metrics with progress
  bar, per-agent rows (position, carrying state, current goal, messages
  sent), and a colored broadcast log showing the last ~14 messages
  exchanged across the MAS.
- **Controls** — `SPACE` pause/resume, `→` step once while paused,
  `↑ / ↓` speed up / slow down, `R` reset, `ESC` quit.

The GUI does not modify the simulation core. It builds a fresh
`Simulation` from the same `build_demo_scenario`, drives it one tick
per frame, and intercepts broadcasts through a thin wrapper so the
message log reflects the real MAS activity.

## Running the tests

```bash
python -m unittest warehouse_mas.tests -v
```

Tests cover A* pathfinding, single-agent end-to-end delivery, two-agent
no-redundant-work coordination, lower-id priority deadlock resolution
in a narrow corridor, and the CLAIM/RELEASE message round-trip.

## Communication primitives (Table 3 of *Components 5 & 6*)

| Message            | Parameters                       | Semantics                                                                  |
|--------------------|----------------------------------|----------------------------------------------------------------------------|
| `CLAIM_ITEM`       | sender id, (x, y)                | "I am committing to transport the item at (x, y)."                          |
| `RELEASE_ITEM`     | sender id, (x, y)                | "I am no longer transporting the item at (x, y)."                           |
| `PATH_INTENT`      | sender id, (x, y), direction     | "In my next step I intend to enter cell (x', y')."                          |
| `DELIVERED`        | sender id, (x, y)                | "The item originally at (x, y) has been delivered to the shipping zone."   |

Conflicts on a contested cell are resolved by the deterministic
**lower-id has priority** rule, applied locally in the reactive layer.

## File layout

```
warehouse_mas/
├── __init__.py
├── __main__.py
├── demo.py
├── environment.py
├── knowledge_base.py
├── layers.py
├── messages.py
├── pathfinding.py
├── simulation.py
├── tests.py
├── types.py
└── worker_robot.py
```

## Customising a scenario

```python
from warehouse_mas import Environment, Simulation, Coord

env = Environment(
    width=12, height=10,
    obstacles=[Coord(4, 2), Coord(4, 3), Coord(4, 4)],
    item_positions=[Coord(1, 1), Coord(9, 8), Coord(6, 5)],
    shipping_zone=Coord(11, 0),
)
sim = Simulation(env, agent_positions=[Coord(0, 0), Coord(0, 9)], max_steps=300)
metrics = sim.run()
print(metrics.pretty())
```
