"""
Pygame visualization for the warehouse Multi-Agent System.

Run with:

    python -m warehouse_mas.gui

Controls:
    SPACE   pause / resume
    →       step once (while paused)
    ↑ / ↓   speed up / slow down
    R       reset the simulation
    ESC     quit

The GUI does not modify the simulation core — it builds a fresh
Simulation, drives it one tick at a time, and intercepts broadcast
messages via a thin wrapper around `Simulation._broadcast` so the
message log on the side panel reflects real MAS activity.
"""

from __future__ import annotations

import sys
from collections import deque
from typing import Deque, List, Optional, Tuple

import pygame

from .demo import build_demo_scenario
from .messages import (
    ClaimItemMsg,
    DeliveredMsg,
    Message,
    PathIntentMsg,
    ReleaseItemMsg,
)
from .simulation import Simulation
from .types import Coord, MsgType


# ----------------------------------------------------------------------
# Visual constants
# ----------------------------------------------------------------------
WINDOW_W, WINDOW_H = 1280, 760
PANEL_W = 380
GRID_AREA_PADDING = 24
FPS = 60

# Color palette (R, G, B)
BG = (18, 20, 26)
PANEL_BG = (26, 30, 38)
GRID_BG = (38, 42, 52)
GRID_LINE = (55, 60, 72)
TEXT = (220, 225, 235)
TEXT_DIM = (140, 150, 165)
TEXT_HIGHLIGHT = (255, 220, 130)
OBSTACLE = (70, 75, 88)
OBSTACLE_EDGE = (95, 100, 115)
SHIPPING = (240, 195, 70)
SHIPPING_EDGE = (255, 220, 130)
ITEM = (245, 130, 65)
ITEM_EDGE = (255, 170, 110)
ACCENT = (95, 175, 255)
GOOD = (90, 215, 140)
WARN = (255, 170, 90)
BAD = (235, 90, 100)

# Distinct colors for up to 8 agents (extra agents cycle)
AGENT_COLORS = [
    (95, 175, 255),    # blue
    (190, 130, 255),   # purple
    (90, 215, 140),    # green
    (255, 105, 170),   # pink
    (245, 220, 110),   # yellow
    (110, 230, 230),   # cyan
    (255, 140, 90),    # orange
    (160, 200, 110),   # lime
]

# Message colors for the log
MSG_COLORS = {
    MsgType.CLAIM_ITEM:   (255, 220, 130),
    MsgType.RELEASE_ITEM: (200, 180, 220),
    MsgType.PATH_INTENT:  (130, 200, 255),
    MsgType.DELIVERED:    (130, 230, 160),
}


def agent_color(agent_id: int) -> Tuple[int, int, int]:
    return AGENT_COLORS[agent_id % len(AGENT_COLORS)]


# ----------------------------------------------------------------------
# Logged-message record
# ----------------------------------------------------------------------
class LogEntry:
    __slots__ = ("step", "sender_id", "kind", "text")

    def __init__(self, step: int, sender_id: int, kind: MsgType, text: str):
        self.step = step
        self.sender_id = sender_id
        self.kind = kind
        self.text = text


def describe(msg: Message) -> str:
    t = msg.type()
    if t == MsgType.CLAIM_ITEM and isinstance(msg, ClaimItemMsg):
        return f"CLAIM_ITEM {msg.target}"
    if t == MsgType.RELEASE_ITEM and isinstance(msg, ReleaseItemMsg):
        return f"RELEASE {msg.target}"
    if t == MsgType.PATH_INTENT and isinstance(msg, PathIntentMsg):
        d = msg.direction.name if msg.direction else "?"
        return f"PATH_INTENT {msg.intended_cell} {d}"
    if t == MsgType.DELIVERED and isinstance(msg, DeliveredMsg):
        return f"DELIVERED {msg.original_position}"
    return t.value


# ----------------------------------------------------------------------
# Visualizer
# ----------------------------------------------------------------------
class Visualizer:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Warehouse MAS — Agent Visualization")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("dejavusans", 22, bold=True)
        self.font_h = pygame.font.SysFont("dejavusans", 16, bold=True)
        self.font = pygame.font.SysFont("dejavusans", 14)
        self.font_mono = pygame.font.SysFont("dejavusansmono", 13)
        self.font_small = pygame.font.SysFont("dejavusans", 12)

        self.paused = False
        self.steps_per_second = 4.0      # simulation ticks/sec
        self.time_accum = 0.0
        self.frame_phase = 0.0           # 0..1 progress between sim ticks (for smooth motion)

        self.message_log: Deque[LogEntry] = deque(maxlen=60)
        # Trails: agent_id -> deque of (Coord, alpha-fade-step)
        self.trails: List[Deque[Coord]] = []
        # Previous positions to animate motion between ticks
        self.prev_positions: List[Coord] = []

        self._build_sim()

    # ------------------------------------------------------------------
    # Build / reset
    # ------------------------------------------------------------------
    def _build_sim(self) -> None:
        env, sim = build_demo_scenario()
        self.env = env
        self.sim = sim

        # Intercept broadcasts to populate the message log. Each agent
        # captured the broadcast callable at construction time, so we
        # have to replace it on each agent (not on the Simulation).
        original = sim._broadcast

        def make_interceptor(orig):
            def intercepted(msg: Message) -> None:
                orig(msg)
                self.message_log.appendleft(
                    LogEntry(
                        step=self.sim.step_counter,
                        sender_id=msg.sender_id,
                        kind=msg.type(),
                        text=describe(msg),
                    )
                )
            return intercepted

        wrapper = make_interceptor(original)
        sim._broadcast = wrapper  # type: ignore[assignment]
        for agent in sim.agents:
            agent._broadcast_fn = wrapper

        self.trails = [deque(maxlen=8) for _ in sim.agents]
        for trail, a in zip(self.trails, sim.agents):
            trail.append(a.position)
        self.prev_positions = [a.position for a in sim.agents]
        self.frame_phase = 1.0
        self.message_log.clear()

    def reset(self) -> None:
        self._build_sim()
        self.paused = False

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _grid_area(self) -> pygame.Rect:
        return pygame.Rect(
            GRID_AREA_PADDING,
            GRID_AREA_PADDING,
            WINDOW_W - PANEL_W - GRID_AREA_PADDING * 2,
            WINDOW_H - GRID_AREA_PADDING * 2,
        )

    def _cell_size(self) -> int:
        area = self._grid_area()
        cw = area.width // self.env.width
        ch = area.height // self.env.height
        return max(1, min(cw, ch))

    def _grid_origin(self) -> Tuple[int, int]:
        area = self._grid_area()
        cell = self._cell_size()
        gw = self.env.width * cell
        gh = self.env.height * cell
        return (area.x + (area.width - gw) // 2, area.y + (area.height - gh) // 2)

    def _cell_rect(self, x: int, y: int) -> pygame.Rect:
        ox, oy = self._grid_origin()
        cell = self._cell_size()
        return pygame.Rect(ox + x * cell, oy + y * cell, cell, cell)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_RIGHT:
                        if self.paused:
                            self._advance_one_tick()
                    elif event.key == pygame.K_UP:
                        self.steps_per_second = min(40.0, self.steps_per_second * 1.4)
                    elif event.key == pygame.K_DOWN:
                        self.steps_per_second = max(0.5, self.steps_per_second / 1.4)
                    elif event.key == pygame.K_r:
                        self.reset()

            # Time progression
            if not self.paused and not self.env.is_cleared() and self.sim.step_counter < self.sim.max_steps:
                step_duration = 1.0 / self.steps_per_second
                self.time_accum += dt
                while self.time_accum >= step_duration:
                    self.time_accum -= step_duration
                    self._advance_one_tick()
                self.frame_phase = min(1.0, self.time_accum / step_duration)
            else:
                self.frame_phase = 1.0

            self._draw()
            pygame.display.flip()

        pygame.quit()
        sys.exit(0)

    def _advance_one_tick(self) -> None:
        if self.env.is_cleared() or self.sim.step_counter >= self.sim.max_steps:
            return
        # Snapshot positions BEFORE stepping (for smooth interpolation)
        self.prev_positions = [a.position for a in self.sim.agents]

        # Step the simulation one tick (mirrors Simulation.run inner body)
        self.sim.step_counter += 1
        for agent in self.sim.agents:
            position_before = agent.position
            action = agent.step()
            from .simulation import TraceEntry
            self.sim.trace.append(
                TraceEntry(
                    step=self.sim.step_counter,
                    agent_id=agent.id,
                    position_before=position_before,
                    action=action,
                    position_after=agent.position,
                )
            )

        for i, agent in enumerate(self.sim.agents):
            if not self.trails[i] or self.trails[i][-1] != agent.position:
                self.trails[i].append(agent.position)

        self.time_accum = 0.0
        self.frame_phase = 0.0

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw(self) -> None:
        self.screen.fill(BG)
        self._draw_grid()
        self._draw_panel()

    def _draw_grid(self) -> None:
        area = self._grid_area()
        pygame.draw.rect(self.screen, GRID_BG, area, border_radius=6)

        cell = self._cell_size()
        ox, oy = self._grid_origin()

        # Cell separator lines
        for x in range(self.env.width + 1):
            pygame.draw.line(
                self.screen, GRID_LINE,
                (ox + x * cell, oy),
                (ox + x * cell, oy + self.env.height * cell),
                1,
            )
        for y in range(self.env.height + 1):
            pygame.draw.line(
                self.screen, GRID_LINE,
                (ox, oy + y * cell),
                (ox + self.env.width * cell, oy + y * cell),
                1,
            )

        # Obstacles
        for o in self.env.obstacles:
            r = self._cell_rect(o.x, o.y).inflate(-2, -2)
            pygame.draw.rect(self.screen, OBSTACLE, r, border_radius=3)
            pygame.draw.rect(self.screen, OBSTACLE_EDGE, r, 1, border_radius=3)

        # Shipping zone (with pulsing border)
        s = self.env.shipping_zone
        sr = self._cell_rect(s.x, s.y).inflate(-3, -3)
        pygame.draw.rect(self.screen, SHIPPING, sr, border_radius=4)
        pygame.draw.rect(self.screen, SHIPPING_EDGE, sr, 2, border_radius=4)
        label = self.font_small.render("SHIP", True, (60, 40, 0))
        self.screen.blit(label, label.get_rect(center=sr.center))

        # Items (with claim ring if claimed)
        active_claims = self._aggregate_claims()
        t_ms = pygame.time.get_ticks()
        for coord, item in self.env.items.items():
            if item.delivered:
                continue
            cr = self._cell_rect(coord.x, coord.y)
            radius = max(4, cell // 2 - 4)
            cx, cy = cr.center
            # Subtle pulse
            pulse = 1 + 0.06 * ((t_ms // 60) % 20 - 10) / 10.0
            pygame.draw.circle(self.screen, ITEM, (cx, cy), int(radius * pulse))
            pygame.draw.circle(self.screen, ITEM_EDGE, (cx, cy), int(radius * pulse), 2)
            claimant = active_claims.get(coord)
            if claimant is not None:
                pygame.draw.circle(
                    self.screen, agent_color(claimant),
                    (cx, cy), int(radius * pulse) + 4, 2,
                )

        # Trails
        for aid, trail in enumerate(self.trails):
            base = agent_color(aid)
            n = len(trail)
            for i, coord in enumerate(list(trail)[:-1] if n > 1 else []):
                age = (n - 1 - i)
                alpha = max(20, 130 - age * 18)
                tr = self._cell_rect(coord.x, coord.y).inflate(-cell // 2, -cell // 2)
                surf = pygame.Surface((tr.width, tr.height), pygame.SRCALPHA)
                pygame.draw.circle(
                    surf, (*base, alpha),
                    (tr.width // 2, tr.height // 2),
                    tr.width // 2,
                )
                self.screen.blit(surf, tr.topleft)

        # Agents — interpolated between prev and current position
        for i, agent in enumerate(self.sim.agents):
            color = agent_color(i)
            prev = self.prev_positions[i] if i < len(self.prev_positions) else agent.position
            curr = agent.position
            t = self.frame_phase
            pr = self._cell_rect(prev.x, prev.y).center
            cr2 = self._cell_rect(curr.x, curr.y).center
            x = pr[0] + (cr2[0] - pr[0]) * t
            y = pr[1] + (cr2[1] - pr[1]) * t
            radius = max(6, cell // 2 - 4)
            # Body
            pygame.draw.circle(self.screen, color, (int(x), int(y)), radius)
            # Outline (thicker if carrying)
            outline_color = (255, 255, 255) if agent.carrying else (20, 22, 28)
            outline_w = 3 if agent.carrying else 2
            pygame.draw.circle(self.screen, outline_color, (int(x), int(y)), radius, outline_w)
            # ID label
            label = self.font_small.render(str(agent.id), True, (15, 18, 24))
            self.screen.blit(label, label.get_rect(center=(int(x), int(y))))
            # If carrying, small indicator dot
            if agent.carrying:
                pygame.draw.circle(self.screen, ITEM, (int(x + radius * 0.55), int(y - radius * 0.55)), 4)
                pygame.draw.circle(self.screen, ITEM_EDGE, (int(x + radius * 0.55), int(y - radius * 0.55)), 4, 1)

    def _aggregate_claims(self) -> dict:
        """Return the union of all agents' known claims (item_coord -> agent_id)."""
        merged: dict = {}
        for a in self.sim.agents:
            for coord, aid in a.kb.claims.items():
                if coord in self.env.items and not self.env.items[coord].delivered:
                    merged[coord] = aid
        return merged

    # ------------------------------------------------------------------
    # Side panel
    # ------------------------------------------------------------------
    def _draw_panel(self) -> None:
        x0 = WINDOW_W - PANEL_W
        panel = pygame.Rect(x0, 0, PANEL_W, WINDOW_H)
        pygame.draw.rect(self.screen, PANEL_BG, panel)
        pygame.draw.line(self.screen, GRID_LINE, (x0, 0), (x0, WINDOW_H), 1)

        x = x0 + 18
        y = 18

        # Title
        title = self.font_title.render("Warehouse MAS", True, TEXT)
        self.screen.blit(title, (x, y))
        y += title.get_height() + 4
        sub = self.font_small.render(
            "ICA1 — Giuroiu & Gunescu",
            True, TEXT_DIM,
        )
        self.screen.blit(sub, (x, y))
        y += sub.get_height() + 16

        # Status pill
        if self.env.is_cleared():
            status_text, status_col = "WAREHOUSE CLEARED", GOOD
        elif self.sim.step_counter >= self.sim.max_steps:
            status_text, status_col = "MAX STEPS REACHED", BAD
        elif self.paused:
            status_text, status_col = "PAUSED", WARN
        else:
            status_text, status_col = "RUNNING", ACCENT
        pill = pygame.Rect(x, y, PANEL_W - 36, 26)
        pygame.draw.rect(self.screen, (45, 50, 62), pill, border_radius=13)
        pygame.draw.circle(self.screen, status_col, (pill.x + 14, pill.centery), 5)
        st = self.font.render(status_text, True, status_col)
        self.screen.blit(st, (pill.x + 28, pill.y + (pill.height - st.get_height()) // 2))
        speed = self.font_small.render(f"{self.steps_per_second:.1f} steps/s", True, TEXT_DIM)
        self.screen.blit(speed, (pill.right - speed.get_width() - 10, pill.y + (pill.height - speed.get_height()) // 2))
        y += pill.height + 18

        # Metrics
        y = self._draw_section_header(x, y, "Performance Metrics")
        metrics = self.sim.collect_metrics()
        y = self._draw_metric_row(x, y, "Steps", str(metrics.steps), ACCENT)
        y = self._draw_metric_row(x, y, "Messages", str(metrics.messages), TEXT)
        y = self._draw_metric_row(x, y, "Avoided collisions", str(metrics.avoided_collisions), WARN)
        delivered = f"{metrics.delivered}/{metrics.total_items}"
        y = self._draw_metric_row(x, y, "Delivered", delivered, GOOD)
        # Progress bar
        bar = pygame.Rect(x, y, PANEL_W - 36, 8)
        pygame.draw.rect(self.screen, (45, 50, 62), bar, border_radius=4)
        if metrics.total_items > 0:
            fill_w = int(bar.width * metrics.delivered_ratio)
            if fill_w > 0:
                fill = pygame.Rect(bar.x, bar.y, fill_w, bar.height)
                pygame.draw.rect(self.screen, GOOD, fill, border_radius=4)
        y += bar.height + 18

        # Agents
        y = self._draw_section_header(x, y, "Agents")
        for agent in self.sim.agents:
            col = agent_color(agent.id)
            pygame.draw.circle(self.screen, col, (x + 8, y + 8), 7)
            pygame.draw.circle(self.screen, (20, 22, 28), (x + 8, y + 8), 7, 1)
            line1 = self.font.render(
                f"Agent {agent.id}  pos {agent.position}",
                True, TEXT,
            )
            self.screen.blit(line1, (x + 22, y))
            carry = "carrying item" if agent.carrying else "empty-handed"
            goal_str = f"goal {agent.kb.goal}" if agent.kb.goal else "no goal"
            line2 = self.font_small.render(
                f"{carry}  ·  {goal_str}  ·  msg sent {agent.messages_sent}",
                True, TEXT_DIM,
            )
            self.screen.blit(line2, (x + 22, y + 16))
            y += 36
        y += 6

        # Message log
        y = self._draw_section_header(x, y, "Message Log (broadcast)")
        log_area = pygame.Rect(x, y, PANEL_W - 36, WINDOW_H - y - 100)
        pygame.draw.rect(self.screen, (22, 25, 32), log_area, border_radius=4)
        clip = self.screen.get_clip()
        self.screen.set_clip(log_area)
        ly = log_area.y + 6
        for entry in list(self.message_log)[:14]:
            col = MSG_COLORS.get(entry.kind, TEXT)
            tag = f"[{entry.step:>3}] A{entry.sender_id}"
            tag_surf = self.font_mono.render(tag, True, TEXT_DIM)
            self.screen.blit(tag_surf, (log_area.x + 8, ly))
            text_surf = self.font_mono.render(entry.text, True, col)
            self.screen.blit(text_surf, (log_area.x + 8 + tag_surf.get_width() + 8, ly))
            ly += 18
            if ly > log_area.bottom - 4:
                break
        self.screen.set_clip(clip)
        y = log_area.bottom + 12

        # Controls help
        self._draw_controls_help(x0)

    def _draw_section_header(self, x: int, y: int, text: str) -> int:
        surf = self.font_h.render(text, True, TEXT_HIGHLIGHT)
        self.screen.blit(surf, (x, y))
        y += surf.get_height() + 4
        pygame.draw.line(self.screen, GRID_LINE, (x, y), (x + PANEL_W - 36, y), 1)
        y += 10
        return y

    def _draw_metric_row(self, x: int, y: int, label: str, value: str, color) -> int:
        lab = self.font.render(label, True, TEXT_DIM)
        self.screen.blit(lab, (x, y))
        val = self.font_h.render(value, True, color)
        self.screen.blit(val, (x + PANEL_W - 36 - val.get_width(), y - 2))
        return y + 22

    def _draw_controls_help(self, x0: int) -> None:
        lines = [
            ("SPACE", "pause / resume"),
            ("→", "step (when paused)"),
            ("↑ / ↓", "speed up / down"),
            ("R", "reset"),
            ("ESC", "quit"),
        ]
        x = x0 + 18
        y = WINDOW_H - 18 - len(lines) * 16
        for key, action in lines:
            k = self.font_mono.render(key, True, TEXT_HIGHLIGHT)
            self.screen.blit(k, (x, y))
            a = self.font_small.render(action, True, TEXT_DIM)
            self.screen.blit(a, (x + 70, y + 1))
            y += 16


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def main() -> None:
    Visualizer().run()


if __name__ == "__main__":
    main()
