"""
plot.py - top-down pictures of what the laptop sees (PNG bytes, thread-safe:
uses matplotlib's object API, not pyplot, so it can render off the event loop).
"""
from __future__ import annotations

import io
import math
from typing import Optional, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrow

from scene import ASPECT, Frame

MODE_MARK = {"approach": "o", "align": "s", "push": "^"}


def _axes(title: str = "", size=(6.4, 4.8)):
    fig = Figure(figsize=size, dpi=90)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlim(0, ASPECT)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_facecolor("#f4f4f2")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return fig, ax


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


def draw_goal(ax, goal, radius) -> None:
    if goal is None:
        return
    ax.add_patch(Circle(goal, radius, fill=False, ls="--", lw=1.5, color="#2b8a3e"))
    ax.plot(*goal, marker="*", ms=12, color="#2b8a3e")
    ax.annotate("goal", goal, xytext=(6, 6), textcoords="offset points", color="#2b8a3e", fontsize=9)


def draw_frame(ax, frame: Optional[Frame], colours: Sequence[str], unit: Optional[float],
               n_cars: int, info: Optional[dict] = None) -> None:
    if frame is None:
        ax.text(0.5 * ASPECT, 0.5, "no camera data", ha="center", va="center", color="#c92a2a")
        return
    L = unit or 0.07
    for i in range(n_cars):
        r = frame.robots[i] if i < len(frame.robots) else None
        col = colours[i % len(colours)]
        if r is None:
            continue
        dx, dy = math.cos(r.heading) * L / 2, math.sin(r.heading) * L / 2
        ax.add_patch(FancyArrow(r.x - dx, r.y - dy, 2 * dx, 2 * dy, width=L * 0.28,
                                head_width=L * 0.6, head_length=L * 0.45,
                                length_includes_head=True, color=col))
        mode = (info or {}).get("modes", [""] * n_cars)[i] if info else ""
        ax.annotate(f"{i}{' ' + mode if mode and mode != '-' else ''}", (r.x, r.y),
                    xytext=(8, -12), textcoords="offset points", fontsize=8, color=col)
        tg = (info or {}).get("targets", [None] * n_cars)
        if tg and i < len(tg) and tg[i] is not None:
            ax.plot([r.x, tg[i][0]], [r.y, tg[i][1]], ls=":", lw=1, color=col)
            ax.plot(*tg[i], marker="x", ms=6, color=col)
    if frame.target is not None:
        ax.add_patch(Circle(frame.target, L * 0.55, color="#7048e8", alpha=0.85))
        ax.annotate("object", frame.target, xytext=(8, 6), textcoords="offset points",
                    fontsize=9, color="#7048e8")


def scene_png(frame: Optional[Frame], colours, unit, n_cars, goal=None, goal_tol_cl=0.7,
              info=None, title="") -> bytes:
    fig, ax = _axes(title)
    if goal is not None and unit:
        draw_goal(ax, goal, goal_tol_cl * unit)
    draw_frame(ax, frame, colours, unit, n_cars, info)
    return _png(fig)


def run_png(log: list[dict], colours, unit, n_cars, goal=None, goal_tol_cl=0.7, title="") -> bytes:
    """Trajectories of every car and the object over a run."""
    fig, ax = _axes(title)
    if goal is not None and unit:
        draw_goal(ax, goal, goal_tol_cl * unit)
    for i in range(n_cars):
        pts = [row["cars"][i] for row in log if row["cars"][i] is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.5, color=colours[i % len(colours)],
                    label=f"car {i}")
            ax.plot(pts[0][0], pts[0][1], marker="o", ms=5, color=colours[i % len(colours)])
    obj = [row["target"] for row in log if row["target"] is not None]
    if obj:
        ax.plot([p[0] for p in obj], [p[1] for p in obj], lw=2.5, color="#7048e8", label="object")
        ax.plot(*obj[0], marker="o", ms=7, color="#7048e8")
        ax.plot(*obj[-1], marker="X", ms=9, color="#7048e8")
    ax.legend(loc="upper right", fontsize=8)
    return _png(fig)
