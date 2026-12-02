"""
plot.py - top-down pictures of what the laptop sees (PNG bytes, thread-safe:
uses matplotlib's object API, not pyplot, so it can render off the event loop).

Everything is drawn in FLOOR coordinates. `view` is the camera picture's
outline on the floor (Tracker.view_polygon()): a rectangle for a camera
looking straight down, a trapezoid once a tilted camera has been calibrated.
"""
from __future__ import annotations

import io
import math
from typing import Optional, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrow, Polygon

from scene import IMAGE_CORNERS, Frame


def _axes(title: str = "", view=None, size=(6.4, 4.8)):
    view = list(view or IMAGE_CORNERS)
    fig = Figure(figsize=size, dpi=90)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    xs, ys = [p[0] for p in view], [p[1] for p in view]
    pad = 0.03 * max(max(xs) - min(xs), max(ys) - min(ys))
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_facecolor("#e9e9e6")
    ax.add_patch(Polygon(view, closed=True, facecolor="#f7f7f5", edgecolor="#adb5bd", lw=1))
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
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, "no camera data", ha="center", va="center",
                color="#c92a2a")
        return
    L = unit or 0.07
    info = info or {}
    modes = info.get("modes") or [""] * n_cars
    track = info.get("track") or [""] * n_cars
    targets = info.get("targets") or [None] * n_cars
    for i in range(n_cars):
        r = frame.robots[i] if i < len(frame.robots) else None
        col = colours[i % len(colours)]
        if r is None:
            continue
        dx, dy = math.cos(r.heading) * L / 2, math.sin(r.heading) * L / 2
        ax.add_patch(FancyArrow(r.x - dx, r.y - dy, 2 * dx, 2 * dy, width=L * 0.28,
                                head_width=L * 0.6, head_length=L * 0.45,
                                length_includes_head=True, color=col))
        mode = modes[i] if i < len(modes) and modes[i] not in ("-", "") else ""
        ax.annotate(f"{i} {mode}".strip(), (r.x, r.y), xytext=(8, -12),
                    textcoords="offset points", fontsize=8, color=col)
        if i < len(targets) and targets[i] is not None:
            ax.plot([r.x, targets[i][0]], [r.y, targets[i][1]], ls=":", lw=1, color=col)
            ax.plot(*targets[i], marker="x", ms=6, color=col)
    lost = [f"{i}: {t}" for i, t in enumerate(track) if t in ("coasting", "searching", "lost")]
    if lost:
        ax.text(0.01, 0.01, "  ".join(lost), transform=ax.transAxes, fontsize=8, color="#c92a2a")
    if frame.objects is not None:                    # one object per car, in its car's colour
        assign = info.get("assign") or list(range(n_cars))
        for k, o in enumerate(frame.objects):
            if o is None:
                continue
            cars = [i for i, a in enumerate(assign) if a == k]
            col = colours[cars[0] % len(colours)] if cars else "#7048e8"
            ax.add_patch(Circle(o, L * 0.55, color=col, alpha=0.45, ec=col, lw=2))
            ax.annotate(f"object {k + 1}" + (f" (car {cars[0]})" if cars else ""), o, xytext=(8, 6),
                        textcoords="offset points", fontsize=8, color=col)
    elif frame.target is not None:
        ax.add_patch(Circle(frame.target, L * 0.55, color="#7048e8", alpha=0.85))
        ax.annotate("object", frame.target, xytext=(8, 6), textcoords="offset points",
                    fontsize=9, color="#7048e8")


def scene_png(frame: Optional[Frame], colours, unit, n_cars, goal=None, goal_tol_cl=0.7,
              info=None, title="", view=None) -> bytes:
    """goal in FLOOR coordinates (Tracker.to_floor of the image-space goal)."""
    fig, ax = _axes(title, view)
    if goal is not None and unit:
        draw_goal(ax, goal, goal_tol_cl * unit)
    draw_frame(ax, frame, colours, unit, n_cars, info)
    return _png(fig)


def run_png(log: list[dict], colours, unit, n_cars, goal=None, goal_tol_cl=0.7, title="",
            view=None) -> bytes:
    """Trajectories of every car and the object over a run (floor coordinates)."""
    fig, ax = _axes(title, view)
    if goal is not None and unit:
        draw_goal(ax, goal, goal_tol_cl * unit)
    for i in range(n_cars):
        pts = [row["cars"][i] for row in log if row["cars"][i] is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.5, color=colours[i % len(colours)],
                    label=f"car {i}")
            ax.plot(pts[0][0], pts[0][1], marker="o", ms=5, color=colours[i % len(colours)])
    tracks = {}                                       # object k -> its positions
    for row in log:
        objs = row.get("objects") or [row["target"]]
        for k, o in enumerate(objs):
            if o is not None:
                tracks.setdefault(k, []).append(o)
    many = len(tracks) > 1
    for k, obj in tracks.items():
        col = colours[k % len(colours)] if many else "#7048e8"
        ax.plot([p[0] for p in obj], [p[1] for p in obj], lw=2.5, color=col, alpha=0.6 if many else 1,
                ls="--" if many else "-", label=f"object {k + 1}" if many else "object")
        ax.plot(*obj[0], marker="o", ms=7, color=col)
        ax.plot(*obj[-1], marker="X", ms=9, color=col)
    ax.legend(loc="upper right", fontsize=8)
    return _png(fig)
