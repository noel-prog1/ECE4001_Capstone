"""
scene.py - decode the ARROW phone page's packets (Cutebot_Arrow_Update) into
car poses, and keep the latest frame for the controller.

Packet (unchanged wire format, new meaning):
    [N, targetX, targetY, rear1X, rear1Y .. rearNX, rearNY, front1X, front1Y .. frontNX, frontNY]
    0..254 across / down the 4:3 picture, 255 = not seen.
The arrow page derives rear_i and front_i from car i's single triangle, so
front_i belongs to car i (laptop_hub.parse_scene drops missing fronts and so
loses that pairing - use decode_arrow_packet instead).

View frame used everywhere in the demo:
    x to the right, 0 .. 4/3;  y UP, 0 .. 1 (picture bottom = 0)
    heading = angle of rear->front, counter-clockwise from +x, radians.
With the phone looking straight down this is a true top view, so "rotate
left" on a car increases its heading. Distances are in picture heights; the
controller converts them to car lengths using the measured arrow length.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

ASPECT = 4.0 / 3.0
NO_VALUE = 255
MAX_CARS = 4


@dataclass
class Pose:
    x: float
    y: float
    heading: float          # radians, CCW from +x
    length: float           # rear->front distance (arrow length), view units


@dataclass
class Frame:
    t: float                            # laptop time.monotonic() at arrival
    n: int                              # cars the page was set to track
    target: Optional[tuple[float, float]]
    robots: list[Optional[Pose]]        # index = robot ID (page "Bot i+1")
    raw: bytes


def byte_to_view(xb: int, yb: int) -> Optional[tuple[float, float]]:
    if xb == NO_VALUE or yb == NO_VALUE:
        return None
    return (xb / 254.0 * ASPECT, 1.0 - yb / 254.0)


def view_to_byte(x: float, y: float) -> tuple[int, int]:
    """Inverse of byte_to_view (used by the simulator)."""
    q = lambda v: max(0, min(254, round(v * 254)))
    return q(x / ASPECT), q(1.0 - y)


def decode_arrow_packet(raw: bytes, t: Optional[float] = None) -> Optional[Frame]:
    if len(raw) < 1:
        return None
    n = raw[0]
    if not 1 <= n <= MAX_CARS or len(raw) < 3 + 4 * n:
        return None
    target = byte_to_view(raw[1], raw[2])
    robots: list[Optional[Pose]] = []
    for i in range(n):
        rear = byte_to_view(raw[3 + 2 * i], raw[4 + 2 * i])
        front = byte_to_view(raw[3 + 2 * n + 2 * i], raw[4 + 2 * n + 2 * i])
        if rear is None or front is None:
            robots.append(None)
            continue
        dx, dy = front[0] - rear[0], front[1] - rear[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            robots.append(None)
            continue
        robots.append(Pose((rear[0] + front[0]) / 2, (rear[1] + front[1]) / 2,
                           math.atan2(dy, dx), length))
    return Frame(time.monotonic() if t is None else t, n, target, robots, bytes(raw))


def _smooth(poses: list[Pose]) -> Pose:
    """Median position / length and circular-mean heading of a few poses."""
    med = lambda v: sorted(v)[len(v) // 2]
    return Pose(med([p.x for p in poses]), med([p.y for p in poses]),
                math.atan2(sum(math.sin(p.heading) for p in poses),
                           sum(math.cos(p.heading) for p in poses)),
                med([p.length for p in poses]))


class Tracker:
    """Holds the latest decoded frame and a running estimate of the arrow
    length (the demo's unit of distance).

    smooth=k (k > 1) replaces each car's pose and the target with the median
    of its last k sightings, which removes most frame-to-frame jitter from the
    colour tracking at the cost of ~(k-1)/2 frames of extra delay. A car that
    is not seen in the current frame stays None (never invented)."""

    def __init__(self, smooth: int = 1) -> None:
        self.smooth = max(1, smooth)
        self._hist: dict = {}
        self.latest: Optional[Frame] = None
        self.count = 0
        self._lengths: deque[float] = deque(maxlen=60)
        self._listeners = []

    def on_packet(self, raw: bytes, t: Optional[float] = None) -> None:
        frame = decode_arrow_packet(raw, t)
        if frame is None:
            return
        if self.smooth > 1:
            frame = self._smoothed(frame)
        self.latest = frame
        self.count += 1
        self._lengths.extend(r.length for r in frame.robots if r is not None)
        for fn in self._listeners:
            fn(frame)

    def _smoothed(self, frame: Frame) -> Frame:
        k = self.smooth
        robots = []
        for i, r in enumerate(frame.robots):
            h = self._hist.setdefault(i, deque(maxlen=k))
            if r is None:
                robots.append(None)
                continue
            h.append(r)
            robots.append(_smooth(list(h)))
        th = self._hist.setdefault("target", deque(maxlen=k))
        target = None
        if frame.target is not None:
            th.append(frame.target)
            med = lambda v: sorted(v)[len(v) // 2]
            target = (med([p[0] for p in th]), med([p[1] for p in th]))
        return Frame(frame.t, frame.n, target, robots, frame.raw)

    def add_listener(self, fn) -> None:
        self._listeners.append(fn)

    @property
    def arrow_len(self) -> Optional[float]:
        """Median arrow length in view units, or None before any car is seen."""
        if not self._lengths:
            return None
        s = sorted(self._lengths)
        return s[len(s) // 2]

    def age(self, now: Optional[float] = None) -> float:
        if self.latest is None:
            return math.inf
        return (time.monotonic() if now is None else now) - self.latest.t
