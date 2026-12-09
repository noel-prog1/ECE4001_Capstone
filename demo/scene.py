"""
scene.py - decode the ARROW phone page's packets (../arrow/index.html) into
car poses, and keep the latest frame for the controller.

Packet, one shared object (page "Objects: 1 shared Target"):
    [N, targetX, targetY, rear1X, rear1Y .. rearNX, rearNY, front1X, front1Y .. frontNX, frontNY]
Packet, one object per car (page "Objects: 1 per bot", N <= 3):
    [0x80 | N, obj1X, obj1Y .. objNX, objNY, rears.., fronts..]      (1 + 6N bytes)
    0..254 across / down the 4:3 picture, 255 = not seen. Object k is the
    page's "Object k" colour; which car pushes which object is set on the laptop.
The arrow page derives rear_i and front_i from car i's single triangle, so
front_i belongs to car i (laptop_hub.parse_scene drops missing fronts and so
loses that pairing - use decode_arrow_packet instead).

Image frame (what the page reports):
    x to the right, 0 .. 4/3;  y UP, 0 .. 1 (picture bottom = 0)
Floor frame (what the controller uses): the image frame with the camera's
perspective removed by Rectifier, which learns the tilt from the fact that
every arrow has the same real length. Before calibration the two are equal
(correct for a camera looking straight down).
    heading = angle of rear->front, counter-clockwise from +x, radians.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Optional

import numpy as np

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
    img_target: Optional[tuple[float, float]] = None   # target in IMAGE coordinates
    objects: Optional[list] = None      # one-object-per-car packets: object k's centre (or None)
    img_objects: Optional[list] = None  # the same in IMAGE coordinates
    img_goal: Optional[tuple[float, float]] = None


def endpoints(p: Pose) -> tuple[tuple[float, float], tuple[float, float]]:
    """(rear, front) points of a pose's arrow."""
    hx, hy = math.cos(p.heading) * p.length / 2, math.sin(p.heading) * p.length / 2
    return (p.x - hx, p.y - hy), (p.x + hx, p.y + hy)


def pose_from(rear, front) -> Optional[Pose]:
    dx, dy = front[0] - rear[0], front[1] - rear[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return None
    return Pose((rear[0] + front[0]) / 2, (rear[1] + front[1]) / 2, math.atan2(dy, dx), length)


def byte_to_view(xb: int, yb: int) -> Optional[tuple[float, float]]:
    if xb == NO_VALUE or yb == NO_VALUE:
        return None
    return (xb / 254.0 * ASPECT, 1.0 - yb / 254.0)


def view_to_byte(x: float, y: float) -> tuple[int, int]:
    """Inverse of byte_to_view (used by the simulator)."""
    q = lambda v: max(0, min(254, round(v * 254)))
    return q(x / ASPECT), q(1.0 - y)


def encode_live_goal_packet(goal, objects, rears, fronts, per_car: bool) -> bytes:
    """The arrow page's live-goal packet (buildLiveGoalPacket in arrow/index.html),
    built from IMAGE coordinates (or None = not seen); used by the simulator and
    the tests. Every value is 7 bits (0-126 across/down the picture, 127 = not
    seen), packed least significant bit first after the header byte, so goal,
    objects and up to 3-4 cars fit in one 20-byte Bluetooth write."""
    def q(p):
        if p is None:
            return [127, 127]
        return [max(0, min(126, round(p[0] / ASPECT * 126))), max(0, min(126, round((1.0 - p[1]) * 126)))]
    values = [*q(goal)] + [v for pts in (objects, rears, fronts) for p in pts for v in q(p)]
    packed = sum(v << (7 * i) for i, v in enumerate(values))
    head = 0x40 | (0x80 if per_car else 0) | len(rears)
    return bytes([head]) + packed.to_bytes((7 * len(values) + 7) // 8, "little")


def decode_arrow_packet(raw: bytes, t: Optional[float] = None) -> Optional[Frame]:
    if len(raw) < 1:
        return None
    per_car = bool(raw[0] & 0x80)
    live_goal = bool(raw[0] & 0x40)
    n = raw[0] & 0x3F
    if not 1 <= n <= MAX_CARS:
        return None
    if live_goal:
        count = 2 * (1 + (n if per_car else 1) + 2 * n)
        if len(raw) != 1 + (7 * count + 7) // 8:
            return None
        packed = int.from_bytes(raw[1:], "little")
        coords = [(packed >> (7 * i)) & 127 for i in range(count)]
        goal_x, goal_y = coords[:2]
        # Reuse the legacy scene decoding after restoring its coordinate scale.
        scale = lambda v: NO_VALUE if v == 127 else round(v * 254 / 126)
        frame = decode_arrow_packet(bytes([raw[0] & ~0x40, *map(scale, coords[2:])]), t)
        frame.raw = bytes(raw)
        frame.img_goal = byte_to_view(scale(goal_x), scale(goal_y))
        return frame
    m = n if per_car else 1                                   # objects in the packet
    if not 1 <= n <= MAX_CARS or len(raw) < 1 + 2 * m + 4 * n:
        return None
    objects = [byte_to_view(raw[1 + 2 * k], raw[2 + 2 * k]) for k in range(m)]
    base = 1 + 2 * m                                          # first rear
    robots: list[Optional[Pose]] = []
    for i in range(n):
        rear = byte_to_view(raw[base + 2 * i], raw[base + 1 + 2 * i])
        front = byte_to_view(raw[base + 2 * n + 2 * i], raw[base + 1 + 2 * n + 2 * i])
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
    t = time.monotonic() if t is None else t
    if per_car:
        return Frame(t, n, None, robots, bytes(raw), objects=objects)
    return Frame(t, n, objects[0], robots, bytes(raw))


IMAGE_CORNERS = ((0.0, 0.0), (ASPECT, 0.0), (ASPECT, 1.0), (0.0, 1.0))   # anticlockwise
EDGE_NAMES = ("bottom", "right", "top", "left")


def homography(src, dst) -> np.ndarray:
    """3x3 H with dst ~ H @ src, from 4 point pairs."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    h = np.linalg.svd(np.asarray(A, float))[2][-1]
    return (h / h[-1]).reshape(3, 3)


def apply_h(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    u, v, w = H @ (x, y, 1.0)
    return float(u / w), float(v / w)


class Rectifier:
    """Removes the camera's perspective, learned from the arrows themselves.

    Every arrow has the same real length, but a tilted camera makes it look
    shorter where the floor is further away, and shorter or longer depending
    on its direction. Rectifier fits the floor->image relation (a homography,
    up to rotation/scale/shift, which don't matter) that makes all observed
    arrows equally long:
        w = 1 + l1*u + l2*v           (u, v = image point minus image centre)
        floor = centre + s * (k1*u/w + k2*v/w,  v/w)
    (l1, l2) is the horizon line (perspective); (k1, k2) the remaining
    stretch/shear. Identity = (0, 0, 1, 0), i.e. camera looking straight down.
    It needs observations spread over the picture and in several directions;
    a fit is only accepted if it makes the arrow lengths clearly more uniform.
    """
    CX, CY = ASPECT / 2, 0.5
    IDENTITY = (0.0, 0.0, 1.0, 0.0)

    def __init__(self, max_obs: int = 4000) -> None:
        self.theta = self.IDENTITY
        self.scale = 1.0
        self.obs: deque = deque(maxlen=max_obs)    # (rear_x, rear_y, front_x, front_y), image
        self.report: dict = {"accepted": False, "reason": "not calibrated"}
        self._inv: Optional[np.ndarray] = None     # floor -> image, built on demand

    def map(self, x: float, y: float) -> tuple[float, float]:
        l1, l2, k1, k2 = self.theta
        u, v = x - self.CX, y - self.CY
        w = 1.0 + l1 * u + l2 * v
        u, v = u / w, v / w
        return self.CX + self.scale * (k1 * u + k2 * v), self.CY + self.scale * v

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        """Inverse of map(): floor -> image."""
        if self.theta == self.IDENTITY and self.scale == 1.0:
            return x, y
        if self._inv is None:
            self._inv = np.linalg.inv(homography(IMAGE_CORNERS, [self.map(*c) for c in IMAGE_CORNERS]))
        return apply_h(self._inv, x, y)

    @classmethod
    def _lengths(cls, a: np.ndarray, th) -> np.ndarray:
        l1, l2, k1, k2 = th
        out = []
        for xi, yi in ((0, 1), (2, 3)):
            u, v = a[:, xi] - cls.CX, a[:, yi] - cls.CY
            w = 1.0 + l1 * u + l2 * v
            out.append((k1 * u / w + k2 * v / w, v / w))
        return np.hypot(out[1][0] - out[0][0], out[1][1] - out[0][1])

    def add(self, rear, front) -> None:
        self.obs.append((rear[0], rear[1], front[0], front[1]))

    def fit(self, min_obs: int = 120) -> dict:
        from scipy.optimize import least_squares
        rep = {"accepted": False, "observations": len(self.obs)}
        if len(self.obs) < min_obs:
            rep["reason"] = f"not enough data ({len(self.obs)} sightings, need {min_obs})"
            return rep
        a = np.asarray(self.obs, dtype=float)
        mx, my = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2
        ang = np.arctan2(a[:, 3] - a[:, 1], a[:, 2] - a[:, 0])
        axial = abs(np.mean(np.exp(2j * ang)))           # 1 = all one direction
        rep["position_spread"] = round(float(max(np.std(mx), np.std(my))), 3)
        rep["direction_variety"] = round(float(1 - axial), 2)
        cells = {}
        for x, y in zip(mx, my):                         # 3 x 3 grid over the picture
            key = (min(2, max(0, int(x / ASPECT * 3))), min(2, max(0, int(y * 3))))
            cells[key] = cells.get(key, 0) + 1
        rep["picture_cells_covered"] = sum(1 for v in cells.values() if v >= 10)
        if rep["position_spread"] < 0.08 or rep["picture_cells_covered"] < 4:
            rep["reason"] = (f"cars were seen in too small a part of the picture "
                             f"({rep['picture_cells_covered']} of 9 areas)")
            return rep
        free = [0, 1] + ([2, 3] if axial < 0.85 else [])  # stretch needs several directions
        base = np.array(self.IDENTITY)
        reg = 0.02 * math.sqrt(len(a))

        def full(p):
            th = base.copy()
            th[free] = p
            return th

        def resid(p):
            L = self._lengths(a, full(p))
            if np.any(~np.isfinite(L)) or np.any(L <= 0):
                return np.full(len(a) + len(free), 10.0)
            r = np.log(L)
            return np.concatenate([r - np.mean(r), reg * (p - base[free])])

        sol = least_squares(resid, base[free], loss="soft_l1", f_scale=0.05)
        th = full(sol.x)
        corners_w = [1 + th[0] * (x - self.CX) + th[1] * (y - self.CY) for x, y in IMAGE_CORNERS]
        mad = lambda L: float(1.4826 * np.median(np.abs(np.log(L) - np.median(np.log(L)))))
        before, after = mad(self._lengths(a, base)), mad(self._lengths(a, th))
        rep.update(spread_before=round(before, 3), spread_after=round(after, 3))
        if min(corners_w) < 0.2 or not 0.33 < th[2] < 3:
            rep["reason"] = "fit implausible (horizon inside the picture)"
            return rep
        if after > 0.85 * before:
            rep["reason"] = "no clear perspective found (camera may already look straight down)"
            return rep
        self.theta = tuple(float(v) for v in th)
        self._inv = None
        self.scale = float(np.median(self._lengths(a, base)) / np.median(self._lengths(a, th)))
        # apparent size at the top (usually far) edge relative to the bottom edge
        w_at = lambda y: 1 + th[1] * (y - self.CY)
        rep["far_vs_near"] = round(float(w_at(1.0) / w_at(0.0)), 2)
        rep["accepted"] = True
        rep["reason"] = "perspective corrected"
        self.report = rep
        return rep


class ViewBounds:
    """The usable part of the camera picture, for targets given in FLOOR
    coordinates. Margins and learned keep-outs are measured in the PICTURE
    (image units), because what limits tracking - the frame edge, markers
    getting too small to detect - is a property of the picture."""

    def __init__(self, rect: Rectifier, margin: float, insets: list[float]) -> None:
        self.rect, self.margin, self.insets = rect, margin, insets   # insets: bottom, right, top, left

    def edge_distances(self, x: float, y: float) -> list[float]:
        """Picture-space distance from a floor point to each picture edge (+ = inside)."""
        u, v = self.rect.to_image(x, y)
        return [v, ASPECT - u, 1.0 - v, u]

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        u, v = self.rect.to_image(x, y)
        m, ins = self.margin, self.insets
        cu = min(max(u, m + ins[3]), ASPECT - m - ins[1])
        cv = min(max(v, m + ins[0]), 1.0 - m - ins[2])
        if (cu, cv) == (u, v):
            return x, y
        return self.rect.map(cu, cv)


def _smooth(poses: list[Pose]) -> Pose:
    """Median position / length and circular-mean heading of a few poses."""
    med = lambda v: sorted(v)[len(v) // 2]
    return Pose(med([p.x for p in poses]), med([p.y for p in poses]),
                math.atan2(sum(math.sin(p.heading) for p in poses),
                           sum(math.cos(p.heading) for p in poses)),
                med([p.length for p in poses]))


class Tracker:
    """Holds the latest frame (in FLOOR coordinates) and a running estimate of
    the arrow length (the demo's unit of distance).

    smooth=k (k > 1) replaces each car's pose and the target with the median
    of its last k sightings, which removes most frame-to-frame jitter from the
    colour tracking at the cost of ~(k-1)/2 frames of extra delay. A car that
    is not seen in the current frame stays None here; DemoBrain decides how
    long to keep using its last known position.

    The live goal uses the median of the last three detections in image
    coordinates and holds that estimate across missed detections.

    Front/back flips: the page decides which end of a triangle is the front
    from its shape, and gets it wrong now and then (bent or untapered markers,
    oblique views). A car cannot turn 180 degrees between two frames, so a
    heading that jumps by more than FLIP_DEG between close sightings is turned
    back round. If most recent sightings needed that, the reference itself was
    the wrong way round and is reset. flip_rate(i) reports how often it happens."""

    FLIP_GAP = 0.25             # s: only compare sightings this close together
    FLIP_DEG = 120.0

    def __init__(self, smooth: int = 1, rectifier: Optional[Rectifier] = None) -> None:
        self.smooth = max(1, smooth)
        self.rect = rectifier or Rectifier()
        self._hist: dict = {}
        self._goal_history: deque[tuple[float, float]] = deque(maxlen=3)
        self._last_h: dict = {}                     # car -> (image heading, t)
        self._flips: dict = {}                      # car -> recent "was flipped" flags
        self.latest: Optional[Frame] = None
        self.count = 0
        self._lengths: deque[float] = deque(maxlen=60)
        self._img_lengths: deque[float] = deque(maxlen=200)
        self._listeners = []

    @property
    def img_arrow_len(self) -> Optional[float]:
        """Median arrow length in the PICTURE (image units)."""
        if not self._img_lengths:
            return None
        s = sorted(self._img_lengths)
        return s[len(s) // 2]

    def to_floor(self, pt):
        return None if pt is None else self.rect.map(*pt)

    def view_polygon(self) -> list[tuple[float, float]]:
        """The camera's picture outline in floor coordinates (anticlockwise)."""
        return [self.rect.map(x, y) for x, y in IMAGE_CORNERS]

    def recalibrate(self) -> dict:
        """Fit the perspective from all arrows seen so far."""
        rep = self.rect.fit()
        if rep.get("accepted"):
            self._hist.clear()
            self._lengths.clear()
        return rep

    def on_packet(self, raw: bytes, t: Optional[float] = None) -> None:
        img = decode_arrow_packet(raw, t)
        if img is None:
            return
        robots = []
        for i, r in enumerate(img.robots):
            if r is None:
                robots.append(None)
                continue
            r = self._unflip(i, r, img.t)
            rear, front = endpoints(r)
            self.rect.add(rear, front)
            self._img_lengths.append(r.length)
            robots.append(pose_from(self.rect.map(*rear), self.rect.map(*front)))
        frame = Frame(img.t, img.n, self.to_floor(img.target), robots, img.raw, img.target)
        if img.objects is not None:
            frame.objects = [self.to_floor(o) for o in img.objects]
            frame.img_objects = list(img.objects)
        if self.smooth > 1:
            frame = self._smoothed(frame)
        if img.img_goal is not None:
            self._goal_history.append(img.img_goal)
        if len(self._goal_history) == 3:
            frame.img_goal = (median(x for x, _ in self._goal_history),
                              median(y for _, y in self._goal_history))
        elif self._goal_history:
            frame.img_goal = self._goal_history[0]
        self.latest = frame
        self.count += 1
        self._lengths.extend(r.length for r in frame.robots if r is not None)
        for fn in self._listeners:
            fn(frame)

    def _unflip(self, i: int, r: Pose, t: float) -> Pose:
        last = self._last_h.get(i)
        flipped = False
        out = r
        if last is not None and t - last[1] <= self.FLIP_GAP:
            d = (r.heading - last[0] + math.pi) % (2 * math.pi) - math.pi
            if abs(d) > math.radians(self.FLIP_DEG):
                h = (r.heading + 2 * math.pi) % (2 * math.pi) - math.pi
                out = Pose(r.x, r.y, h, r.length)
                flipped = True
        flags = self._flips.setdefault(i, deque(maxlen=80))
        flags.append(flipped)
        recent = list(flags)[-12:]
        if len(recent) == 12 and sum(recent) >= 9:      # the reference was the wrong way round
            out = r
            flags.clear()
        self._last_h[i] = (out.heading, t)
        return out

    def flip_rate(self, i: int) -> float:
        """Fraction of recent sightings of car i whose front/back had to be corrected."""
        f = self._flips.get(i)
        return sum(f) / len(f) if f else 0.0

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
        target = self._smooth_point("target", frame.target)
        objects = (None if frame.objects is None else
                   [self._smooth_point(("object", j), o) for j, o in enumerate(frame.objects)])
        return Frame(frame.t, frame.n, target, robots, frame.raw, frame.img_target,
                     objects, frame.img_objects)

    def _smooth_point(self, key, pt):
        """Median of the point's last `smooth` sightings (None while not seen)."""
        h = self._hist.setdefault(key, deque(maxlen=self.smooth))
        if pt is None:
            return None
        h.append(pt)
        med = lambda v: sorted(v)[len(v) // 2]
        return (med([q[0] for q in h]), med([q[1] for q in h]))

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
