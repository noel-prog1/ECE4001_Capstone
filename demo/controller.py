"""
controller.py - cooperative pushing of ONE object to a goal by ANY number of
Cutebots (1..4), using the 7 discrete actions the firmware understands.

Every car runs the same three-step plan:
  approach  drive to a staging point behind the object (going round the
            object if it is in the way);
  align     turn on the spot to face the goal;
  push      drive into the object, steering at a point just beyond it on the
            goal side, so the object is kept in front of the car.
With several cars they line up side by side behind the object ("lanes"),
ordered by where they are when they first see the object, so paths don't cross.

All distances are in CAR LENGTHS (CL): 1 CL = the arrow length the camera
measures, so the controller works at any camera height. Sizes in PushParams
are set from centimetres in the notebook.

The trained RL policy (camera_host.CameraHost) is not used here: it needs
exactly 3 cars and 3 objects, while the arrow page reports 1..4 cars and one
target. DemoBrain.decide() is the single place to swap it in later.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

from scene import Frame, Pose

STOP, FWD, ROT_L, ROT_R, FWD_L, FWD_R, REV = range(7)
FLIP = {ROT_L: ROT_R, ROT_R: ROT_L, FWD_L: FWD_R, FWD_R: FWD_L}
Point = tuple[float, float]


@dataclass
class PushParams:
    # sizes, in car lengths (1 CL = measured arrow length)
    car_length: float = 1.0
    car_width: float = 1.0
    object_depth: float = 1.3       # front-to-back size of the object
    object_width: float = 1.3
    # behaviour
    goal_tol: float = 0.7           # done when the object centre is this close to the goal
    stage: float = 1.2              # staging point this far behind the pushing position
    arrive_tol: float = 0.4         # "at the staging point"
    avoid: float = 0.45             # extra clearance kept round the object while going round it
    align_deg: float = 20.0         # facing the goal within this -> start pushing
    rotate_deg: float = 50.0        # heading error above this -> rotate on the spot
    arc_deg: float = 15.0           # above this -> arc turn, below -> straight
    push_arc_deg: float = 10.0      # same, while pushing
    push_abort_deg: float = 70.0    # pushing but object this far off-heading -> re-approach
    lost_contact: float = 1.3       # pushing car this far from its pushing position -> re-approach
    yield_dist: float = 1.2         # stop if another car is this close ahead
    view: tuple = (0.0, 0.0, 4 / 3, 1.0)   # camera view (x0, y0, x1, y1), view units
    edge_margin: float = 0.8        # keep approach targets this far inside the view (CL)
    # motion + delays, used to predict where each car is NOW from the commands
    # sent since the camera frame was taken (without this, cars overshoot turns)
    turn_rate: float = 3.0          # rad/s while rotating or arcing (car check measures it)
    speed: float = 2.2              # car lengths per second going forward (car check measures it)
    cam_latency: float = 0.10       # s from camera exposure to the packet reaching the laptop
    cmd_latency: float = 0.03       # s from sending a command to the car acting on it
    # set by the car check
    turn_flip: bool = False         # rotate-left actually turns clockwise
    heading_offset: dict = field(default_factory=dict)   # car -> radians (arrow mounted backwards = pi)

    @classmethod
    def from_cm(cls, arrow_cm: float, car_length_cm: float, car_width_cm: float,
                object_depth_cm: float, object_width_cm: float, **kw) -> "PushParams":
        cl = lambda cm: cm / arrow_cm
        return cls(car_length=cl(car_length_cm), car_width=cl(car_width_cm),
                   object_depth=cl(object_depth_cm), object_width=cl(object_width_cm), **kw)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def drive_to(x: float, y: float, heading: float, tx: float, ty: float,
             rotate_deg: float, arc_deg: float) -> int:
    """Discrete action that moves a car at (x, y, heading) toward (tx, ty)."""
    e = wrap(math.atan2(ty - y, tx - x) - heading)
    if abs(e) > math.radians(rotate_deg):
        return ROT_L if e > 0 else ROT_R
    if abs(e) > math.radians(arc_deg):
        return FWD_L if e > 0 else FWD_R
    return FWD


def _seg_closest(a: Point, b: Point, c: Point) -> float:
    """Distance from c to segment ab."""
    ax, ay = a
    vx, vy = b[0] - ax, b[1] - ay
    vv = vx * vx + vy * vy
    t = 0.0 if vv == 0 else max(0.0, min(1.0, ((c[0] - ax) * vx + (c[1] - ay) * vy) / vv))
    return math.hypot(ax + t * vx - c[0], ay + t * vy - c[1])


class PushController:
    def __init__(self, n_cars: int, params: PushParams) -> None:
        self.n = n_cars
        self.p = params
        self.reset()

    def reset(self) -> None:
        self.mode = ["approach"] * self.n
        self.slots: dict[int, float] = {}
        self._active: Optional[frozenset] = None
        self._hist = [deque(maxlen=16) for _ in range(self.n)]   # (t_effective, action)

    def _predict(self, i: int, x: float, y: float, h: float, t_from: float, t_to: float,
                 L: float) -> tuple[float, float, float]:
        """Dead-reckon car i from its measured pose at t_from to t_to using the
        commands it was sent (logical actions, before any turn_flip)."""
        hist = list(self._hist[i])
        for k, (ts, a) in enumerate(hist):
            te = hist[k + 1][0] if k + 1 < len(hist) else math.inf
            lo, hi = max(ts, t_from), min(te, t_to)
            if hi <= lo:
                continue
            dt = hi - lo
            steer = 1 if a in (ROT_L, FWD_L) else -1 if a in (ROT_R, FWD_R) else 0
            v = 1.0 if a in (FWD, FWD_L, FWD_R) else -0.65 if a == REV else 0.0
            h += steer * self.p.turn_rate * dt
            x += v * self.p.speed * L * dt * math.cos(h)
            y += v * self.p.speed * L * dt * math.sin(h)
        return x, y, wrap(h)

    # ------------------------------------------------------------------
    def step(self, robots: Sequence[Optional[Pose]], obj: Optional[Point], goal: Point,
             unit: Optional[float], now: Optional[float] = None,
             frame_t: Optional[float] = None) -> tuple[list[Optional[int]], dict]:
        """robots[i] = Pose or None (not seen); obj = object centre; unit = 1 CL
        in view units. With `now` and `frame_t` (packet arrival time) each car's
        pose is predicted forward to when the new command takes effect.
        Returns (actions, info); action None = stop ('x')."""
        actions, info = self._step(robots, obj, goal, unit, now, frame_t)
        if now is not None:
            for i, a in enumerate(actions):
                self._hist[i].append((now + self.p.cmd_latency, info["logical"][i]))
        return actions, info

    def _step(self, robots, obj, goal, unit, now, frame_t):
        p, n = self.p, self.n
        robots = list(robots[:n]) + [None] * (n - len(robots))
        actions: list[Optional[int]] = [None] * n
        info = {"modes": list(self.mode), "targets": [None] * n, "done": False,
                "status": "", "lanes": dict(self.slots), "logical": [STOP] * n}
        if obj is None:
            info["status"] = "Object not detected"
            return actions, info
        if not unit:
            info["status"] = "No car detected"
            return actions, info
        L = unit
        ox, oy = obj
        gx, gy = goal
        dist = math.hypot(gx - ox, gy - oy)
        info["object_to_goal_cl"] = dist / L
        if dist < p.goal_tol * L:
            info["done"] = True
            info["status"] = "Object at goal"
            return [STOP if r is not None else None for r in robots], info
        dx, dy = (gx - ox) / dist, (gy - oy) / dist          # push direction
        px, py = -dy, dx                                     # its left-hand normal
        goal_dir = math.atan2(dy, dx)

        active = frozenset(i for i, r in enumerate(robots) if r is not None)
        if active != self._active:                           # (re)assign lanes
            order = sorted(active, key=lambda i: (robots[i].x - ox) * px + (robots[i].y - oy) * py)
            spacing = p.car_width * 1.15
            m = len(order)
            self.slots = {i: (k - (m - 1) / 2) * spacing for k, i in enumerate(order)}
            self._active = active
        info["lanes"] = dict(self.slots)

        push_back = p.object_depth / 2 + p.car_length / 2 + 0.05   # object centre -> pushing car centre
        obj_r = 0.5 * math.hypot(p.object_depth, p.object_width)
        clear = (obj_r + p.car_length / 2 + p.avoid) * L

        for i, r in enumerate(robots):
            if r is None:
                self.mode[i] = "approach"                    # unseen: stop, start over when seen
                continue
            off = self.slots.get(i, 0.0) * L
            hd = r.heading + p.heading_offset.get(i, 0.0)
            if now is not None and frame_t is not None:
                rx, ry, hd = self._predict(i, r.x, r.y, hd, frame_t - p.cam_latency,
                                           now + p.cmd_latency, L)
                r = Pose(rx, ry, hd, r.length)
            cx, cy = ox - dx * push_back * L + px * off, oy - dy * push_back * L + py * off
            sx, sy = cx - dx * p.stage * L, cy - dy * p.stage * L
            d_contact = math.hypot(r.x - cx, r.y - cy)
            d_stage = math.hypot(r.x - sx, r.y - sy)

            mode = self.mode[i]
            if mode == "push" and (d_contact > p.lost_contact * L or
                                   abs(wrap(math.atan2(oy - r.y, ox - r.x) - hd)) >
                                   math.radians(p.push_abort_deg)):
                mode = "approach"
            if mode == "approach" and d_stage < p.arrive_tol * L:
                mode = "align"
            if mode == "align":
                if d_stage > 2 * p.arrive_tol * L:
                    mode = "approach"
                elif abs(wrap(goal_dir - hd)) < math.radians(p.align_deg):
                    mode = "push"

            m = p.edge_margin * L
            x0, y0, x1, y1 = p.view
            csx, csy = min(max(sx, x0 + m), x1 - m), min(max(sy, y0 + m), y1 - m)
            if (csx, csy) != (sx, sy):                       # stay where the camera can see
                info["warning"] = ("Object too close to the edge of the camera view; "
                                   "staging point limited to the visible area")
                sx, sy = csx, csy
                d_stage = math.hypot(r.x - sx, r.y - sy)
                if self.mode[i] == "approach" and d_stage < p.arrive_tol * L:
                    mode = "align"
            if mode == "approach":
                tx, ty = self._waypoint(r, (sx, sy), (ox, oy), clear, L)
                tx, ty = min(max(tx, x0 + m), x1 - m), min(max(ty, y0 + m), y1 - m)
                a = drive_to(r.x, r.y, hd, tx, ty, p.rotate_deg, p.arc_deg)
            elif mode == "align":
                tx, ty = sx, sy
                a = ROT_L if wrap(goal_dir - hd) > 0 else ROT_R
            else:                                            # push: aim just past the object
                tx, ty = ox + dx * 1.5 * L + px * off, oy + dy * 1.5 * L + py * off
                a = drive_to(r.x, r.y, hd, tx, ty, 180.0, p.push_arc_deg)

            a = self._give_way(i, r, hd, robots, a, L)
            info["logical"][i] = a
            if p.turn_flip:
                a = FLIP.get(a, a)
            actions[i] = a
            self.mode[i] = mode
            info["targets"][i] = (tx, ty)
        info["modes"] = list(self.mode)
        info["status"] = f"Object {dist / L:.1f} car lengths from goal"
        return actions, info

    # ------------------------------------------------------------------
    def _waypoint(self, r: Pose, stage: Point, o: Point, clear: float, L: float) -> Point:
        """Go straight to the staging point unless the object is in the way;
        otherwise orbit the object (radius just outside `clear`), always aiming
        50 degrees further round toward the staging point, so progress is
        guaranteed and the target is never on top of the car."""
        here = (r.x, r.y)
        d_obj = math.hypot(r.x - o[0], r.y - o[1])
        seg = _seg_closest(here, stage, o)
        if seg >= clear or seg >= d_obj - 0.05 * L:          # clear, or heading away from it
            return stage
        th_car = math.atan2(r.y - o[1], r.x - o[0])
        turn = wrap(math.atan2(stage[1] - o[1], stage[0] - o[0]) - th_car)
        step = math.copysign(min(abs(turn), math.radians(50)), turn)
        wide = clear * 1.15
        return (o[0] + wide * math.cos(th_car + step), o[1] + wide * math.sin(th_car + step))

    def _give_way(self, i: int, r: Pose, hd: float, robots, a: int, L: float) -> int:
        """Stop if another car is close ahead; in a face-off the higher-numbered
        car backs up so the lower-numbered one can pass."""
        if a not in (FWD, FWD_L, FWD_R):
            return a

        def ahead(src: Pose, src_hd: float, dst: Pose) -> bool:
            v = (dst.x - src.x, dst.y - src.y)
            return (math.hypot(*v) < self.p.yield_dist * L and
                    abs(wrap(math.atan2(v[1], v[0]) - src_hd)) < math.radians(40))

        for j, o in enumerate(robots):
            if j == i or o is None or not ahead(r, hd, o):
                continue
            o_hd = o.heading + self.p.heading_offset.get(j, 0.0)
            if ahead(o, o_hd, r):                            # face-off
                return REV if i > j else STOP
            return STOP
        return a


class DemoBrain:
    """Freshness checks + controller + 'held at the goal' detection.
    Shared by the live runner and the fast simulator."""

    def __init__(self, n_cars: int, params: PushParams, goal: Point,
                 max_age: float = 0.4, done_hold: float = 1.0) -> None:
        self.n = n_cars
        self.goal = goal
        self.max_age = max_age
        self.done_hold = done_hold
        self.ctrl = PushController(n_cars, params)
        self._done_since: Optional[float] = None

    def decide(self, frame: Optional[Frame], unit: Optional[float], now: float):
        if frame is None or now - frame.t > self.max_age:
            self.ctrl.reset()
            self._done_since = None
            return [None] * self.n, {"status": "Camera data missing or stale; cars stopped",
                                     "done": False, "finished": False,
                                     "modes": ["-"] * self.n, "targets": [None] * self.n}
        actions, info = self.ctrl.step(frame.robots, frame.target, self.goal, unit,
                                       now=now, frame_t=frame.t)
        if info["done"]:
            self._done_since = self._done_since if self._done_since is not None else now
        else:
            self._done_since = None
        info["finished"] = self._done_since is not None and now - self._done_since >= self.done_hold
        return actions, info
