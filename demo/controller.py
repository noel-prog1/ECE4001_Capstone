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

from scene import ASPECT, EDGE_NAMES, IMAGE_CORNERS, Pose, Rectifier, ViewBounds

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
    min_gap: float = 1.1            # car centres kept this many car sizes apart
    edge_margin: float = 0.8        # keep approach targets this far inside the camera view (CL)
    # losing sight of things (glare, shadows, behind the object, out of frame)
    stop_on_lost_robot: bool = False  # stop every car while a car's marker has been missing > lost_grace s
    lost_grace: float = 0.8         # (shorter flicker is ridden out on the last-seen position, as `coast`)
    max_spin_s: float = 0.0         # end the run if a car turns on the spot this long without a break (0 = off)
    goal_hold: float = 3.0          # live goal: keep using the goal dot's last-seen position this long
                                    # while it is hidden (e.g. by a passing car or object)
    coast: float = 0.8              # s to keep driving on a car's last-seen (predicted) position
                                    # (less for fast cars: at most about 2 car lengths blind)
    object_hold: float = 3.0        # s to keep using the object's last-seen position
    recover: float = 25.0           # then: s of search moves (undo last move, turn, back up, ...)
    edge_learn: float = 1.2         # lost this close to the picture edge (CL) -> keep away from there
    # motion + delays, used to predict where each car is NOW from the commands
    # sent since the camera frame was taken (without this, cars overshoot turns)
    turn_rate: float = 3.0          # rad/s while rotating or arcing (car check measures it)
    speed: float = 2.2              # car lengths per second going forward (car check measures it)
    cam_latency: float = 0.10       # s from camera exposure to the packet reaching the laptop
    cmd_latency: float = 0.03       # s from sending a command to the car acting on it
    # set by the car check
    turn_flip: bool = False         # rotate-left actually turns clockwise
    heading_offset: dict = field(default_factory=dict)   # car -> radians (arrow mounted backwards = pi)
    # car sensors (used only when DemoBrain is given a sensors.CarSensors)
    arrow_cm: float = 0.0           # marker length in cm, to convert ultrasonic readings (0 = unknown)
    sonar_agree_cm: float = 8.0     # trust a reading within this (or 35%) of where the object should be
    return_max: float = 6.0         # s a lost car may drive back toward the middle of the view

    @classmethod
    def from_cm(cls, arrow_cm: float, car_length_cm: float, car_width_cm: float,
                object_depth_cm: float, object_width_cm: float, **kw) -> "PushParams":
        cl = lambda cm: cm / arrow_cm
        return cls(car_length=cl(car_length_cm), car_width=cl(car_width_cm),
                   object_depth=cl(object_depth_cm), object_width=cl(object_width_cm),
                   arrow_cm=arrow_cm, **kw)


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

        self.bounds: Optional[ViewBounds] = None             # usable picture area (set by DemoBrain)

    def reset(self) -> None:
        self.mode = ["approach"] * self.n
        self.slots: dict[int, float] = {}
        self.spots: Optional[list] = None            # per-car mode: each object's place in the goal (angles)
        self._pred: list[Optional[Pose]] = [None] * self.n
        self._hist = [deque(maxlen=24) for _ in range(self.n)]   # (t_effective, logical action)

    def note_stopped(self, now: float) -> None:
        """Every car was stopped outside the plan (a marker hidden for a
        moment): remember it for dead reckoning, but keep each car's phase,
        lane and place at the goal, so the run carries on where it was."""
        for h in self._hist:
            if not h or h[-1][1] != STOP:
                h.append((now + self.p.cmd_latency, STOP))

    def last_logical(self, i: int) -> Optional[int]:
        return self._hist[i][-1][1] if self._hist[i] else None

    def action_at(self, i: int, t: float) -> int:
        """Logical action car i was carrying out at time t."""
        a = STOP
        for ts, act in self._hist[i]:
            if ts > t:
                break
            a = act
        return a

    def moving_at(self, i: int, t: float) -> bool:
        return self.action_at(i, t) != STOP

    def turning_between(self, i: int, t0: float, t1: float) -> bool:
        """Car i was turning (or arcing) at some point between t0 and t1."""
        turns = (ROT_L, ROT_R, FWD_L, FWD_R)
        hist = list(self._hist[i])
        for k, (ts, a) in enumerate(hist):
            te = hist[k + 1][0] if k + 1 < len(hist) else math.inf
            if a in turns and ts < t1 and te > t0:
                return True
        return False

    def only_action(self, i: int, t0: float, t1: float) -> Optional[int]:
        """The one action car i carried out from t0 to t1, or None if it changed."""
        hist = list(self._hist[i])
        if not hist or hist[0][0] > t0:
            return None
        found = None
        for k, (ts, a) in enumerate(hist):
            te = hist[k + 1][0] if k + 1 < len(hist) else math.inf
            if ts < t1 and te > t0:
                if found is None:
                    found = a
                elif a != found:
                    return None
        return found

    def clamp(self, x: float, y: float, L: float) -> Point:
        """Keep a target inside the usable picture area."""
        b = self.bounds or ViewBounds(Rectifier(), self.p.edge_margin * L, [0.0] * 4)
        return b.clamp(x, y)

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
             unit: Optional[float], now: Optional[float] = None, obs_t=None,
             override: Optional[dict] = None, heading_fix: Optional[dict] = None,
             obstacles: Optional[dict] = None,
             car_objects: Optional[list] = None) -> tuple[list[Optional[int]], dict]:
        """robots[i] = Pose or None (not seen); obj = object centre; unit = 1 CL
        in floor units. obs_t = when each pose was observed (one time for all,
        or a list per car); with `now` each car's pose is predicted forward to
        when the new command takes effect. override = {car: logical action}
        replaces the plan for those cars (used for recovery). heading_fix =
        {car: (heading, time measured)} from another source (the compass), used
        instead of the camera's heading for those cars. car_objects = [object
        centre or None per car]: each car pushes its own object to the shared
        goal (obj is then ignored). obstacles = {car: Pose}:
        best guesses for cars the camera cannot see, kept clear of (and their own
        moves checked). Every move, planned or overridden, is checked so that no
        car drives into another (_separate).
        Returns (actions, info); action None = stop ('x')."""
        if obs_t is not None and not isinstance(obs_t, (list, tuple)):
            obs_t = [obs_t] * self.n
        actions, info = self._step(robots, obj, goal, unit, now, obs_t, heading_fix or {}, car_objects)
        logical = [info["logical"][i] if actions[i] is not None else None for i in range(self.n)]
        for i, a in (override or {}).items():
            logical[i] = a
        info["yielding"] = []
        if unit:
            logical, info["yielding"] = self._separate(logical, unit, obstacles or {})
        actions = [None if a is None else (FLIP.get(a, a) if self.p.turn_flip else a) for a in logical]
        info["logical"] = [STOP if a is None else a for a in logical]
        if now is not None:
            for i in range(self.n):
                self._hist[i].append((now + self.p.cmd_latency,
                                      info["logical"][i] if actions[i] is not None else STOP))
        return actions, info

    def _step(self, robots, obj, goal, unit, now, obs_t, heading_fix, car_objects=None):
        p, n = self.p, self.n
        robots = list(robots[:n]) + [None] * (n - len(robots))
        actions: list[Optional[int]] = [None] * n
        info = {"modes": list(self.mode), "targets": [None] * n, "done": False,
                "status": "", "lanes": dict(self.slots), "logical": [STOP] * n}
        per_car = car_objects is not None
        objs = (list(car_objects) + [None] * n)[:n] if per_car else [obj] * n   # what each car pushes
        if all(o is None for o in objs):
            info["status"] = "Objects not detected" if per_car else "Object not detected"
            return actions, info
        if not unit:
            info["status"] = "No car detected"
            return actions, info
        L = unit

        # every car's pose predicted to when the new command takes effect
        self._pred = [None] * n
        for i, r in enumerate(robots):
            if r is None:
                continue
            hd = r.heading + p.heading_offset.get(i, 0.0)
            if now is not None and obs_t is not None and obs_t[i] is not None:
                rx, ry, hd = self._predict(i, r.x, r.y, hd, obs_t[i] - p.cam_latency, now + p.cmd_latency, L)
                if i in heading_fix:
                    _, _, hd = self._predict(i, 0.0, 0.0, heading_fix[i][0], heading_fix[i][1],
                                             now + p.cmd_latency, L)
                self._pred[i] = Pose(rx, ry, hd, r.length)
            else:
                self._pred[i] = Pose(r.x, r.y, hd, r.length)

        # where each object should end up, and whether it is there
        dests = self._destinations(objs, goal, L) if per_car else [goal] * n
        dist = [None if o is None else math.hypot(d[0] - o[0], d[1] - o[1]) for o, d in zip(objs, dests)]
        at_goal = [d is not None and d < p.goal_tol * L for d in dist]
        info["object_to_goal_cl"] = [None if d is None else round(d / L, 2) for d in dist] if per_car \
            else dist[0] / L
        if (at_goal[0] if not per_car else all(at_goal)):
            info["done"] = True
            info["status"] = "Objects at goal" if per_car else "Object at goal"
            return [STOP if r is not None else None for r in robots], info

        # Shared object: lanes side by side behind it, one per car. A car keeps
        # its lane for the whole run, also while it is out of sight, so cars
        # never swap sides; lanes are re-ordered only when a new car appears.
        gap = p.min_gap * max(p.car_length, p.car_width)
        spacing = max(p.car_width * 1.15, gap * 1.05)
        if not per_car:
            ox, oy = obj
            d0 = max(dist[0], 1e-9)
            px, py = -(goal[1] - oy) / d0, (goal[0] - ox) / d0
            new = [i for i in range(n) if self._pred[i] is not None and i not in self.slots]
            if new:
                lat = lambda i: ((self._pred[i].x - ox) * px + (self._pred[i].y - oy) * py
                                 if self._pred[i] is not None else self.slots[i] * L)
                order = sorted(list(self.slots) + new, key=lat)
                self.slots = {i: (j - (len(order) - 1) / 2) * spacing for j, i in enumerate(order)}
        info["lanes"] = dict(self.slots)

        push_back = p.object_depth / 2 + p.car_length / 2 + 0.05   # object centre -> pushing car centre
        obj_r = 0.5 * math.hypot(p.object_depth, p.object_width)
        clear = (obj_r + p.car_length / 2 + p.avoid) * L
        all_objects = [o for o in dict.fromkeys(o for o in objs if o is not None)]

        for i in range(n):
            r = self._pred[i]
            if r is None:
                self.mode[i] = "approach"                    # unseen: stop, start over when seen
                continue
            hd = r.heading
            o = objs[i]
            if o is None:                                    # its object is not seen: wait
                info["logical"][i] = actions[i] = STOP
                continue
            ox, oy = o
            if per_car and at_goal[i]:                       # delivered: back off it, then wait
                touching = math.hypot(r.x - ox, r.y - oy) < (push_back + 0.4) * L
                a = REV if touching else STOP
                info["logical"][i] = actions[i] = a
                self.mode[i] = "done"
                info["targets"][i] = None
                continue
            gx, gy = dests[i]
            dd = max(dist[i], 1e-9)
            dx, dy = (gx - ox) / dd, (gy - oy) / dd          # push direction
            px, py = -dy, dx                                 # its left-hand normal
            goal_dir = math.atan2(dy, dx)
            off = 0.0 if per_car else self.slots.get(i, 0.0) * L
            cx, cy = ox - dx * push_back * L + px * off, oy - dy * push_back * L + py * off
            sx, sy = self._staging(cx, cy, dx, dy, L, info)
            d_contact = math.hypot(r.x - cx, r.y - cy)
            d_stage = math.hypot(r.x - sx, r.y - sy)

            mode = self.mode[i] if self.mode[i] != "done" else "approach"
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

            if mode == "approach":
                tx, ty = self._waypoint_any(r, (sx, sy), o, all_objects, clear, L)
                tx, ty = self.clamp(tx, ty, L)
                a = drive_to(r.x, r.y, hd, tx, ty, p.rotate_deg, p.arc_deg)
            elif mode == "align":
                tx, ty = sx, sy
                a = ROT_L if wrap(goal_dir - hd) > 0 else ROT_R
            else:                                            # push: aim just past the object
                tx, ty = ox + dx * 1.5 * L + px * off, oy + dy * 1.5 * L + py * off
                a = drive_to(r.x, r.y, hd, tx, ty, 180.0, p.push_arc_deg)

            info["logical"][i] = a
            actions[i] = a
            self.mode[i] = mode
            info["targets"][i] = (tx, ty)
        info["modes"] = list(self.mode)
        if per_car:
            info["status"] = "Objects " + ", ".join(
                "-" if d is None else ("at goal" if g else f"{d / L:.1f}") for d, g in zip(dist, at_goal)) \
                + " car lengths from goal"
        else:
            info["status"] = f"Object {dist[0] / L:.1f} car lengths from goal"
        return actions, info

    def _destinations(self, objs, goal, L: float) -> list:
        """Per-car mode: each object's place in the goal. With several objects
        they are spread evenly round a small circle (centres about 1.1 object
        widths apart), keeping the order in which they lie round the goal when
        first all seen, so each arrives from its own side."""
        m = len(objs)
        if m <= 1:
            return [goal] * m
        if self.spots is None:
            if any(o is None for o in objs):
                return [goal] * m
            ang = [math.atan2(o[1] - goal[1], o[0] - goal[0]) for o in objs]
            order = sorted(range(m), key=lambda k: ang[k])
            step = 2 * math.pi / m
            rot = math.atan2(sum(math.sin(ang[k] - j * step) for j, k in enumerate(order)),
                             sum(math.cos(ang[k] - j * step) for j, k in enumerate(order)))
            self.spots = [0.0] * m
            for j, k in enumerate(order):
                self.spots[k] = rot + j * step
        rad = 0.55 * self.p.object_width * L / math.sin(math.pi / m)   # neighbours 1.1 widths apart
        return [(goal[0] + rad * math.cos(a), goal[1] + rad * math.sin(a)) for a in self.spots]

    def _waypoint_any(self, r: Pose, stage: Point, own: Point, objects, clear: float, L: float) -> Point:
        """Like _waypoint, but goes round whichever object (its own or another
        car's) is nearest in the way."""
        blocking = [o for o in objects if self._waypoint(r, stage, o, clear, L) != stage]
        if not blocking:
            return stage
        o = min(blocking, key=lambda q: math.hypot(r.x - q[0], r.y - q[1]))
        return self._waypoint(r, stage, o, clear, L)

    def _staging(self, cx: float, cy: float, dx: float, dy: float, L: float, info: dict) -> Point:
        """Staging point on the push line behind the pushing position (cx, cy):
        the full run-up if the camera can see it, otherwise the longest run-up
        that it can; only if even the pushing position is out of view is the
        point moved sideways (and pushing from there is unlikely to work)."""
        for f in (1.0, 0.75, 0.5, 0.3, 0.15, 0.0):
            sx, sy = cx - dx * self.p.stage * f * L, cy - dy * self.p.stage * f * L
            if self.clamp(sx, sy, L) == (sx, sy):
                if f < 1.0:
                    info["warning"] = "Object near the edge of the camera view; shorter run-up"
                return sx, sy
        info["warning"] = "Object too close to the edge of the camera view; cars cannot get behind it"
        return self.clamp(cx - dx * self.p.stage * L, cy - dy * self.p.stage * L, L)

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

    def _separate(self, logical: list, L: float, obstacles: dict) -> tuple[list, list]:
        """Keep the cars apart. A move (forward, arc or reverse) that would bring
        a car within min_gap car sizes of another car, and closer than it is
        now, is replaced: an arc away from it if that is clear, otherwise a turn
        away on the spot (turning on the spot is always allowed). A car held
        up by a car of lower priority (pushing beats approaching, then the
        lower number) makes that car back away, if it safely can.
        Returns (actions, cars that had to yield)."""
        p = self.p
        poses = {i: q for i, q in enumerate(self._pred) if q is not None}
        for i, q in obstacles.items():
            poses.setdefault(i, q)
        min_gap = p.min_gap * max(p.car_length, p.car_width) * L
        reach = p.speed * L * 0.4                            # how far a car gets before we see it again
        bend = 0.5 * p.turn_rate * 0.4                       # mean heading change of an arc over that time

        def conflicts(i: int, a) -> list:
            if i not in poses or a not in (FWD, FWD_L, FWD_R, REV):
                return []
            x0, y0 = poses[i].x, poses[i].y
            h = poses[i].heading + (bend if a == FWD_L else -bend if a == FWD_R else 0.0)
            v = -0.65 if a == REV else 1.0
            x1, y1 = x0 + v * reach * math.cos(h), y0 + v * reach * math.sin(h)
            out = []
            for j, q in poses.items():
                if j == i:
                    continue
                d0 = math.hypot(x0 - q.x, y0 - q.y)
                d1 = _seg_closest((x0, y0), (x1, y1), (q.x, q.y))
                if d1 < min_gap and d1 < d0 - 1e-9:
                    out.append(j)
            return out

        prio = lambda i: (self.mode[i] == "push", -i)
        out, yielding, make_way = list(logical), [], set()
        for i, a in enumerate(logical):
            blockers = conflicts(i, a)
            if not blockers:
                continue
            yielding.append(i)
            make_way.update(j for j in blockers if self._pred[j] is not None and prio(j) < prio(i))
            out[i] = STOP
            if a in (FWD, FWD_L, FWD_R) and i in poses:      # steer round it: arc, else turn away
                q = poses[blockers[0]]
                side = wrap(math.atan2(q.y - poses[i].y, q.x - poses[i].x) - poses[i].heading)
                away_arc, away_rot = (FWD_R, ROT_R) if side > 0 else (FWD_L, ROT_L)
                out[i] = away_arc if not conflicts(i, away_arc) else away_rot
        for j in make_way:                                   # a lower-priority car in the way backs off
            if out[j] in (STOP, ROT_L, ROT_R) and not conflicts(j, REV):
                out[j] = REV
        return out, yielding


class SpinWatch:
    """Notices a car that keeps turning on the spot (PushParams.max_spin_s,
    0 = off): usually a marker read the wrong way round, or a car the camera
    has lost. Used by the hardware runner and the simulator alike."""

    def __init__(self, n_cars: int, limit_s: float) -> None:
        self.limit = limit_s
        self.since: list = [None] * n_cars

    def update(self, actions, now: float) -> Optional[int]:
        """Feed the actions just decided; returns a car that has been turning
        on the spot for `limit` s without a break, else None."""
        if self.limit <= 0:
            return None
        for i, a in enumerate(actions):
            if a in (ROT_L, ROT_R):
                if self.since[i] is None:
                    self.since[i] = now
            else:
                self.since[i] = None
        return next((i for i, t0 in enumerate(self.since) if t0 is not None and now - t0 >= self.limit), None)


class DemoBrain:
    """Everything between the tracker and the cars, shared by the live runner
    and the fast simulator:
      * keeps each car's and the object's LAST-SEEN position: a car that drops
        out of tracking for up to `coast` s (glare, shadow, behind the object)
        keeps going on its predicted position instead of stopping;
      * a car lost for longer RETRACES its path: the commands it was sent since
        it was last seen are played back in reverse, which returns it to where
        the camera last saw it; then it turns on the spot in steps (changing how
        its marker looks), pausing after each so the camera can find it; then it
        backs up a little and looks again, until `recover` s have passed;
      * learns where the trackable area ends: a car lost near an edge of the
        picture moves that edge's keep-out line inward (kept across runs if the
        same `insets` list is passed in);
      * the goal is given in IMAGE coordinates and re-mapped through the
        tracker's current perspective correction every step;
      * 'held at the goal' detection.

    With `sensors` (a sensors.CarSensors), each car's compass and ultrasonic
    sensor back up the camera:
      * a marker read back to front (camera heading > 110 degrees from the
        compass) is turned round;
      * a coasting car steers by its compass heading instead of a guess from
        the commands it was sent;
      * a car lost while driving out of view turns toward the middle of the
        view by compass and drives back (position dead-reckoned), instead of
        retracing its commands blind;
      * while the camera cannot see the object, a car facing it whose
        ultrasonic reading agrees with where the object should be updates the
        object's position (so a pushed object is followed).
    """

    def __init__(self, n_cars: int, params: PushParams, goal_img: Optional[Point],
                 max_age: float = 0.4, done_hold: float = 1.0,
                 insets: Optional[list] = None, sensors=None,
                 assign: Optional[list] = None) -> None:
        self.n = n_cars
        self.goal_img = goal_img
        self.max_age = max_age
        self.done_hold = done_hold
        self.ctrl = PushController(n_cars, params)
        self.insets = insets if insets is not None else [0.0] * 4   # picture units: bottom, right, top, left
        self.learned: list[str] = []
        self.sensors = sensors
        self._last: list = [None] * n_cars           # (pose, t) of the last sighting
        self._lost_at: list = [None] * n_cars
        self._search: list = [None] * n_cars         # search moves for a lost car
        self._search_t0: list = [None] * n_cars
        self._dr: list = [None] * n_cars             # lost car's dead-reckoned position (compass): [x, y, t]
        self._return_t0: list = [None] * n_cars      # when it started driving back by compass
        self._trail = [deque(maxlen=30) for _ in range(n_cars)]   # (time taken, x, y) of sightings
        self._motion_t = [-math.inf] * n_cars
        self.assign = assign                         # per-car objects: car i pushes object assign[i]
        self._last_objs: dict = {}                   # object k -> (centre, time last seen or measured)
        self._seen_t: list = [None] * n_cars         # when each car's marker was last in a frame
        self._goal_seen: Optional[tuple] = None      # live goal: (image position, time) of the last sighting
        self._done_since: Optional[float] = None
        self.stats = {"flips_fixed": [0] * n_cars, "compass_coast": [0] * n_cars,
                      "compass_return": [0] * n_cars, "sonar_object": 0}

    OUTWARD = ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))   # bottom, right, top, left

    def _learn_edge(self, i: int, pose: Pose, bounds: ViewBounds, unit: float) -> None:
        """Car i just got lost at `pose`. If it was driving toward a nearby
        picture edge, it left the frame there: keep later targets further from
        that edge. unit = arrow length in the picture."""
        last = self.ctrl.last_logical(i)
        sign = 1.0 if last in (FWD, FWD_L, FWD_R) else -1.0 if last == REV else 0.0
        if not sign:
            return                                           # turning/stopped: not an exit
        hd = pose.heading + self.ctrl.p.heading_offset.get(i, 0.0)
        u0, v0 = bounds.rect.to_image(pose.x, pose.y)
        u1, v1 = bounds.rect.to_image(pose.x + 0.01 * math.cos(hd), pose.y + 0.01 * math.sin(hd))
        mu, mv = (u1 - u0) * sign, (v1 - v0) * sign
        mn = math.hypot(mu, mv) or 1.0
        d = bounds.edge_distances(pose.x, pose.y)
        j = min(range(len(d)), key=d.__getitem__)
        toward = (mu * self.OUTWARD[j][0] + mv * self.OUTWARD[j][1]) / mn
        if d[j] < self.ctrl.p.edge_learn * unit and toward > 0.3:
            want = min(d[j] + 1.0 * unit - self.ctrl.p.edge_margin * unit, 2.0 * unit)
            if want > self.insets[j]:
                self.insets[j] = want
                self.learned.append(f"Tracking lost near the {EDGE_NAMES[j]} edge; "
                                    "targets kept further from it")

    def _search_plan(self, i: int, t_seen: float, now: float,
                     retrace: bool = True) -> list[tuple[int, float]]:
        """(action, seconds) moves for a lost car; STOP entries are pauses to look.
        1. retrace (unless retrace=False): the commands sent since it was last
           seen, reversed and inverted (reverse runs at 0.65x forward speed, so it
           is held longer);
        2. turn on the spot in steps, about one full turn."""
        hist = list(self.ctrl._hist[i])
        segs = []
        for k, (ts, a) in enumerate(hist):
            te = hist[k + 1][0] if k + 1 < len(hist) else now
            lo, hi = max(ts, t_seen - self.ctrl.p.cam_latency), min(te, now)
            if hi > lo and a not in (STOP, None):
                segs.append((a, hi - lo))
        undo: list[tuple[int, float]] = []
        for a, d in reversed(segs):
            if a in (FWD, FWD_L, FWD_R):
                undo.append((REV, d / 0.65))
            if a in (ROT_L, FWD_L):
                undo.append((ROT_R, d))
            elif a in (ROT_R, FWD_R):
                undo.append((ROT_L, d))
            elif a == REV:
                undo.append((FWD, d * 0.65))
        merged: list[tuple[int, float]] = []
        for a, d in undo:                                 # join repeats, cap the total
            if merged and merged[-1][0] == a:
                merged[-1] = (a, merged[-1][1] + d)
            else:
                merged.append((a, d))
        plan, budget = [], 3.0 if retrace else 0.0
        for a, d in merged:
            if budget <= 0:
                break
            plan.append((a, min(d, budget)))
            budget -= d
        turn = ROT_R if segs and segs[-1][0] in (ROT_R, FWD_R) else ROT_L
        return plan + [(STOP, 0.6)] + [(turn, 0.45), (STOP, 0.6)] * 6

    def _search_action(self, i: int, t: float) -> Optional[int]:
        for a, d in self._search[i] or []:                # once through, no repeat
            if t < d:
                return a
            t -= d
        return None

    # -- car sensors ----------------------------------------------------------
    def _check_compass(self, i: int, r: Pose, t_frame: float, unit: Optional[float]) -> Pose:
        """Turn a back-to-front camera reading round, and keep the compass's
        camera alignment up to date: from the direction the car drives in
        (never back to front), and from clear sightings while not turning."""
        p, S = self.ctrl.p, self.sensors
        if not S.calibrated(i):
            return r
        exp = t_frame - p.cam_latency                        # when the frame was taken
        trail = self._trail[i]
        trail.append((exp, r.x, r.y))
        if unit and exp - self._motion_t[i] >= 0.3:          # a straight drive of >= half a car length
            for ta, xa, ya in trail:
                if exp - ta > 1.0:
                    continue
                if exp - ta < 0.3 or math.hypot(r.x - xa, r.y - ya) < 0.5 * unit:
                    break
                a = self.ctrl.only_action(i, ta, exp)
                if a in (FWD, REV):
                    h_move = math.atan2(r.y - ya, r.x - xa) + (math.pi if a == REV else 0.0)
                    S.learn_motion(i, wrap(h_move), (ta + exp) / 2)
                    self._motion_t[i] = exp
                break
        hd = r.heading + p.heading_offset.get(i, 0.0)
        moving = self.ctrl.moving_at(i, exp)
        if S.flipped(i, hd, exp, moving):
            r = Pose(r.x, r.y, wrap(r.heading + math.pi), r.length)
            hd = wrap(hd + math.pi)
            self.stats["flips_fixed"][i] += 1
        if not self.ctrl.turning_between(i, exp - 0.3, exp + 0.1):
            S.learn(i, hd, exp, moving)
        return r

    @staticmethod
    def _home(tracker) -> Point:
        """Middle of the camera view, floor coordinates."""
        return tracker.to_floor((ASPECT / 2, 0.5))

    def _leaving_view(self, i: int, pose: Pose, t_seen: float, tracker) -> bool:
        """Car i was driving away from the middle of the view when it was lost."""
        last = self.ctrl.action_at(i, t_seen)
        sign = 1.0 if last in (FWD, FWD_L, FWD_R) else -1.0 if last == REV else 0.0
        hx, hy = self._home(tracker)
        out = (pose.x - hx, pose.y - hy)
        d = math.hypot(*out)
        if not sign or d < 1e-9:
            return False
        hd = pose.heading + self.ctrl.p.heading_offset.get(i, 0.0)
        return sign * (math.cos(hd) * out[0] + math.sin(hd) * out[1]) / d > 0.3

    def _advance_dr(self, i: int, now: float, unit: float) -> None:
        """Dead-reckon lost car i's position: commands for speed, compass for heading."""
        p = self.ctrl.p
        x, y, t_prev = self._dr[i]
        hn = self.sensors.heading_now(i, now, self.ctrl.moving_at(i, now))
        if hn is not None:
            a = self.ctrl.action_at(i, (t_prev + now) / 2)
            v = 1.0 if a in (FWD, FWD_L, FWD_R) else -0.65 if a == REV else 0.0
            x += v * p.speed * unit * (now - t_prev) * math.cos(hn[0])
            y += v * p.speed * unit * (now - t_prev) * math.sin(hn[0])
        self._dr[i] = [x, y, now]

    def _lost_action(self, i: int, now: float, unit, tracker, obj) -> tuple[Optional[int], str]:
        """Next move for lost car i: return by compass, or the search moves;
        when those are used up, try again (return by compass if it is still away
        from the middle, otherwise back up a little and look round)."""
        if self._return_t0[i] is not None:
            a = self._return_action(i, now, unit, tracker, obj)
            if a is not None:
                return a, "returning (compass)"
            self._return_t0[i], self._search_t0[i] = None, now
        a = self._search_action(i, now - self._search_t0[i])
        if a is not None:
            return a, "searching"
        if self._dr[i] is not None and unit and math.dist(self._dr[i][:2], self._home(tracker)) > unit:
            self._return_t0[i] = now
            a = self._return_action(i, now, unit, tracker, obj)
            if a is not None:
                return a, "returning (compass)"
            self._return_t0[i] = None
        self._search[i] = [(REV, 0.5), (STOP, 0.6), (ROT_L, 0.45), (STOP, 0.6)] * 2
        self._search_t0[i] = now
        return self._search_action(i, 0.0), "searching"

    def _return_action(self, i: int, now: float, unit: float, tracker, obj) -> Optional[int]:
        """Steer lost car i toward the middle of the view by compass, from its
        dead-reckoned position; None once there (or after return_max s)."""
        p, S = self.ctrl.p, self.sensors
        if now - self._return_t0[i] > p.return_max:
            return None
        hn = S.heading_now(i, now, self.ctrl.moving_at(i, now))
        if hn is None:
            return STOP                                      # compass silent: wait
        x, y, _ = self._dr[i]
        home = self._home(tracker)
        if math.hypot(home[0] - x, home[1] - y) < 1.0 * unit:
            return None
        _, _, h = self.ctrl._predict(i, 0.0, 0.0, hn[0], hn[1], now + p.cmd_latency, unit)
        here = Pose(x, y, h, unit)
        if obj is not None:                                  # go round the object, not through it
            clear = (0.5 * math.hypot(p.object_depth, p.object_width) + p.car_length / 2 + p.avoid) * unit
            home = self.ctrl._waypoint(here, home, obj, clear, unit)
        return drive_to(x, y, h, home[0], home[1], p.rotate_deg, p.arc_deg)

    @property
    def _last_obj(self):
        """The (first) object's last position and time."""
        return self._last_objs.get(0)

    def _sonar_object(self, robots, obs_t, fix, obj: Point, now: float, unit, cars=None) -> Optional[Point]:
        """Object position from the ultrasonic readings of cars facing it, when
        a reading agrees with where the object should be."""
        p, S = self.ctrl.p, self.sensors
        if not unit or not p.arrow_cm:
            return None
        per_cm = unit / p.arrow_cm
        t_read = now - 0.15                                  # the median lags the latest reading
        ests = []
        for i, r in enumerate(robots):
            if r is None or obs_t[i] is None or (cars is not None and i not in cars):
                continue
            gap = S.sonar_gap_cm(i, now)
            if gap is None:
                continue
            x, y, h = self.ctrl._predict(i, r.x, r.y, r.heading + p.heading_offset.get(i, 0.0),
                                         obs_t[i] - p.cam_latency, t_read, unit)
            if i in fix:
                _, _, h = self.ctrl._predict(i, 0.0, 0.0, fix[i][0], fix[i][1], t_read, unit)
            fx, fy = x + math.cos(h) * p.car_length / 2 * unit, y + math.sin(h) * p.car_length / 2 * unit
            vx, vy = obj[0] - fx, obj[1] - fy
            dist = math.hypot(vx, vy)
            if dist > 0.3 * unit and abs(wrap(math.atan2(vy, vx) - h)) > math.radians(15):
                continue                                     # not facing it
            d_surface = dist - p.object_depth / 2 * unit
            g = gap * per_cm
            if abs(g - d_surface) > max(p.sonar_agree_cm * per_cm, 0.35 * max(d_surface, 0.0)):
                continue                                     # reading something else
            reach = g + p.object_depth / 2 * unit
            ests.append((fx + math.cos(h) * reach, fy + math.sin(h) * reach))
        if not ests:
            return None
        return sum(e[0] for e in ests) / len(ests), sum(e[1] for e in ests) / len(ests)

    def _live_goal(self, frame, tracker) -> Optional[Point]:
        """The goal dot in this frame, or where it was last seen: for goal_hold
        s, and for as long as an object or car is right next to that spot (it is
        then most likely standing on the dot, as objects pushed into the goal do)."""
        if frame.img_goal is not None:
            self._goal_seen = (frame.img_goal, frame.t)
            return frame.img_goal
        if self._goal_seen is None:
            return None
        img, t_seen = self._goal_seen
        if frame.t - t_seen <= self.ctrl.p.goal_hold or self._goal_covered(img, frame, tracker):
            return img
        return None

    def _goal_covered(self, img_goal: Point, frame, tracker) -> bool:
        """An object or car is next to where the dot was last seen. Generous,
        because a hand-held camera moves while the dot is hidden."""
        L, p = tracker.arrow_len, self.ctrl.p
        if not L:
            return False
        gx, gy = tracker.to_floor(img_goal)
        objs = [v[0] for v in self._last_objs.values()]    # objects seen (or held) last step
        cars = [r for r in frame.robots if r is not None]
        return (any(math.hypot(o[0] - gx, o[1] - gy) < (p.object_width + 0.5) * L for o in objs) or
                any(math.hypot(r.x - gx, r.y - gy) < 1.5 * L for r in cars))

    def _hidden_cars(self, frame) -> list[int]:
        """Cars whose marker has been missing for longer than lost_grace s
        (or was never seen)."""
        out = []
        for i in range(self.n):
            if i < len(frame.robots) and frame.robots[i] is not None:
                self._seen_t[i] = frame.t
            elif self._seen_t[i] is None or frame.t - self._seen_t[i] > self.ctrl.p.lost_grace:
                out.append(i)
        return out

    def decide(self, tracker, now: float):
        frame, p = tracker.latest, self.ctrl.p
        camera_stale = frame is None or now - frame.t > self.max_age
        img_goal = hidden = None
        if not camera_stale:
            img_goal = self._live_goal(frame, tracker) if self.goal_img is None else self.goal_img
            hidden = self._hidden_cars(frame) if p.stop_on_lost_robot else []
        if camera_stale or img_goal is None or hidden:
            self._done_since = None
            if camera_stale:
                self.ctrl.reset()
                status = "Camera data missing or stale"
            else:                               # a pause: the run carries on where it was
                self.ctrl.note_stopped(now)
                status = ("Goal marker missing" if img_goal is None else
                          f"Robot marker missing (car {', '.join(map(str, hidden))})")
            return [None] * self.n, {"status": status + ". Cars stopped.",
                                     "done": False, "finished": False, "track": ["-"] * self.n,
                                     "modes": ["-"] * self.n, "targets": [None] * self.n}
        unit = tracker.arrow_len
        img_unit = tracker.img_arrow_len
        bounds = ViewBounds(tracker.rect, p.edge_margin * (img_unit or 0.07), self.insets)
        self.ctrl.bounds = bounds
        S = self.sensors
        per_car = frame.objects is not None                 # one object per car
        seen = list(frame.objects) if per_car else [frame.target]
        objs, obj_track = [], []                            # every object's best position
        for k, o in enumerate(seen):
            last = self._last_objs.get(k)
            if o is not None:
                self._last_objs[k] = (o, frame.t)
                objs.append(o)
                obj_track.append("camera")
            elif last is not None and frame.t - last[1] <= p.object_hold:
                objs.append(last[0])
                obj_track.append("held")
            else:
                objs.append(None)
                obj_track.append("-")
        assign = (self.assign or list(range(self.n))) if per_car else [0] * self.n
        own = lambda i: objs[assign[i]] if assign[i] < len(objs) else None   # car i's object
        robots, obs_t, track, override, fix = [], [], [], {}, {}
        for i in range(self.n):
            r = frame.robots[i] if i < len(frame.robots) else None
            if r is not None:
                if S is not None:
                    r = self._check_compass(i, r, frame.t, unit)
                self._last[i], self._lost_at[i], self._dr[i], self._return_t0[i] = (r, frame.t), None, None, None
                robots.append(r)
                obs_t.append(frame.t)
                track.append("seen")
                continue
            if self._last[i] is None:
                robots.append(None)
                obs_t.append(None)
                track.append("not seen")
                continue
            pose, t_seen = self._last[i]
            if frame.t - t_seen <= min(p.coast, 2.0 / max(p.speed, 0.1)):   # brief dropout (<= ~2 car lengths blind)
                robots.append(pose)
                obs_t.append(t_seen)
                hn = S.heading_now(i, now, self.ctrl.moving_at(i, now)) if S and S.ready(i) else None
                if hn is not None:
                    fix[i] = hn
                    self.stats["compass_coast"][i] += 1
                track.append("coasting (compass)" if hn is not None else "coasting")
                continue
            robots.append(None)
            obs_t.append(None)
            if self._lost_at[i] is None:
                self._lost_at[i] = self._search_t0[i] = now
                compass = S is not None and S.ready(i) and bool(unit)
                if compass:                                  # track its position by dead reckoning
                    x, y, _ = self.ctrl._predict(i, pose.x, pose.y, pose.heading + p.heading_offset.get(i, 0.0),
                                                 t_seen - p.cam_latency, now, unit)
                    self._dr[i] = [x, y, now]
                returning = compass and self._leaving_view(i, pose, t_seen, tracker)
                self._return_t0[i] = now if returning else None
                self._search[i] = self._search_plan(i, t_seen, now, retrace=not returning)
                if img_unit:
                    self._learn_edge(i, pose, bounds, img_unit)
            elif self._dr[i] is not None:
                self._advance_dr(i, now, unit)
            a, how = self._lost_action(i, now, unit, tracker, own(i))
            if a is not None and now - self._lost_at[i] < p.recover:
                override[i] = a
                track.append(how)
                if how == "returning (compass)":
                    self.stats["compass_return"][i] += 1
            else:
                track.append("lost")
        for k in range(len(objs)):                           # hidden objects: ultrasonic
            if S is None or obj_track[k] != "held":
                continue
            est = self._sonar_object(robots, obs_t, fix, objs[k], now, unit,
                                     cars=[i for i in range(self.n) if assign[i] == k])
            if est is not None:
                objs[k], obj_track[k] = est, "ultrasonic"
                self._last_objs[k] = (est, frame.t)
                self.stats["sonar_object"] += 1
        goal = tracker.to_floor(img_goal)
        obstacles = {}                                       # best guesses for cars out of sight
        for i in range(self.n):
            if robots[i] is not None or self._last[i] is None or now - (self._lost_at[i] or now) > p.recover:
                continue
            pose = self._last[i][0]
            h = pose.heading + p.heading_offset.get(i, 0.0)
            if self._dr[i] is not None:
                hn = S.heading_now(i, now, self.ctrl.moving_at(i, now))
                obstacles[i] = Pose(self._dr[i][0], self._dr[i][1], hn[0] if hn else h, pose.length)
            else:
                obstacles[i] = Pose(pose.x, pose.y, h, pose.length)
        actions, info = self.ctrl.step(robots, objs[0], goal, unit, now=now, obs_t=obs_t,
                                       override=override, heading_fix=fix, obstacles=obstacles,
                                       car_objects=[own(i) for i in range(self.n)] if per_car else None)
        info["track"] = track
        info["object_track"] = obj_track if per_car else obj_track[0]
        info["objects"] = objs if per_car else None
        info["assign"] = assign if per_car else None
        info["goal"] = goal
        if self.learned:
            info["learned"] = list(self.learned)
        if info["done"]:
            self._done_since = self._done_since if self._done_since is not None else now
        else:
            self._done_since = None
        info["finished"] = self._done_since is not None and now - self._done_since >= self.done_hold
        return actions, info
