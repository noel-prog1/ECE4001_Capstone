"""
sim.py - simulated cars, object and phone camera, for running the demo with
no hardware.

SimCore      kinematic world in metres. Cars move like the trained policy's
             simulator (arena.py): forward 0.20 m/s, turning 3 rad/s, arcs do
             both, reverse at 0.65x. Cars are discs that push a round object.
             Each car obeys a protocol.BotReceiver, i.e. the real firmware's
             command rules (IDs, sequence numbers, 300 ms watchdog).
             The camera can look straight down (default) or be TILTED, with the
             practical problems that brings: far arrows too small to detect,
             noisy apparent lengths, darker patches where tracking fails, and
             the object hiding cars behind it. The camera can also be HANDHELD
             (the view drifts, turns, zooms and shakes a little), with a goal
             dot on the floor sent in the page's live-goal packets, and markers
             can drop out for several frames at a time, as real ones do. Each
             car also has a simulated
             micro:bit magnetometer (upright board, hard/soft iron, noise,
             interference while the motors run) and ultrasonic sensor, sent as
             telemetry when requested ("T<id>:<ms>").
SimWorld     real-time wrapper: behaves like a links.Link for commands and
             calls on_camera(raw, t) with arrow-page packets, with latency.
simulate()   fast, deterministic run of the whole loop (no real time) for tests.
"""
from __future__ import annotations

import asyncio
import math
import random
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

import _paths  # noqa: F401  (puts ../comms on sys.path)
import links
import protocol
from controller import DemoBrain, PushParams, SpinWatch
from scene import ASPECT, IMAGE_CORNERS, Tracker, apply_h, encode_live_goal_packet, homography, view_to_byte

STOP, FWD, ROT_L, ROT_R, FWD_L, FWD_R, REV = range(7)
PAGE_WIDTH_PX = 320            # the arrow page analyses a 320 x 240 picture

# A typical hand-placed phone: picture bottom sees 1.0 m of floor, top 1.8 m, 1.3 m apart.
TILTED = {"near": 1.0, "far": 1.8, "depth": 1.3}
# A phone held by hand about 1 m up: the view drifts ~3 cm, turns ~2 deg and zooms ~2 %
# (slow random walks, ~2 s), plus ~0.5 cm of shake from frame to frame.
HANDHELD = {"shift": 0.03, "rot_deg": 2.0, "scale": 0.02, "tau": 2.0, "shake": 0.005}


class SimCore:
    def __init__(self, n_cars: int, seed: int = 0, *, view_h: float = 1.2,
                 arrow_len: float = 0.09, car_radius: float = 0.05, obj_radius: float = 0.07,
                 speed: float = 0.20, turn_rate: float = 3.0,
                 pos_noise: float = 0.003, heading_noise_deg: float = 2.0, dropout: float = 0.02,
                 cars: Optional[list] = None, obj: Optional[tuple] = None,
                 motor_flip: bool = False, arrow_backwards: tuple = (),
                 camera: Optional[dict] = None, min_arrow_px: float = 0.0, len_noise: float = 0.0,
                 dark_zones: tuple = (), occlusion: bool = False,
                 cam_height: float = 1.0, obj_height: float = 0.10, flip_prob: float = 0.0,
                 mag_north: float = 1.2, mag_h: float = 22.0, mag_v: float = -40.0,
                 mag_offset: tuple = (12.0, -20.0, 7.0), mag_scale: tuple = (1.0, 1.0, 1.15),
                 mag_noise: float = 0.8, mag_motor: tuple = (3.0, 1.5, -2.0),
                 sonar_noise: float = 0.5, sonar_cone_deg: float = 15.0,
                 sonar_wild: float = 0.0, flip_frames: int = 1,
                 mag_jump: tuple = (0.0, 0.0), objects_per_car: bool = False,
                 sway: Optional[dict] = None, dropout_frames: int = 1,
                 car_speed: tuple = (), car_turn: tuple = ()) -> None:
        self.n = n_cars
        self.rng = random.Random(seed)
        self.arrow_len, self.car_r, self.obj_r = arrow_len, car_radius, obj_radius
        self.speed, self.turn_rate = speed, turn_rate
        self.car_speed, self.car_turn = tuple(car_speed), tuple(car_turn)   # per-car factors (unequal motors)
        self.pos_noise, self.heading_noise = pos_noise, math.radians(heading_noise_deg)
        self.dropout, self.len_noise, self.min_arrow_px = dropout, len_noise, min_arrow_px
        self.dropout_frames = max(1, dropout_frames)  # a car's marker, once missed, stays missed this many frames
        self._drop_left: dict = {}
        self.sway = sway                             # e.g. HANDHELD: the camera moves (see _move_camera)
        self._sway = [0.0, 0.0, 0.0, 0.0]            # current drift: dx, dy (m), turn (rad), zoom
        self.cam_rng = random.Random(seed + 104729)  # camera motion: own random numbers
        self.cam_dt = 0.08                           # s between camera frames (simulate() sets it)
        self.goal_dot: Optional[tuple] = None        # a goal marker on the floor (m): live-goal packets
        self.dark_zones, self.occlusion = list(dark_zones), occlusion
        self.cam_height, self.obj_height = cam_height, obj_height
        self.flip_prob = flip_prob                   # page reports the marker back to front ...
        self.flip_frames = max(1, flip_frames)       # ... for this many frames in a row
        self._flip_left = [0] * n_cars
        self.mag_north, self.mag_h, self.mag_v = mag_north, mag_h, mag_v
        self.mag_offset, self.mag_scale, self.mag_noise = mag_offset, mag_scale, mag_noise
        self.mag_motor = mag_motor                   # field change while the motors run
        self.sonar_noise, self.sonar_cone = sonar_noise, math.radians(sonar_cone_deg)
        self.sonar_wild = sonar_wild                 # chance of a wild reading (real car: ~5-10%)
        self.mag_jump = mag_jump                     # (chance, uT): the car's own field jumps when its motors stop
        self._mag_extra = [(0.0, 0.0, 0.0)] * n_cars
        self._was_moving = [False] * n_cars
        self.srng = random.Random(seed + 7919)       # sensors: own random numbers, camera unaffected
        self.lifted = False                          # wheels off the floor: motors run, car stays put
        self.motor_flip = motor_flip                 # simulate rotate-left turning clockwise
        self.arrow_backwards = set(arrow_backwards)  # simulate a triangle stuck on backwards
        self.receivers = [protocol.BotReceiver() for _ in range(n_cars)]

        if camera is None:                           # straight down, view_h metres tall
            vw = view_h * ASPECT
            self.world_poly = [(0, 0), (vw, 0), (vw, view_h), (0, view_h)]
            self.cam_ground = (vw / 2, view_h / 2)
        else:                                        # tilted: a trapezoid of floor
            near, far, depth = camera["near"], camera["far"], camera["depth"]
            cx = far / 2
            self.world_poly = [(cx - near / 2, 0), (cx + near / 2, 0),
                               (cx + far / 2, depth), (cx - far / 2, depth)]
            self.cam_ground = (cx, -depth * near / (far - near))   # where the sides meet
        self._poly0 = list(self.world_poly)                        # the view before any camera motion
        self.H_iw = homography(IMAGE_CORNERS, self.world_poly)     # image -> floor
        self.H_wi = np.linalg.inv(self.H_iw)

        rnd = self.rng.uniform
        self.per_car = objects_per_car               # one object per car, page "Objects: 1 per bot"
        self.objs = [list(obj) if obj else list(self.to_world(rnd(0.28, ASPECT - 0.28), rnd(0.25, 0.75)))]
        while self.per_car and len(self.objs) < n_cars:
            for _ in range(500):
                o = list(self.to_world(rnd(0.28, ASPECT - 0.28), rnd(0.25, 0.75)))
                if all(math.dist(o, q) > 2 * self.obj_r + 0.12 for q in self.objs):
                    break
            self.objs.append(o)
        self.cars = []                               # [x, y, heading]
        for k in range(n_cars):
            if cars:
                self.cars.append(list(cars[k]))
                continue
            for _ in range(500):                     # where a person would put it: visible
                c = [*self.to_world(rnd(0.12, ASPECT - 0.12), rnd(0.12, 0.88)), rnd(-math.pi, math.pi)]
                if (all(math.dist(c[:2], o) > self.obj_r + self.car_r + 0.05 for o in self.objs) and
                        all(math.dist(c[:2], o[:2]) > 2.5 * self.car_r for o in self.cars) and
                        self._clearly_visible(*c)):
                    break
            self.cars.append(c)

    @property
    def obj(self) -> list:
        """The (first) object; in per-car mode see self.objs."""
        return self.objs[0]

    @obj.setter
    def obj(self, value) -> None:
        self.objs[0] = list(value)

    # -- geometry ------------------------------------------------------------
    def to_view(self, x: float, y: float) -> tuple[float, float]:
        """Floor (m) -> image coordinates."""
        return apply_h(self.H_wi, x, y)

    def to_world(self, u: float, v: float) -> tuple[float, float]:
        return apply_h(self.H_iw, u, v)

    @staticmethod
    def _in_image(u: float, v: float) -> bool:
        return 0 <= u <= ASPECT and 0 <= v <= 1

    def _clearly_visible(self, x: float, y: float, h: float) -> bool:
        hx, hy = math.cos(h) * self.arrow_len / 2, math.sin(h) * self.arrow_len / 2
        r, f = self.to_view(x - hx, y - hy), self.to_view(x + hx, y + hy)
        px = math.dist(r, f) / ASPECT * PAGE_WIDTH_PX
        return (self._in_image(*r) and self._in_image(*f) and px >= 1.4 * self.min_arrow_px
                and not self._hidden_by_object(x, y))

    def random_goal(self, rng: random.Random, min_dist: float = 0.45,
                    clear_of_cars: float = 0.0) -> tuple[float, float]:
        """A goal (image coordinates) well inside the picture, away from the
        object, and at least clear_of_cars (m) from every car (for a goal dot,
        which must be visible at the start)."""
        for _ in range(500):
            g = (rng.uniform(0.25, ASPECT - 0.25), rng.uniform(0.25, 0.75))
            w = self.to_world(*g)
            if (all(math.dist(w, o) > min_dist for o in self.objs) and
                    all(math.dist(w, c[:2]) > clear_of_cars for c in self.cars)):
                return g
        return g

    # -- physics -------------------------------------------------------------
    def step(self, dt: float) -> None:
        if self.lifted:
            return
        for k, (c, r) in enumerate(zip(self.cars, self.receivers)):
            a = r.action
            if self.motor_flip:
                a = {ROT_L: ROT_R, ROT_R: ROT_L, FWD_L: FWD_R, FWD_R: FWD_L}.get(a, a)
            speed = self.speed * (self.car_speed[k] if k < len(self.car_speed) else 1.0)
            turn = self.turn_rate * (self.car_turn[k] if k < len(self.car_turn) else 1.0)
            steer = 1 if a in (ROT_L, FWD_L) else -1 if a in (ROT_R, FWD_R) else 0
            c[2] = (c[2] + steer * turn * dt + math.pi) % (2 * math.pi) - math.pi
            v = speed if a in (FWD, FWD_L, FWD_R) else -0.65 * speed if a == REV else 0.0
            c[0] += v * dt * math.cos(c[2])
            c[1] += v * dt * math.sin(c[2])
        if self.mag_jump[0] > 0:
            for k, r in enumerate(self.receivers):
                moving = r.action != STOP
                if self._was_moving[k] and not moving and self.srng.random() < self.mag_jump[0]:
                    self._mag_extra[k] = tuple(self.srng.gauss(0, self.mag_jump[1]) for _ in range(3))
                self._was_moving[k] = moving
        for _ in range(2):                           # resolve contacts
            for c in self.cars:                      # car pushes objects
                for o in self.objs:
                    dx, dy = o[0] - c[0], o[1] - c[1]
                    d = math.hypot(dx, dy)
                    over = self.car_r + self.obj_r - d
                    if over > 0 and d > 1e-9:
                        o[0] += over * dx / d
                        o[1] += over * dy / d
            for a in range(len(self.objs)):          # objects push each other
                for b in range(a + 1, len(self.objs)):
                    oa, ob = self.objs[a], self.objs[b]
                    dx, dy = ob[0] - oa[0], ob[1] - oa[1]
                    d = math.hypot(dx, dy)
                    over = 2 * self.obj_r - d
                    if over > 0 and d > 1e-9:
                        oa[0] -= over / 2 * dx / d
                        oa[1] -= over / 2 * dy / d
                        ob[0] += over / 2 * dx / d
                        ob[1] += over / 2 * dy / d
            for i in range(self.n):                  # cars don't overlap
                for j in range(i + 1, self.n):
                    a, b = self.cars[i], self.cars[j]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    d = math.hypot(dx, dy)
                    over = 2 * self.car_r - d
                    if over > 0 and d > 1e-9:
                        a[0] -= over / 2 * dx / d
                        a[1] -= over / 2 * dy / d
                        b[0] += over / 2 * dx / d
                        b[1] += over / 2 * dy / d

    def tick_watchdogs(self, now_ms: float) -> None:
        for r in self.receivers:
            r.tick(now_ms)

    # -- camera --------------------------------------------------------------
    def _detected(self, x: float, y: float, key=None) -> bool:
        """Whether the page finds a marker at (x, y) this frame. key (a car
        number) makes a miss last dropout_frames frames."""
        if key is not None and self._drop_left.get(key, 0) > 0:
            self._drop_left[key] -= 1
            return False
        if self.rng.random() < self.dropout:
            if key is not None:
                self._drop_left[key] = self.dropout_frames - 1
            return False
        for x0, y0, x1, y1, p in self.dark_zones:
            if x0 <= x <= x1 and y0 <= y <= y1 and self.rng.random() >= p:
                return False
        return True

    def _hidden_by_object(self, x: float, y: float) -> bool:
        """Car marker hidden behind the object, as seen from the camera."""
        if not self.occlusion:
            return False
        gx, gy = self.cam_ground
        for ox, oy in self.objs:
            dist = math.hypot(ox - gx, oy - gy) or 1e-9
            rx, ry = (ox - gx) / dist, (oy - gy) / dist
            along = (x - ox) * rx + (y - oy) * ry
            lateral = abs(-(x - ox) * ry + (y - oy) * rx)
            shadow = max(0.0, self.obj_height - 0.04) * dist / (self.cam_height - self.obj_height)
            if 0 < along < shadow + self.obj_r and lateral < self.obj_r + 0.02:
                return True
        return False

    def _move_camera(self) -> None:
        """Hand-held phone (self.sway): the patch of floor in view drifts, turns
        and zooms in slow random walks, plus a little shake every frame."""
        s, r = self.sway, self.cam_rng
        a = min(1.0, self.cam_dt / s.get("tau", 2.0))
        sizes = (s.get("shift", 0.0), s.get("shift", 0.0), math.radians(s.get("rot_deg", 0.0)), s.get("scale", 0.0))
        for k, size in enumerate(sizes):
            self._sway[k] += -a * self._sway[k] + size * math.sqrt(2 * a) * r.gauss(0, 1)
        dx = self._sway[0] + r.gauss(0, s.get("shake", 0.0))
        dy = self._sway[1] + r.gauss(0, s.get("shake", 0.0))
        c, sn, zoom = math.cos(self._sway[2]), math.sin(self._sway[2]), 1.0 + self._sway[3]
        cx = sum(p[0] for p in self._poly0) / len(self._poly0)
        cy = sum(p[1] for p in self._poly0) / len(self._poly0)
        self.world_poly = [(cx + zoom * (c * (x - cx) - sn * (y - cy)) + dx,
                            cy + zoom * (sn * (x - cx) + c * (y - cy)) + dy) for x, y in self._poly0]
        self.H_iw = homography(IMAGE_CORNERS, self.world_poly)
        self.H_wi = np.linalg.inv(self.H_iw)

    def packet(self, n_page: Optional[int] = None) -> bytes:
        """What the arrow page would send right now (a live-goal packet once
        goal_dot is set, as the page does once a Goal marker colour is taught)."""
        n_page = n_page or self.n
        if self.sway:
            self._move_camera()
        g = self.rng.gauss
        objs = []                                    # image positions, None = not seen
        for o in self.objs:
            ou, ov = self.to_view(o[0] + g(0, self.pos_noise), o[1] + g(0, self.pos_noise))
            objs.append((ou, ov) if self._in_image(ou, ov) and self._detected(*o) else None)
        rears, fronts = [], []
        for k in range(n_page):
            if k >= self.n:
                rears.append(None)
                fronts.append(None)
                continue
            x, y, h = self.cars[k]
            x, y = x + g(0, self.pos_noise), y + g(0, self.pos_noise)
            h += g(0, self.heading_noise) + (math.pi if k in self.arrow_backwards else 0.0)
            if self._flip_left[k] > 0:
                self._flip_left[k] -= 1
                h += math.pi
            elif self.rng.random() < self.flip_prob:
                self._flip_left[k] = self.flip_frames - 1
                h += math.pi
            hx, hy = math.cos(h) * self.arrow_len / 2, math.sin(h) * self.arrow_len / 2
            r_img, f_img = self.to_view(x - hx, y - hy), self.to_view(x + hx, y + hy)
            if self.len_noise:                       # the page measures length from edge pixels
                s = 1 + g(0, self.len_noise)
                mu, mv = (r_img[0] + f_img[0]) / 2, (r_img[1] + f_img[1]) / 2
                r_img = (mu + (r_img[0] - mu) * s, mv + (r_img[1] - mv) * s)
                f_img = (mu + (f_img[0] - mu) * s, mv + (f_img[1] - mv) * s)
            px = math.dist(r_img, f_img) / ASPECT * PAGE_WIDTH_PX
            if (not (self._in_image(*r_img) and self._in_image(*f_img)) or px < self.min_arrow_px
                    or not self._detected(x, y, key=k) or self._hidden_by_object(x, y)):
                rears.append(None)
                fronts.append(None)
                continue
            rears.append(r_img)
            fronts.append(f_img)
        objs = (objs + [None] * n_page)[:n_page] if self.per_car else objs[:1]
        if self.goal_dot is not None:
            gx, gy = self.goal_dot
            gu, gv = self.to_view(gx + g(0, self.pos_noise), gy + g(0, self.pos_noise))
            covered = (any(math.dist(o, self.goal_dot) < self.obj_r for o in self.objs) or
                       any(math.dist(c[:2], self.goal_dot) < self.car_r for c in self.cars) or
                       self._hidden_by_object(gx, gy))         # something stands on (or in front of) it
            goal = (gu, gv) if self._in_image(gu, gv) and not covered and self._detected(gx, gy) else None
            return encode_live_goal_packet(goal, objs, rears, fronts, self.per_car)
        b = lambda p: list(view_to_byte(*p)) if p is not None else [255, 255]
        body = [v for pts in (objs, rears, fronts) for p in pts for v in b(p)]
        return bytes([(0x80 if self.per_car else 0) | n_page, *body])

    # -- the cars' own sensors ------------------------------------------------
    def magnetometer(self, i: int) -> tuple[int, int, int]:
        """Raw field (microtesla) on the board axes of car i's upright micro:bit."""
        h = self.cars[i][2]
        rel = self.mag_north - h
        fwd, left, up = self.mag_h * math.cos(rel), self.mag_h * math.sin(rel), self.mag_v
        board = [-left, up, -fwd]                    # board standing upright, facing backwards
        moving = self.receivers[i].action != STOP
        out = []
        for k in range(3):
            v = (board[k] * self.mag_scale[k] + self.mag_offset[k] + self._mag_extra[i][k]
                 + self.srng.gauss(0, self.mag_noise))
            out.append(round(v + (self.mag_motor[k] if moving else 0.0)))
        return out[0], out[1], out[2]

    def sonar_cm(self, i: int) -> int:
        """Ultrasonic distance ahead of car i to the nearest object, 0 = no echo."""
        x, y, h = self.cars[i]
        fx, fy = x + self.car_r * math.cos(h), y + self.car_r * math.sin(h)
        ds = [math.hypot(o[0] - fx, o[1] - fy) - self.obj_r for o in self.objs
              if abs(math.remainder(math.atan2(o[1] - fy, o[0] - fx) - h, 2 * math.pi)) <= self.sonar_cone]
        d = min(ds) if ds else -1.0
        if not 0.02 <= d <= 3.0:
            return 0
        if self.sonar_wild and self.srng.random() < self.sonar_wild:
            return self.srng.randint(5, 200)
        return max(1, int(d * 100 + self.srng.gauss(0, self.sonar_noise)))

    def telemetry_line(self, i: int) -> str:
        mx, my, mz = self.magnetometer(i)
        return f"Y{i}:{mx},{my},{mz},{self.sonar_cm(i)}"

    def object_view(self) -> tuple[float, float]:
        return self.to_view(*self.obj)

    def move_object(self, u: float, v: float) -> None:
        self.obj = list(self.to_world(u, v))


class SimWorld(links.Link):
    """Real-time simulated cars + phone, for the notebook's sim mode."""

    def __init__(self, core: SimCore, on_camera: Callable[[bytes, float], None],
                 cmd_latency: float = 0.015, cam_latency: float = 0.07,
                 cam_period: float = 0.08, dt: float = 0.02) -> None:
        super().__init__()
        self.core, self.on_camera = core, on_camera
        self.n_bots = core.n
        self.cmd_latency, self.cam_latency = cmd_latency, cam_latency
        self.cam_period, self.dt = cam_period, dt
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        now = time.monotonic() * 1000
        for i, r in enumerate(self.core.receivers):
            r.handle(protocol.encode_assign(i), now)
        self._tasks = [asyncio.create_task(self._physics()), asyncio.create_task(self._camera()),
                       asyncio.create_task(self._telemetry())]

    async def stop(self) -> None:
        for r in self.core.receivers:
            r.handle(protocol.STOP_ALL, time.monotonic() * 1000)
        for t in self._tasks:
            t.cancel()

    async def _physics(self) -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(self.dt)
            now = time.monotonic()
            self.core.step(min(now - last, 0.05))
            self.core.tick_watchdogs(now * 1000)
            last = now

    async def _camera(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self.cam_period)
            pkt = self.core.packet()
            loop.call_later(self.cam_latency, lambda p=pkt: self.on_camera(p, time.monotonic()))

    async def _telemetry(self) -> None:
        loop = asyncio.get_running_loop()
        due = [0.0] * self.core.n
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            for i, r in enumerate(self.core.receivers):
                if r.telemetry_ms > 0 and r.bot_id is not None and now >= due[i]:
                    loop.call_later(self.cmd_latency, self._emit, self.core.telemetry_line(i))
                    due[i] = now + r.telemetry_ms / 1000

    async def send_line(self, line: str) -> None:
        asyncio.get_running_loop().call_later(self.cmd_latency, self._deliver, line)

    def _deliver(self, line: str) -> None:
        now = time.monotonic() * 1000
        for r in self.core.receivers:
            reply = r.handle(line, now)
            if reply:
                asyncio.get_running_loop().call_later(self.cmd_latency, self._emit, reply)


def still_compass_readings(core: SimCore, i: int, stops: int = 16) -> list:
    """Car i's field at evenly spaced headings, motors off: what the
    calibration turns collect (the car is put back where it was)."""
    h0 = core.cars[i][2]
    out = []
    for k in range(stops + 4):
        core.cars[i][2] = math.remainder(h0 + k * 2 * math.pi / stops, 2 * math.pi)
        out.append(core.magnetometer(i))
    core.cars[i][2] = h0
    return out


def goal_error_cm(core: SimCore, params: PushParams, goal_world) -> float:
    """How far the objects really are from their places at the goal (cm,
    worst object). Per-car objects sit round a small circle (as the controller
    spreads them), so only the distance from that circle counts."""
    m = len(core.objs)
    rad = (0.55 * params.object_width * core.arrow_len / math.sin(math.pi / m)
           if core.per_car and m > 1 else 0.0)
    return 100 * max(abs(math.dist(o, goal_world) - rad) for o in core.objs)


def simulate(core: SimCore, params: PushParams, goal: Optional[tuple[float, float]], seconds: float = 120,
             period: float = 0.14, cam_period: float = 0.08, cam_latency: float = 0.07,
             cmd_latency: float = 0.015, dt: float = 0.01, smooth: int = 1,
             tracker: Optional[Tracker] = None, insets: Optional[list] = None,
             sensors: bool = False, tel_period: float = 0.1, tel_latency: float = 0.06) -> dict:
    """Run camera -> brain -> protocol -> cars -> physics in simulated time.
    `goal` is in image coordinates, or None to follow the goal dot on the
    floor (core.goal_dot, sent in live-goal packets). Pass a `tracker` to reuse (or collect) a
    perspective calibration, and `insets` to keep learned edges across runs.
    sensors=True adds every car's compass and ultrasonic telemetry; the
    compasses are calibrated from motors-off readings and aligned to the
    camera during the run. params.max_spin_s ends the run as on the real cars.
    The result's goal_err_cm is measured on the floor, against where the goal
    really is (the dot, or the goal's spot on the floor when the run began)."""
    if goal is None and core.goal_dot is None:
        raise ValueError("goal=None follows the goal dot: set core.goal_dot first")
    goal_world = core.goal_dot if goal is None else core.to_world(*goal)
    core.cam_dt = cam_period
    tracker = tracker or Tracker(smooth=smooth)
    car_sensors = tel = None
    if sensors:
        from types import SimpleNamespace
        from sensors import CarSensors, Sample
        tel = SimpleNamespace(samples=[])
        car_sensors = CarSensors(core.n, tel, sonar_line=(1.0, 0.0))
        for i in range(core.n):
            car_sensors.compass[i].fit_spin(still_compass_readings(core, i))
    brain = DemoBrain(core.n, params, goal, insets=insets, sensors=car_sensors)
    spin = SpinWatch(core.n, params.max_spin_s)
    for i, r in enumerate(core.receivers):
        r.handle(protocol.encode_assign(i), 0)
    cams: deque = deque()
    cmds: deque = deque()
    tels: deque = deque()
    log = []
    t = next_cam = next_ctl = next_tel = 0.0
    seq = 0
    info = {}

    def result(success: bool, reason: str) -> dict:
        return {"success": success, "reason": reason, "time": t, "log": log, "info": info,
                "stats": brain.stats, "goal_err_cm": goal_error_cm(core, params, goal_world)}

    while t < seconds:
        if tel is not None:
            if t >= next_tel:
                for i in range(core.n):
                    tels.append(Sample(t + tel_latency, i, core.magnetometer(i), core.sonar_cm(i)))
                next_tel += tel_period
            while tels and tels[0].t <= t:
                tel.samples.append(tels.popleft())
        if t >= next_cam:
            cams.append((t + cam_latency, core.packet()))
            next_cam += cam_period
        while cams and cams[0][0] <= t:
            tracker.on_packet(cams.popleft()[1], t)
        if t >= next_ctl:
            actions, info = brain.decide(tracker, t)
            stalled = spin.update(actions, t)
            if stalled is not None:
                return result(False, f"Car {stalled} exceeded the continuous rotation limit")
            seq += 1
            cmds.append((t + cmd_latency, protocol.encode_actions(seq, actions)))
            log.append({"t": round(t, 3), "cars": [tuple(c) for c in core.cars],
                        "obj": tuple(core.obj), "objs": [tuple(o) for o in core.objs],
                        "actions": actions, "modes": info.get("modes"),
                        "track": info.get("track")})
            if info.get("finished"):
                return result(True, "Held at goal")
            next_ctl += period
        while cmds and cmds[0][0] <= t:
            line = cmds.popleft()[1]
            for r in core.receivers:
                r.handle(line, t * 1000)
        core.tick_watchdogs(t * 1000)
        core.step(dt)
        t += dt
    return result(False, "Time limit reached")
