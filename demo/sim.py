"""
sim.py - simulated cars, object and phone camera, for running the demo with
no hardware.

SimCore      kinematic world in metres. Cars move like the trained policy's
             simulator (arena.py): forward 0.20 m/s, turning 3 rad/s, arcs do
             both, reverse at 0.65x. Cars are discs that push a round object.
             Each car obeys a protocol.BotReceiver, i.e. the real firmware's
             command rules (IDs, sequence numbers, 300 ms watchdog).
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

import _paths  # noqa: F401  (puts ../comms on sys.path)
import links
import protocol
from controller import DemoBrain, PushParams
from scene import ASPECT, Tracker, view_to_byte

STOP, FWD, ROT_L, ROT_R, FWD_L, FWD_R, REV = range(7)


class SimCore:
    def __init__(self, n_cars: int, seed: int = 0, *, view_h: float = 1.2,
                 arrow_len: float = 0.09, car_radius: float = 0.05, obj_radius: float = 0.07,
                 speed: float = 0.20, turn_rate: float = 3.0,
                 pos_noise: float = 0.003, heading_noise_deg: float = 2.0, dropout: float = 0.02,
                 cars: Optional[list] = None, obj: Optional[tuple] = None,
                 motor_flip: bool = False, arrow_backwards: tuple = ()) -> None:
        self.n = n_cars
        self.rng = random.Random(seed)
        self.view_h, self.view_w = view_h, view_h * ASPECT
        self.arrow_len, self.car_r, self.obj_r = arrow_len, car_radius, obj_radius
        self.speed, self.turn_rate = speed, turn_rate
        self.pos_noise, self.heading_noise = pos_noise, math.radians(heading_noise_deg)
        self.dropout = dropout
        self.motor_flip = motor_flip                 # simulate rotate-left turning clockwise
        self.arrow_backwards = set(arrow_backwards)  # simulate a triangle stuck on backwards
        self.receivers = [protocol.BotReceiver() for _ in range(n_cars)]
        m = 0.15
        self.obj = list(obj) if obj else [self.rng.uniform(0.35, self.view_w - 0.35),
                                          self.rng.uniform(0.3, view_h - 0.3)]
        self.cars = []                               # [x, y, heading]
        for k in range(n_cars):
            if cars:
                self.cars.append(list(cars[k]))
                continue
            for _ in range(200):
                c = [self.rng.uniform(m, self.view_w - m), self.rng.uniform(m, view_h - m),
                     self.rng.uniform(-math.pi, math.pi)]
                if (math.dist(c[:2], self.obj) > self.obj_r + self.car_r + 0.05 and
                        all(math.dist(c[:2], o[:2]) > 2.5 * self.car_r for o in self.cars)):
                    break
            self.cars.append(c)

    # -- physics -----------------------------------------------------------
    def step(self, dt: float) -> None:
        for c, r in zip(self.cars, self.receivers):
            a = r.action
            if self.motor_flip:
                a = {ROT_L: ROT_R, ROT_R: ROT_L, FWD_L: FWD_R, FWD_R: FWD_L}.get(a, a)
            steer = 1 if a in (ROT_L, FWD_L) else -1 if a in (ROT_R, FWD_R) else 0
            c[2] = (c[2] + steer * self.turn_rate * dt + math.pi) % (2 * math.pi) - math.pi
            v = self.speed if a in (FWD, FWD_L, FWD_R) else -0.65 * self.speed if a == REV else 0.0
            c[0] += v * dt * math.cos(c[2])
            c[1] += v * dt * math.sin(c[2])
        for _ in range(2):                           # resolve contacts
            for c in self.cars:                      # car pushes object
                dx, dy = self.obj[0] - c[0], self.obj[1] - c[1]
                d = math.hypot(dx, dy)
                over = self.car_r + self.obj_r - d
                if over > 0 and d > 1e-9:
                    self.obj[0] += over * dx / d
                    self.obj[1] += over * dy / d
            for i in range(self.n):                  # cars don't overlap
                for j in range(i + 1, self.n):
                    a, b = self.cars[i], self.cars[j]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    d = math.hypot(dx, dy)
                    over = 2 * self.car_r - d
                    if over > 0 and d > 1e-9:
                        a[0] -= over / 2 * dx / d; a[1] -= over / 2 * dy / d
                        b[0] += over / 2 * dx / d; b[1] += over / 2 * dy / d

    def tick_watchdogs(self, now_ms: float) -> None:
        for r in self.receivers:
            r.tick(now_ms)

    # -- camera ------------------------------------------------------------
    def _inside(self, x: float, y: float) -> bool:
        return 0 <= x <= self.view_w and 0 <= y <= self.view_h

    def to_view(self, x: float, y: float) -> tuple[float, float]:
        return x / self.view_h, y / self.view_h

    def packet(self, n_page: Optional[int] = None) -> bytes:
        """What the arrow page would send right now."""
        n_page = n_page or self.n
        g = self.rng.gauss
        nv = [255, 255]
        out_t = nv
        if self._inside(*self.obj) and self.rng.random() >= self.dropout:
            out_t = list(view_to_byte(*self.to_view(self.obj[0] + g(0, self.pos_noise),
                                                    self.obj[1] + g(0, self.pos_noise))))
        rears, fronts = [], []
        for k in range(n_page):
            if k >= self.n:
                rears += nv; fronts += nv
                continue
            x, y, h = self.cars[k]
            if not self._inside(x, y) or self.rng.random() < self.dropout:
                rears += nv; fronts += nv
                continue
            x, y = x + g(0, self.pos_noise), y + g(0, self.pos_noise)
            h += g(0, self.heading_noise) + (math.pi if k in self.arrow_backwards else 0.0)
            hx, hy = math.cos(h) * self.arrow_len / 2, math.sin(h) * self.arrow_len / 2
            rears += view_to_byte(*self.to_view(x - hx, y - hy))
            fronts += view_to_byte(*self.to_view(x + hx, y + hy))
        return bytes([n_page, *out_t, *rears, *fronts])

    def object_view(self) -> tuple[float, float]:
        return self.to_view(*self.obj)

    def move_object(self, x_view: float, y_view: float) -> None:
        self.obj = [x_view * self.view_h, y_view * self.view_h]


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
        self._tasks = [asyncio.create_task(self._physics()), asyncio.create_task(self._camera())]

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

    async def send_line(self, line: str) -> None:
        asyncio.get_running_loop().call_later(self.cmd_latency, self._deliver, line)

    def _deliver(self, line: str) -> None:
        now = time.monotonic() * 1000
        for r in self.core.receivers:
            reply = r.handle(line, now)
            if reply:
                asyncio.get_running_loop().call_later(self.cmd_latency, self._emit, reply)


def simulate(core: SimCore, params: PushParams, goal: tuple[float, float], seconds: float = 120,
             period: float = 0.14, cam_period: float = 0.08, cam_latency: float = 0.07,
             cmd_latency: float = 0.015, dt: float = 0.01, smooth: int = 1) -> dict:
    """Run camera -> brain -> protocol -> cars -> physics in simulated time."""
    tracker = Tracker(smooth=smooth)
    brain = DemoBrain(core.n, params, goal)
    for i, r in enumerate(core.receivers):
        r.handle(protocol.encode_assign(i), 0)
    cams: deque = deque()
    cmds: deque = deque()
    log = []
    t = next_cam = next_ctl = 0.0
    seq = 0
    info = {}
    while t < seconds:
        if t >= next_cam:
            cams.append((t + cam_latency, core.packet()))
            next_cam += cam_period
        while cams and cams[0][0] <= t:
            tracker.on_packet(cams.popleft()[1], t)
        if t >= next_ctl:
            actions, info = brain.decide(tracker.latest, tracker.arrow_len, t)
            seq += 1
            cmds.append((t + cmd_latency, protocol.encode_actions(seq, actions)))
            log.append({"t": round(t, 3), "cars": [tuple(c) for c in core.cars],
                        "obj": tuple(core.obj), "actions": actions, "modes": info.get("modes")})
            if info.get("finished"):
                return {"success": True, "time": t, "log": log, "info": info}
            next_ctl += period
        while cmds and cmds[0][0] <= t:
            line = cmds.popleft()[1]
            for r in core.receivers:
                r.handle(line, t * 1000)
        core.tick_watchdogs(t * 1000)
        core.step(dt)
        t += dt
    return {"success": False, "time": t, "log": log, "info": info}
