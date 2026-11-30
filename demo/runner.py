"""
runner.py - the live demo loop and the setup checks. Works the same with real
cars (links.BleDirectLink + phone) or the simulator (sim.SimWorld).

    runner = DemoRunner(link, tracker, params)
    await runner.wait_for_camera()
    report = await runner.check_car(0)       # right car? turns the right way? arrow forward?
    goal = await runner.teach_goal()         # put the Target marker at the destination
    result = await runner.run(goal)          # push until the object is held at the goal
"""
from __future__ import annotations

import asyncio
import inspect
import math
import time
from typing import Callable, Optional

import _paths  # noqa: F401
import protocol
from controller import FWD, ROT_L, DemoBrain, PushParams, wrap
from scene import Frame, Tracker

PERIOD = 0.14          # command cadence, same as the trained policy's step


class DemoRunner:
    def __init__(self, link, tracker: Tracker, params: PushParams, period: float = PERIOD) -> None:
        self.link, self.tracker, self.params, self.period = link, tracker, params, period
        self.n = link.n_bots
        self.seq = int(time.time()) % protocol.SEQ_MOD
        self.log: list[dict] = []
        self._stop_requested = False
        self._update_task: Optional[asyncio.Task] = None

    # -- sending -----------------------------------------------------------
    async def send(self, actions) -> None:
        self.seq += 1
        await self.link.send_line(protocol.encode_actions(self.seq, list(actions)))

    async def hold(self, actions, seconds: float) -> None:
        """Repeat `actions` at the command cadence for `seconds`, then stop."""
        t_next = time.monotonic()
        t_end = t_next + seconds
        while time.monotonic() < t_end:
            await self.send(actions)
            t_next += self.period
            await asyncio.sleep(max(0.0, t_next - time.monotonic()))
        await self.send([0] * self.n)

    async def stop_cars(self) -> None:
        try:
            await self.send([0] * self.n)
            await self.link.send_line(protocol.STOP_ALL)
        except Exception:                              # noqa: BLE001 - best effort
            pass

    def request_stop(self) -> None:
        """Ask a running run() to stop at its next step."""
        self._stop_requested = True

    # -- observing ---------------------------------------------------------
    async def wait_for_camera(self, timeout: float = 180.0) -> bool:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.tracker.age() < 0.5:
                return True
            await asyncio.sleep(0.2)
        return False

    async def frames(self, seconds: float) -> list[Frame]:
        got: list[Frame] = []
        self.tracker.add_listener(got.append)
        try:
            await asyncio.sleep(seconds)
        finally:
            self.tracker._listeners.remove(got.append)
        return got

    async def snapshot(self, seconds: float = 0.6) -> dict:
        """Average pose of every car (and the target) over `seconds`.
        {'cars': {i: (x, y, heading)}, 'target': (x, y) or None, 'frames': k}"""
        frames = await self.frames(seconds)
        cars = {}
        for i in range(self.n):
            poses = [f.robots[i] for f in frames if i < len(f.robots) and f.robots[i] is not None]
            if len(poses) >= max(2, 0.3 * len(frames)):
                cars[i] = (sum(p.x for p in poses) / len(poses), sum(p.y for p in poses) / len(poses),
                           math.atan2(sum(math.sin(p.heading) for p in poses),
                                      sum(math.cos(p.heading) for p in poses)))
        tg = [f.target for f in frames if f.target is not None]
        target = (sum(t[0] for t in tg) / len(tg), sum(t[1] for t in tg) / len(tg)) if tg else None
        return {"cars": cars, "target": target, "frames": len(frames)}

    async def teach_goal(self, seconds: float = 1.5) -> Optional[tuple[float, float]]:
        """Average position of the Target marker = the destination."""
        return (await self.snapshot(seconds))["target"]

    # -- per-car check -------------------------------------------------------
    async def check_car(self, i: int, arrow_cm: Optional[float] = None) -> dict:
        """Rotate car i left briefly, then drive it forward briefly, and watch.
        Checks: the right car moved (NAMES order vs. arrow colours), rotate-left
        really turns counter-clockwise, the arrow points forward; measures
        turn rate and speed. Needs ~20 cm clear around the car."""
        rep = {"car": i, "ok": False, "problems": []}
        before = await self.snapshot()
        if i not in before["cars"]:
            rep["problems"].append(f"Marker not detected (page 'Bot {i + 1} arrow')")
            return rep
        acts = [0] * self.n
        acts[i] = ROT_L
        t_turn = 3 * self.period
        await self.hold(acts, t_turn)
        await asyncio.sleep(0.5)
        mid = await self.snapshot()
        turned = {j: wrap(mid["cars"][j][2] - before["cars"][j][2])
                  for j in before["cars"] if j in mid["cars"]}
        if i not in turned:
            rep["problems"].append("Marker lost during rotation")
            return rep
        rep["turned_deg"] = round(math.degrees(turned[i]), 1)
        others = [j for j, a in turned.items() if j != i and abs(a) > math.radians(15)]
        if abs(turned[i]) < math.radians(15):
            if others:
                rep["problems"].append(f"Car {others[0]} responded instead: NAMES order does not match "
                                       "the marker colours")
            else:
                rep["problems"].append("No rotation detected: check power, firmware and robot ID display")
            return rep
        if others:
            rep["problems"].append(f"Car {others[0]} also rotated: duplicate robot ID")
        rep["turn_left_ok"] = turned[i] > 0
        rep["turn_rate"] = round(abs(turned[i]) / t_turn, 2)

        acts[i] = FWD
        t_fwd = 4 * self.period
        await self.hold(acts, t_fwd)
        await asyncio.sleep(0.5)
        after = await self.snapshot()
        if i not in after["cars"]:
            rep["problems"].append("Marker lost during forward motion")
            return rep
        (x0, y0, h0), (x1, y1, _) = mid["cars"][i], after["cars"][i]
        unit = self.tracker.arrow_len or 1.0
        along = (x1 - x0) * math.cos(h0) + (y1 - y0) * math.sin(h0)
        if math.hypot(x1 - x0, y1 - y0) < 0.2 * unit:
            rep["problems"].append("No forward motion detected")
            return rep
        rep["arrow_forward_ok"] = along > 0
        rep["speed_cl"] = round(abs(along) / unit / t_fwd, 2)
        if arrow_cm:
            rep["speed_cm_s"] = round(rep["speed_cl"] * arrow_cm, 1)
        rep["ok"] = not rep["problems"]
        return rep

    def apply_checks(self, reports: list[dict]) -> list[str]:
        """Fold car-check results into the controller parameters."""
        notes = []
        good = [r for r in reports if "turn_left_ok" in r]
        if good:
            flips = [not r["turn_left_ok"] for r in good]
            if all(flips):
                self.params.turn_flip = True
                notes.append("Turn direction reversed on all cars; corrected in software (turn_flip)")
            elif any(flips):
                notes.append("Turn direction reversed on car(s) "
                             f"{[r['car'] for r in good if not r['turn_left_ok']]} only; check firmware")
            else:
                self.params.turn_flip = False
            rates = [r["turn_rate"] for r in good if 0.5 < r["turn_rate"] < 10]
            if rates:
                self.params.turn_rate = sum(rates) / len(rates)
                notes.append(f"Mean turn rate: {self.params.turn_rate:.2f} rad/s")
        for r in reports:
            if r.get("arrow_forward_ok") is False:
                self.params.heading_offset[r["car"]] = math.pi
                notes.append(f"Car {r['car']}: marker reversed; heading corrected by 180°")
            elif r.get("arrow_forward_ok"):
                self.params.heading_offset.pop(r["car"], None)
        speeds = [r["speed_cl"] for r in reports if 0.2 < r.get("speed_cl", 0) < 8]
        if speeds:
            self.params.speed = sum(speeds) / len(speeds)
            notes.append(f"Mean speed: {self.params.speed:.2f} car lengths/s")
        return notes

    # -- the demo ------------------------------------------------------------
    async def run(self, goal: tuple[float, float], seconds: float = 180.0,
                  on_update: Optional[Callable] = None, update_every: float = 0.5) -> dict:
        """Push the object to `goal` (view units) until it is held there,
        `seconds` pass, or request_stop(). Always stops the cars at the end.
        on_update(runner, frame, info) is called ~every update_every s; it may
        be async and is run in the background so it never delays commands."""
        self._stop_requested = False
        self.log = []
        brain = DemoBrain(self.n, self.params, goal)
        t0 = time.monotonic()
        t_next, last_upd = t0, -math.inf
        info: dict = {}
        result = {"success": False, "reason": "Time limit reached"}
        try:
            while True:
                now = time.monotonic()
                if self._stop_requested:
                    result["reason"] = "Stopped by request"
                    break
                if now - t0 > seconds:
                    break
                frame = self.tracker.latest
                actions, info = brain.decide(frame, self.tracker.arrow_len, now)
                await self.send(actions)
                self.log.append({
                    "t": round(now - t0, 3),
                    "cars": [None if frame is None or i >= len(frame.robots) or frame.robots[i] is None
                             else (frame.robots[i].x, frame.robots[i].y, frame.robots[i].heading)
                             for i in range(self.n)],
                    "target": None if frame is None else frame.target,
                    "actions": list(actions), "modes": list(info.get("modes", [])),
                    "status": info.get("status", "")})
                if on_update and now - last_upd >= update_every:
                    last_upd = now
                    self._schedule_update(on_update, frame, info)
                if info.get("finished"):
                    result = {"success": True, "reason": "Object held at goal"}
                    break
                t_next += self.period
                await asyncio.sleep(max(0.0, t_next - time.monotonic()))
        finally:
            await self.stop_cars()
        result.update(seconds=round(time.monotonic() - t0, 1), steps=len(self.log),
                      last_status=info.get("status", ""))
        if on_update:
            self._schedule_update(on_update, self.tracker.latest, {**info, "result": result})
            if self._update_task:
                await self._update_task
        return result

    def _schedule_update(self, fn, frame, info) -> None:
        if self._update_task is not None and not self._update_task.done():
            return                                     # previous update still drawing: skip
        out = fn(self, frame, info)
        if inspect.isawaitable(out):
            self._update_task = asyncio.ensure_future(out)
