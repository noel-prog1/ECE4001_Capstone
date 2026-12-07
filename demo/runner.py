"""
runner.py - the live demo loop and the setup checks. Works the same with real
cars (links.BleDirectLink + phone) or the simulator (sim.SimWorld).

    runner = DemoRunner(link, tracker, params, sensors=CarSensors(n, Telemetry(link)))
    await runner.wait_for_camera()
    report = await runner.check_car(0)       # right car? turns the right way? arrow forward?
    comp = await runner.calibrate_compasses()  # compass of every car, zeroed to the camera
    goal = await runner.teach_goal()         # put the Target marker at the destination
    result = await runner.run(goal)          # push until the object is held at the goal

(calibrate_camera() learns the camera's tilt from a short drive; it was
unreliable on the real setup and is not used by the notebook.)

Positions handed to the controller are FLOOR coordinates (perspective removed
once calibrated); the goal is stored in IMAGE coordinates so it stays put if
the calibration is refined later.
"""
from __future__ import annotations

import asyncio
import inspect
import math
import time
from typing import Callable, Optional

import _paths  # noqa: F401
import protocol
from controller import FLIP, FWD, REV, ROT_L, ROT_R, DemoBrain, PushParams, SpinWatch, drive_to, wrap
from scene import Frame, Tracker
from sensors import Compass, circ_mean

PERIOD = 0.14          # command cadence, same as the trained policy's step
DESIGN_SPEED_CM_S = 20.0   # the speeds the controller (and the trained policy's simulator) assume
DESIGN_TURN_RATE = 3.0


class DemoRunner:
    def __init__(self, link, tracker: Tracker, params: PushParams, period: float = PERIOD,
                 sensors=None) -> None:
        """sensors: a sensors.CarSensors (compass + ultrasonic telemetry), or None."""
        self.link, self.tracker, self.params, self.period = link, tracker, params, period
        self.sensors = sensors
        self.assign: Optional[list] = None      # one object per car: car i pushes object assign[i]
        self.n = link.n_bots
        self.seq = int(time.time()) % protocol.SEQ_MOD
        self.log: list[dict] = []
        self.edge_insets = [0.0] * 4           # learned keep-out per picture edge, kept all session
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
        mean = lambda pts: (sum(t[0] for t in pts) / len(pts), sum(t[1] for t in pts) / len(pts)) if pts else None
        m = max((len(f.objects) for f in frames if f.objects is not None), default=0)
        img_objects = [mean([f.img_objects[k] for f in frames
                             if f.img_objects is not None and k < len(f.img_objects) and f.img_objects[k] is not None])
                       for k in range(m)]
        return {"cars": cars, "frames": len(frames),
                "target": mean([f.target for f in frames if f.target is not None]),
                "img_target": mean([f.img_target for f in frames if f.img_target is not None]),
                "img_objects": img_objects}

    async def teach_goal(self, seconds: float = 1.5) -> Optional[tuple[float, float]]:
        """Average position of the Target marker = the destination (IMAGE
        coordinates). With one object per car: of Object 1 (or the first object
        seen)."""
        snap = await self.snapshot(seconds)
        if snap["img_target"] is not None:
            return snap["img_target"]
        return next((o for o in snap["img_objects"] if o is not None), None)

    # -- camera calibration --------------------------------------------------
    CAL_POINTS = [(0.42, 0.28), (0.92, 0.28), (0.92, 0.62), (0.42, 0.62), (0.67, 0.45)]

    async def _drive_to(self, i: int, target_img, timeout: float) -> bool:
        """Drive car i to a point given in IMAGE coordinates; False if it is lost or slow."""
        t_end = time.monotonic() + timeout
        t_next, last_seen = time.monotonic(), time.monotonic()
        while time.monotonic() < t_end:
            f = self.tracker.latest
            r = f.robots[i] if f is not None and i < len(f.robots) else None
            unit = self.tracker.arrow_len or 0.07
            acts = [0] * self.n
            if r is None:
                if time.monotonic() - last_seen > 1.0:
                    await self.send(acts)
                    return False
            else:
                last_seen = time.monotonic()
                tx, ty = self.tracker.to_floor(target_img)
                if math.hypot(tx - r.x, ty - r.y) < 0.6 * unit:
                    await self.send(acts)
                    return True
                a = drive_to(r.x, r.y, r.heading + self.params.heading_offset.get(i, 0.0),
                             tx, ty, self.params.rotate_deg, self.params.arc_deg)
                acts[i] = FLIP.get(a, a) if self.params.turn_flip else a
            await self.send(acts)
            t_next += self.period
            await asyncio.sleep(max(0.0, t_next - time.monotonic()))
        await self.send([0] * self.n)
        return False

    async def calibrate_camera(self, cars=None, points=None, on_progress=None,
                               timeout_per_point: float = 8.0) -> dict:
        """Learn the camera's tilt. Each car drives to a few points spread over
        the picture and turns a full circle at each, so its (known, constant)
        arrow length is seen at many places and in every direction; then the
        perspective is fitted from all sightings. Needs the whole picture clear."""
        pts = points or self.CAL_POINTS
        spin = 2 * math.pi / max(self.params.turn_rate, 0.5)
        reached_total = tried = 0
        for i in (range(self.n) if cars is None else cars):
            seen = await self.snapshot(0.6)
            if i not in seen["cars"]:
                if on_progress:
                    on_progress(f"car {i}: marker not visible; skipped")
                continue
            for k in range(len(pts)):
                target = pts[(k + i) % len(pts)]              # cars start at different points
                reached = await self._drive_to(i, target, timeout_per_point)
                tried += 1
                reached_total += reached
                if on_progress:
                    on_progress(f"car {i}: point {k + 1}/{len(pts)} {'reached' if reached else 'skipped'}")
                acts = [0] * self.n
                acts[i] = FLIP.get(ROT_L, ROT_L) if self.params.turn_flip else ROT_L
                await self.hold(acts, spin)
        await self.stop_cars()
        if tried == 0 or reached_total < max(3, tried // 2):
            return {"accepted": False, "reason": f"only {reached_total} of {tried} calibration points "
                    "reached; resolve car verification problems (or make room) and re-run"}
        return self.tracker.recalibrate()

    # -- per-car check -------------------------------------------------------
    async def _watch(self, i: int, action: int, seconds: float) -> list[Frame]:
        """Hold the RAW action (no turn_flip) on car i, let it settle, return the frames."""
        acts = [0] * self.n
        acts[i] = action
        frames: list[Frame] = []
        self.tracker.add_listener(frames.append)
        try:
            await self.hold(acts, seconds)
            await asyncio.sleep(0.5)
        finally:
            self.tracker._listeners.remove(frames.append)
        return frames

    @staticmethod
    def _turned(frames: list[Frame], j: int) -> Optional[float]:
        """Total rotation of car j over the frames, added up frame to frame (so
        it cannot wrap around), ignoring front/back flips; None if rarely seen."""
        hs = [f.robots[j].heading for f in frames if j < len(f.robots) and f.robots[j] is not None]
        if len(hs) < 3:
            return None
        total = 0.0
        for a, b in zip(hs, hs[1:]):
            d = wrap(b - a)
            if abs(d) > math.radians(100):                # a flip the tracker did not catch
                d = wrap(d + math.pi)
            total += d
        return total

    @staticmethod
    def _moved(frames: list[Frame], j: int, start) -> Optional[tuple[float, float]]:
        """(along, across) displacement of car j relative to its start pose."""
        pts = [f.robots[j] for f in frames if j < len(f.robots) and f.robots[j] is not None]
        if len(pts) < 3:
            return None
        x0, y0, h0 = start
        end = pts[-3:]
        x1 = sorted(p.x for p in end)[1]
        y1 = sorted(p.y for p in end)[1]
        dx, dy = x1 - x0, y1 - y0
        return dx * math.cos(h0) + dy * math.sin(h0), -dx * math.sin(h0) + dy * math.cos(h0)

    async def check_car(self, i: int, arrow_cm: Optional[float] = None) -> dict:
        """Turn car i left then right, drive it forward then back, and watch.
        Checks: the right car moved (NAMES order vs. marker colours), rotate-left
        turns anticlockwise, the marker points forward. Each direction is
        cross-checked by its opposite, so one bad reading cannot flip a setting.
        Measures turn rate and speed; reports how often the marker was read back
        to front. Needs ~20 cm clear around the car."""
        rep = {"car": i, "ok": False, "problems": [], "warnings": []}
        before = await self.snapshot()
        if before["frames"] == 0:
            rep["problems"].append("No camera data: the phone page stopped sending (keep it open, in front, "
                                   "and connected)")
            return rep
        if i not in before["cars"]:
            rep["problems"].append(f"Marker not detected (page 'Bot {i + 1} arrow')")
            return rep
        t_turn = 3 * self.period
        fl = await self._watch(i, ROT_L, t_turn)
        fr = await self._watch(i, ROT_R, t_turn)
        left, right = self._turned(fl, i), self._turned(fr, i)
        if left is None or right is None:
            rep["problems"].append("Marker lost during rotation")
            return rep
        rep["turned_deg"] = (round(math.degrees(left)), round(math.degrees(right)))
        min_turn = math.radians(15)
        others = [j for j in range(self.n) if j != i and abs(self._turned(fl, j) or 0.0) > min_turn]
        if abs(left) < min_turn and abs(right) < min_turn:
            if others:
                rep["problems"].append(f"Car {others[0]} responded instead: NAMES order does not match "
                                       "the marker colours")
            else:
                rep["problems"].append("No rotation detected: check power, firmware and robot ID display")
            return rep
        if others:
            rep["problems"].append(f"Car {others[0]} also rotated: duplicate robot ID")
        if left * right < 0 and min(abs(left), abs(right)) >= min_turn:
            rep["turn_left_ok"] = left > 0
            rep["turn_rate"] = round((abs(left) + abs(right)) / 2 / t_turn, 2)
        else:
            rep["problems"].append(f"Turn readings disagree (left {math.degrees(left):.0f}°, right "
                                   f"{math.degrees(right):.0f}°): the marker must be flat and clearly tapered")
            return rep

        t_fwd = 4 * self.period
        start = await self.snapshot(0.4)
        if i not in start["cars"]:
            rep["problems"].append("Marker lost after rotation")
            return rep
        ff = await self._watch(i, FWD, t_fwd)
        mid = await self.snapshot(0.4)
        fb = await self._watch(i, REV, t_fwd)
        fwd = self._moved(ff, i, start["cars"][i])
        back = self._moved(fb, i, mid["cars"][i]) if i in mid["cars"] else None
        unit = self.tracker.arrow_len or 1.0
        if fwd is None:
            rep["problems"].append("Marker lost during forward motion")
            return rep
        along, across = fwd
        if math.hypot(along, across) < 0.2 * unit:
            rep["problems"].append("No forward motion detected")
            return rep
        if back is not None and math.hypot(*back) > 0.2 * unit and along * back[0] > 0:
            rep["problems"].append("Forward and reverse were seen moving the same way: "
                                   "the marker must be flat and clearly tapered")
            return rep
        rep["arrow_forward_ok"] = along > 0
        if abs(across) > 0.7 * math.hypot(along, across):
            rep["warnings"].append("The car moved sideways relative to its marker: align the triangle "
                                   "with the car's direction of travel")
        rep["speed_cl"] = round(abs(along) / unit / t_fwd, 2)
        if arrow_cm:
            rep["speed_cm_s"] = round(rep["speed_cl"] * arrow_cm, 1)
            fast = max(rep["speed_cm_s"] / DESIGN_SPEED_CM_S, rep["turn_rate"] / DESIGN_TURN_RATE)
            if fast > 1.6:
                rep["warnings"].append(
                    f"About {fast:.1f}x faster than the controller's design speed "
                    f"({DESIGN_SPEED_CM_S:.0f} cm/s, {DESIGN_TURN_RATE:.0f} rad/s). For finer control, in "
                    f"cutebot_ble.ts multiply FWD by about {DESIGN_SPEED_CM_S / rep['speed_cm_s']:.2f} and "
                    f"SPIN by about {DESIGN_TURN_RATE / rep['turn_rate']:.2f}, then re-flash")
        flips = self.tracker.flip_rate(i)
        rep["flip_rate"] = round(flips, 2)
        if flips > 0.05:
            rep["warnings"].append(f"Marker read back to front in {flips:.0%} of frames (corrected "
                                   "automatically); a flat, clearly tapered triangle is more reliable")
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

    # -- compass calibration ---------------------------------------------------
    NO_READINGS = ("No sensor readings: flash the current firmware. If the car's display shows a game or "
                   "scrolling text, tilt the car until the screen fills (its own compass calibration).")

    async def _stop_readings(self, cars) -> dict:
        """Once the cars have stopped: each car's mean magnetic field and, if the
        camera sees it, its heading."""
        await asyncio.sleep(0.35)
        t0 = time.monotonic()
        frames = await self.frames(0.45)
        out = {}
        for i in cars:
            got = self.sensors.window(i, t0)
            cam = [f.robots[i].heading + self.params.heading_offset.get(i, 0.0)
                   for f in frames if i < len(f.robots) and f.robots[i] is not None]
            out[i] = ([sum(s.mag[a] for s in got) / len(got) for a in range(3)] if got else None,
                      circ_mean(cam) if len(cam) >= 3 else None)
        return out

    async def calibrate_compasses(self, cars=None, on_progress: Optional[Callable] = None,
                                  max_stops: int = 45) -> list[dict]:
        """Turn the cars anticlockwise in short steps, all at once. At each stop
        (motors off: running motors shift the field) record every car's magnetic
        field and, where the camera sees it, its heading. Fits each car's
        compass from the field readings and sets its zero from the camera
        (back-to-front marker readings are left out). A car whose steps are too
        small gets longer pulses, so any SPIN setting works. Stops each car
        after about 1.25 turns with no direction more than 50 degrees from a
        reading. on_progress(text) is called after every stop."""
        S = self.sensors
        cars = list(range(self.n)) if cars is None else list(cars)
        rot = FLIP[ROT_L] if self.params.turn_flip else ROT_L       # physically anticlockwise
        st = {i: {"mags": [], "cams": [], "pulse": self.period, "done": False, "problem": None,
                  "probe": {}} for i in cars}
        first = await self._stop_readings(cars)
        for i in cars:
            if first[i][0] is None:
                st[i].update(problem=self.NO_READINGS, done=True)
            else:
                st[i]["mags"].append(first[i][0])
                st[i]["cams"].append(first[i][1])
        for _ in range(max_stops):
            active = [i for i in cars if not st[i]["done"]]
            if not active:
                break
            ticks = {i: max(1, round(st[i]["pulse"] / self.period)) for i in active}
            for k in range(max(ticks.values())):
                await self.send([rot if i in ticks and k < ticks[i] else 0 for i in range(self.n)])
                await asyncio.sleep(self.period)
            await self.send([0] * self.n)
            got = await self._stop_readings(active)
            for i in active:
                s = st[i]
                mag, cam = got[i]
                if mag is None:
                    s.update(problem=self.NO_READINGS, done=True)
                    continue
                moved = math.dist(mag, s["mags"][-1])              # uT; ~6 uT = about 15 degrees
                if moved < 6.0:
                    if s["pulse"] >= 1.0:
                        s.update(problem="Not turning, even with 1 s pulses: raise SPIN in the firmware",
                                 done=True)
                        continue
                    s["pulse"] = min(1.0, s["pulse"] * 2)
                if moved > 25.0:
                    s["pulse"] = max(self.period, s["pulse"] / 2)
                if moved >= 2.0:
                    s["mags"].append(mag)
                    s["cams"].append(cam)
                if len(s["mags"]) >= 8:
                    s["probe"] = Compass().fit_spin(s["mags"])
                gap, turns = s["probe"].get("max_gap_deg", 360), s["probe"].get("turns", 0)
                if turns >= 1.25 and (len(s["mags"]) >= 12 and gap <= 50 or len(s["mags"]) >= 20 and gap <= 75):
                    s["done"] = True
            if on_progress:
                on_progress("  \n".join(
                    f"Car {i}: " + (st[i]["problem"] or ("done" if st[i]["done"] else "turning") +
                                    f", {len(st[i]['mags'])} readings, about "
                                    f"{st[i]['probe'].get('turns', 0):.2f} of 1.25 turns") for i in cars))
        await self.send([0] * self.n)
        reports = []
        for i in cars:
            s = st[i]
            rep = {"car": i, "stops": len(s["mags"])}
            if s["problem"]:
                rep["problem"] = s["problem"]
            elif not s["done"]:
                rep["problem"] = "Not all directions were covered; run the calibration again"
            if "problem" in rep:
                reports.append(rep)
                continue
            fit = S.compass[i].fit_spin(s["mags"], turning_left=True)
            rep.update(fit)
            if "problem" not in fit:
                pairs = [(m, c) for m, c in zip(s["mags"], s["cams"]) if c is not None]
                if len(pairs) >= 6:
                    al = S.compass[i].align([m for m, _ in pairs], [c for _, c in pairs], reject_deg=45)
                    S.set_offset(i, al["offset"])
                    rep.update(camera_rms_deg=al["rms_deg"], camera_max_deg=al["max_deg"],
                               camera_pairs=len(pairs), camera_rejected=al["rejected"])
                else:
                    rep["note"] = ("The camera saw the car at too few stops; its compass zero is set "
                                   "from the first straight drives instead")
            reports.append(rep)
        return reports

    # -- the demo ------------------------------------------------------------
    async def run(self, goal: Optional[tuple[float, float]], seconds: float = 180.0,
                  on_update: Optional[Callable] = None, update_every: float = 0.5) -> dict:
        """Push the object to `goal` (IMAGE coordinates) until it is held there,
        `seconds` pass, or request_stop(). Use None to follow the live goal marker.
        Always stops the cars at the end.
        on_update(runner, frame, info) is called ~every update_every s; it may
        be async and is run in the background so it never delays commands."""
        self._stop_requested = False
        self.log = []
        S = self.sensors
        brain = self.brain = DemoBrain(self.n, self.params, goal, insets=self.edge_insets, sensors=S,
                                       assign=self.assign)
        t0 = time.monotonic()
        t_next, last_upd, last_keep = t0, -math.inf, t0
        info: dict = {}
        spin = SpinWatch(self.n, self.params.max_spin_s)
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
                actions, info = brain.decide(self.tracker, now)
                stalled = spin.update(actions, now)
                if stalled is not None:
                    result["reason"] = f"Car {stalled} exceeded the continuous rotation limit"
                    break
                await self.send(actions)
                entry = {
                    "t": round(now - t0, 3),
                    "cars": [None if frame is None or i >= len(frame.robots) or frame.robots[i] is None
                             else (frame.robots[i].x, frame.robots[i].y, frame.robots[i].heading)
                             for i in range(self.n)],
                    "target": None if frame is None else frame.target,
                    "objects": None if frame is None or frame.objects is None else list(frame.objects),
                    "goal": info.get("goal"), "track": list(info.get("track", [])),
                    "actions": list(actions), "modes": list(info.get("modes", [])),
                    "status": info.get("status", "")}
                if S is not None:
                    hn = [S.heading_now(i, now, brain.ctrl.moving_at(i, now)) for i in range(self.n)]
                    entry.update(compass=[None if h is None else round(h[0], 3) for h in hn],
                                 sonar_cm=[S.sonar_gap_cm(i, now) for i in range(self.n)],
                                 object_track=info.get("object_track"))
                    if now - last_keep > 2.0:
                        last_keep = now
                        await S.keep_alive(self.link, now)
                self.log.append(entry)
                if on_update and now - last_upd >= update_every:
                    last_upd = now
                    self._schedule_update(on_update, frame, info)
                if info.get("finished"):
                    result = {"success": True,
                              "reason": "Objects held at goal" if info.get("objects") else "Object held at goal"}
                    break
                t_next += self.period
                await asyncio.sleep(max(0.0, t_next - time.monotonic()))
        finally:
            await self.stop_cars()
        result.update(seconds=round(time.monotonic() - t0, 1), steps=len(self.log),
                      last_status=info.get("status", ""))
        if on_update:                                  # final picture: always shown
            if self._update_task is not None and not self._update_task.done():
                await self._update_task
            self._update_task = None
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
