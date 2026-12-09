"""Hardware-free tests for the demo.   cd demo && python -m unittest -v test_demo"""
import asyncio
import math
import random
import unittest

import _paths  # noqa: F401
import protocol
from controller import (FWD, FWD_L, REV, ROT_L, ROT_R, STOP, DemoBrain, PushController,
                        PushParams, SpinWatch, drive_to)
from runner import DemoRunner
from scene import (ASPECT, Pose, Rectifier, Tracker, ViewBounds, byte_to_view, decode_arrow_packet,
                   encode_live_goal_packet, view_to_byte)
from sim import HANDHELD, TILTED, SimCore, SimWorld, simulate

# printed by the vision group's `node test_arrow.cjs --packet`: 3 bots, bot 2 hidden
NODE_PACKET = bytes([3, 32, 42, 70, 116, 255, 255, 200, 116, 87, 116, 255, 255, 183, 116])


class Decoding(unittest.TestCase):
    def test_vision_group_packet(self):
        f = decode_arrow_packet(NODE_PACKET, t=1.0)
        self.assertEqual(f.n, 3)
        self.assertIsNone(f.robots[1])
        r0, r2 = f.robots[0], f.robots[2]
        self.assertAlmostEqual(r0.heading, 0.0, places=6)            # tip to the right
        self.assertAlmostEqual(abs(r2.heading), math.pi, places=6)   # tip to the left
        self.assertAlmostEqual(r0.x, (70 + 87) / 2 / 254 * 4 / 3, places=6)
        self.assertAlmostEqual(r0.y, 1 - 116 / 254, places=6)
        self.assertAlmostEqual(f.target[0], 32 / 254 * 4 / 3, places=6)

    # printed by `node test_arrow.cjs --goal-packet`: goal, 3 objects (one hidden), bot 2 hidden
    PAGE_GOAL_PACKET = bytes([195, 191, 31, 192, 255, 255, 251, 1, 0, 192,
                              255, 255, 3, 248, 253, 255, 255, 207, 15])

    def test_live_goal_from_browser_and_unseen_car_stops_all_cars(self):
        raw = self.PAGE_GOAL_PACKET
        tracker = Tracker(smooth=3)
        tracker.on_packet(raw, 1.0)
        frame = tracker.latest
        self.assertEqual(frame.img_goal, (2 / 3, 0.5))
        self.assertEqual(frame.img_objects, [(0, 0), None, (4 / 3, 1)])
        self.assertIsNone(frame.robots[1])
        self.assertIsNone(decode_arrow_packet(raw[:-1]))
        brain = DemoBrain(3, PushParams(stop_on_lost_robot=True), None)
        actions, info = brain.decide(tracker, 1.0)
        self.assertEqual(actions, [None] * 3)                   # car 1 not seen yet: nobody moves
        self.assertIn("Robot marker missing (car 1)", info["status"])

    def test_python_encoder_matches_the_page(self):
        px = lambda x, y: (x / 320 * ASPECT, 1 - y / 240)        # page pixels (320 x 240) -> image
        raw = encode_live_goal_packet(px(160, 120), [px(0, 240), None, px(320, 0)],
                                      [px(0, 0), None, px(160, 0)], [px(320, 240), None, px(160, 240)], True)
        self.assertEqual(raw, self.PAGE_GOAL_PACKET)
        shared = encode_live_goal_packet((0.4, 0.6), [(1.0, 0.2)], [(0.1, 0.1)] * 4, [(0.2, 0.1)] * 4, False)
        self.assertLessEqual(len(shared), 20)                    # 4 cars still fit in one write
        f = decode_arrow_packet(shared)
        self.assertEqual((f.n, f.objects), (4, None))
        self.assertAlmostEqual(f.img_goal[0], 0.4, delta=0.01)
        self.assertAlmostEqual(f.target[1], 0.2, delta=0.01)

    def test_smoothing_includes_the_goal(self):
        tr = Tracker(smooth=3)
        for t, gx in ((0.0, 0.5), (0.08, 1.0), (0.16, 0.52)):   # one wild reading
            tr.on_packet(encode_live_goal_packet((gx, 0.5), [(0.3, 0.3)], [(0.1, 0.1)], [(0.2, 0.1)], False), t)
        self.assertAlmostEqual(tr.latest.img_goal[0], 0.52, delta=0.01)

    def test_live_goal_persists_and_filters_new_detections(self):
        tracker = Tracker()
        brain = DemoBrain(1, PushParams(stop_on_lost_robot=True), None)

        def update(t, goal_x, goal_y):
            coords = (goal_x, goal_y, 45, 63, 15, 63, 25, 63)
            packed = sum(value << (7 * i) for i, value in enumerate(coords))
            tracker.on_packet(bytes([0x41]) + packed.to_bytes(7, "little"), t)
            return brain.decide(tracker, t)[1]

        info = update(1.0, 127, 127)
        self.assertIn("Goal marker missing", info["status"])

        first = byte_to_view(181, 127)
        self.assertEqual(update(1.1, 90, 63)["goal"], first)
        self.assertEqual(update(1.2, 2, 2)["goal"], first)  # one false detection
        self.assertEqual(update(1.3, 90, 63)["goal"], first)
        self.assertEqual(update(2.0, 127, 127)["goal"], first)

        moved = byte_to_view(202, 121)
        update(2.1, 100, 60)
        self.assertEqual(update(2.2, 100, 60)["goal"], moved)
        self.assertEqual(update(2.3, 127, 127)["goal"], moved)
        actions, info = brain.decide(tracker, 10.0)
        self.assertEqual(actions, [None])
        self.assertIn("Camera data missing or stale", info["status"])

    def test_y_points_up(self):
        # front higher in the picture (smaller byte y) = heading +90 deg
        f = decode_arrow_packet(bytes([1, 255, 255, 100, 150, 100, 120]))
        self.assertAlmostEqual(f.robots[0].heading, math.pi / 2, places=6)
        self.assertIsNone(f.target)

    def test_roundtrip_and_malformed(self):
        self.assertEqual(view_to_byte(*byte_to_view(37, 201)), (37, 201))
        for bad in (b"", bytes([0]), bytes([5] + [0] * 30), bytes([2, 1, 2, 3])):
            self.assertIsNone(decode_arrow_packet(bad))

    def test_smoothing_calms_jitter_but_never_invents_cars(self):
        core = SimCore(1, seed=5, pos_noise=0.02, heading_noise_deg=15, dropout=0.0)
        raw, sm = Tracker(), Tracker(smooth=3)
        rx, sx = [], []
        for i in range(100):
            pkt = core.packet()
            raw.on_packet(pkt, i * 0.08)
            sm.on_packet(pkt, i * 0.08)
            rx.append(raw.latest.robots[0].x)
            sx.append(sm.latest.robots[0].x)
        spread = lambda v: (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5
        self.assertLess(spread(sx), 0.8 * spread(rx))
        sm.on_packet(bytes([1, 255, 255, 255, 255, 255, 255]), 9.0)   # car not seen
        self.assertIsNone(sm.latest.robots[0])

    def test_front_back_flips_corrected(self):
        """The page reads the marker back to front in 25% of frames; a car turning
        steadily must still be reported with the right heading every frame."""
        core = SimCore(1, seed=2, flip_prob=0.25, dropout=0.0, cars=[(0.8, 0.6, 0.0)], obj=(0.1, 1.1))
        core.arrow_backwards = {0}                            # even the first sightings flipped
        tr = Tracker()
        wrong = 0
        for k in range(250):
            if k == 4:
                core.arrow_backwards = set()
            core.cars[0][2] = math.remainder(k * 0.08 * 3.0, 2 * math.pi)
            tr.on_packet(core.packet(), k * 0.08)
            err = math.remainder(tr.latest.robots[0].heading - core.cars[0][2], 2 * math.pi)
            wrong += k > 20 and abs(err) > math.pi / 2
        self.assertEqual(wrong, 0)
        self.assertAlmostEqual(tr.flip_rate(0), 0.25, delta=0.1)

    def test_tracker_unit(self):
        tr = Tracker()
        tr.on_packet(NODE_PACKET, 0.0)
        self.assertAlmostEqual(tr.arrow_len, 17 / 254 * 4 / 3, places=6)


class Motion(unittest.TestCase):
    def test_drive_to(self):
        self.assertEqual(drive_to(0, 0, 0, 1, 0, 50, 15), FWD)
        self.assertEqual(drive_to(0, 0, 0, 1, 0.5, 50, 15), FWD_L)     # ~27 deg left
        self.assertEqual(drive_to(0, 0, 0, 0, 1, 50, 15), ROT_L)       # 90 deg left
        self.assertEqual(drive_to(0, 0, 0, 0, -1, 50, 15), ROT_R)

    def test_no_object_or_done(self):
        c = PushController(2, PushParams())
        cars = [Pose(0.2, 0.2, 0, 0.07), None]
        a, info = c.step(cars, None, (1, 0.5), 0.07)
        self.assertEqual(a, [None, None])
        a, info = c.step(cars, (1.0, 0.5), (1.01, 0.5), 0.07)
        self.assertTrue(info["done"])
        self.assertEqual(a, [STOP, None])

    def test_turn_flip(self):
        # car facing down, staging point straight to its east -> it wants to turn LEFT
        car, obj, goal = [Pose(0.1, 0.5, -math.pi / 2, 0.07)], (0.6, 0.5), (1.2, 0.5)
        a, info = PushController(1, PushParams()).step(car, obj, goal, 0.07)
        self.assertEqual(a, [ROT_L])
        a, info = PushController(1, PushParams(turn_flip=True)).step(car, obj, goal, 0.07)
        self.assertEqual(info["logical"], [ROT_L])
        self.assertEqual(a, [ROT_R])        # flipped for motors that turn the wrong way


class FastSim(unittest.TestCase):
    def test_delivers_with_1_to_4_cars(self):
        sizes = {1: 0.07, 2: 0.12, 3: 0.16, 4: 0.2}
        for n, obj_r in sizes.items():
            for seed in range(5):
                core = SimCore(n, seed=seed, obj_radius=obj_r)
                d = 2 * obj_r * 100
                res = simulate(core, PushParams.from_cm(9, 10, 10, d, d),
                               core.random_goal(random.Random(seed)), seconds=150)
                self.assertTrue(res["success"], f"{n} cars, seed {seed}: {res['info'].get('status')}")

    def test_tilted_camera_with_dropouts(self):
        """Tilted camera, far arrows too small to see, a dark patch, the object
        hiding cars: still delivers (memory, search moves, learned edges)."""
        ok = 0
        for seed in range(6):
            core = SimCore(1, seed=seed, camera=TILTED, min_arrow_px=14, len_noise=0.06,
                           dropout=0.03, occlusion=True, dark_zones=[(0.55, 0.45, 1.0, 0.8, 0.3)])
            res = simulate(core, PushParams.from_cm(9, 10, 10, 14, 14),
                           core.random_goal(random.Random(1000 + seed)), seconds=150, smooth=3)
            ok += res["success"]
        self.assertGreaterEqual(ok, 5)


class CameraGeometry(unittest.TestCase):
    def _sightings(self, camera, n=600, seed=0):
        rng = random.Random(seed)
        core = SimCore(1, seed=seed, camera=camera, len_noise=0.06, dropout=0.0)
        rect = Rectifier()
        tr = Tracker(rectifier=rect)
        for _ in range(n):                    # the car at random places and headings
            core.cars[0] = [*core.to_world(rng.uniform(0.15, 1.18), rng.uniform(0.12, 0.88)),
                            rng.uniform(-math.pi, math.pi)]
            tr.on_packet(core.packet(), 0.0)
        return core, tr

    def test_learns_tilt(self):
        core, tr = self._sightings(TILTED)
        rep = tr.recalibrate()
        self.assertTrue(rep["accepted"], rep)
        self.assertAlmostEqual(rep["far_vs_near"], TILTED["near"] / TILTED["far"], delta=0.06)
        # floor distances now match the real floor (up to one scale factor)
        a, b, c = core.to_view(0.6, 0.2), core.to_view(1.2, 0.2), core.to_view(0.6, 1.1)
        fa, fb, fc = tr.to_floor(a), tr.to_floor(b), tr.to_floor(c)
        ratio = math.dist(fa, fc) / math.dist(fa, fb)          # real: 0.9 m / 0.6 m
        self.assertAlmostEqual(ratio, 1.5, delta=0.12)

    def test_needs_coverage_of_the_picture(self):
        rng = random.Random(0)
        core = SimCore(1, seed=0, camera=TILTED, len_noise=0.06, dropout=0.0)
        tr = Tracker()
        for _ in range(400):                                  # car only ever in one corner
            core.cars[0] = [*core.to_world(rng.uniform(0.15, 0.4), rng.uniform(0.12, 0.35)),
                            rng.uniform(-math.pi, math.pi)]
            tr.on_packet(core.packet(), 0.0)
        rep = tr.recalibrate()
        self.assertFalse(rep["accepted"])
        self.assertIn("too small a part", rep["reason"])

    def test_no_tilt_leaves_identity(self):
        _, tr = self._sightings(None)
        rep = tr.recalibrate()
        self.assertFalse(rep["accepted"])
        self.assertEqual(tr.to_floor((0.3, 0.7)), (0.3, 0.7))

    def test_bounds_are_in_picture_units(self):
        r = Rectifier()
        r.theta, r.scale = (0.0, -0.55, 0.81, 0.0), 1.2
        vb = ViewBounds(r, 0.05, [0.0, 0.0, 0.1, 0.0])
        x, y = vb.clamp(*r.map(0.6, 0.98))                  # near the top edge
        self.assertAlmostEqual(r.to_image(x, y)[1], 1 - 0.05 - 0.1, places=6)


class CarSensors(unittest.TestCase):
    def _spin(self, core, turns=2.0, n=60):
        from sensors import Sample
        out = []
        for k in range(n):
            core.cars[0][2] = math.remainder(0.4 + k * 2 * math.pi * turns / n, 2 * math.pi)
            core.receivers[0].action = ROT_L
            out.append(Sample(k * 0.1, 0, core.magnetometer(0), 0))
        core.receivers[0].action = STOP
        return out

    def test_compass_from_raw_field_of_an_upright_board(self):
        from sensors import Compass
        core = SimCore(1, seed=3, cars=[(0.8, 0.6, 0.4)], obj=(0.2, 1.1), mag_motor=(0, 0, 0))
        c = Compass()
        rep = c.fit_spin(self._spin(core))
        self.assertAlmostEqual(rep["horizontal_field_uT"], 22.0 * 1.07, delta=2.5)
        self.assertGreaterEqual(rep["coverage_pct"], 90)
        heads = [math.remainder(k * 2.1, 2 * math.pi) for k in range(60)]
        mags = []
        for h in heads:
            core.cars[0][2] = h
            mags.append(core.magnetometer(0))
        al = c.align(mags, heads)
        self.assertTrue(al["direction_agrees_with_spin"])
        self.assertLess(al["rms_deg"], 3.5)

    def test_motor_interference_shows_up(self):
        from sensors import Compass
        core = SimCore(1, seed=3, cars=[(0.8, 0.6, 0.4)], obj=(0.2, 1.1), mag_noise=0.0)
        c = Compass()
        c.fit_spin(self._spin(core))
        still = c.heading(core.magnetometer(0))
        core.receivers[0].action = FWD
        moving = c.heading(core.magnetometer(0))
        self.assertGreater(abs(math.degrees(math.remainder(moving - still, 2 * math.pi))), 3)

    def test_motors_off_stops_avoid_the_motor_field(self):
        """As on the real car: calibrating from stops (motors off) is accurate;
        a continuous spin carries the motors' field; field_shift measures it."""
        from sensors import Compass
        core = SimCore(1, seed=4, cars=[(0.8, 0.6, 0.4)], obj=(0.2, 1.1), mag_motor=(4.0, 0.0, -3.0))
        stops = []
        for k in range(16):
            core.cars[0][2] = math.remainder(0.4 + k * 0.5, 2 * math.pi)
            stops.append(core.magnetometer(0))
        heads = [math.remainder(k * 2.1, 2 * math.pi) for k in range(60)]
        mags = []
        for h in heads:
            core.cars[0][2] = h
            mags.append(core.magnetometer(0))
        good, bad = Compass(), Compass()
        self.assertEqual(good.fit_spin(stops)["method"], "ellipse")
        bad.fit_spin(self._spin(core))
        self.assertLess(good.align(mags, heads)["rms_deg"], 3.5)
        self.assertGreater(bad.align(mags, heads)["rms_deg"], good.align(mags, heads)["rms_deg"] + 3)
        spin = self._spin(core)
        self.assertAlmostEqual(good.field_shift(spin)["shift_uT"], 5.0 * 1.07, delta=1.5)
        self.assertAlmostEqual(good.spin_rate(spin), 2 * math.pi * 2.0 / 6.0, delta=0.15)   # 2 turns in 6 s

    def test_ultrasonic_wild_readings_are_ignored(self):
        from sensors import Sample, median_cm, sonar_line, sonar_stats
        s = [Sample(k, 0, (0, 0, 0), v) for k, v in enumerate([20, 21, 80, 20, 0, 21, 20])]
        self.assertEqual(median_cm(s[:3]), 21)
        st = sonar_stats(s, 20)
        self.assertLess(abs(st["error_cm"]), 1)
        self.assertGreater(st["wild_pct"], 0)
        line = sonar_line([{"actual_cm": a, "mean_cm": 0.9 * a + 4} for a in (10, 20, 30, 50)])
        self.assertAlmostEqual(line["scale"], 0.9, delta=0.01)
        self.assertAlmostEqual(line["offset_cm"], 4.0, delta=0.1)

    def test_ultrasonic_reads_the_gap_ahead(self):
        core = SimCore(1, seed=0, cars=[(0.5, 0.5, 0.0)], obj=(0.8, 0.5), obj_radius=0.05, sonar_noise=0.0)
        self.assertEqual(core.sonar_cm(0), int((0.8 - 0.05 - 0.5 - 0.05) * 100))
        core.cars[0][2] = math.pi / 2                                     # object now off to the side
        self.assertEqual(core.sonar_cm(0), 0)

    def test_telemetry_streams_on_request(self):
        from sensors import Telemetry

        async def go():
            core = SimCore(1, seed=1, cars=[(0.5, 0.5, 0.0)], obj=(0.8, 0.5))
            world = SimWorld(core, lambda raw, t: None)
            tel = Telemetry(world)
            await world.start()
            try:
                await asyncio.sleep(0.3)
                none_yet = len(tel.samples)
                await tel.start([0], 100)
                got = await tel.collect(0, 1.0)
                await tel.stop([0])
                await asyncio.sleep(0.3)
                n_after = len(tel.samples)
                await asyncio.sleep(0.5)
                return none_yet, got, n_after, len(tel.samples)
            finally:
                await world.stop()
        none_yet, got, n_after, n_later = asyncio.run(go())
        self.assertEqual(none_yet, 0)
        self.assertGreaterEqual(len(got), 7)
        self.assertGreater(got[-1].cm, 0)
        self.assertEqual(n_after, n_later)                                # stopped


class LostCars(unittest.TestCase):
    def _brain(self, n=1):
        tr = Tracker()
        return tr, DemoBrain(n, PushParams(), goal_img=(1.1, 0.5))

    @staticmethod
    def _pkt(car=None, target=(0.6, 0.5)):
        from scene import view_to_byte as vb
        t = list(vb(*target)) if target else [255, 255]
        if car is None:
            return bytes([1, *t, 255, 255, 255, 255])
        (x, y, h), L = car, 0.07
        r = vb(x - math.cos(h) * L / 2, y - math.sin(h) * L / 2)
        f = vb(x + math.cos(h) * L / 2, y + math.sin(h) * L / 2)
        return bytes([1, *t, *r, *f])

    def test_coasts_through_short_dropout_then_searches(self):
        tr, brain = self._brain()
        tr.on_packet(self._pkt((0.2, 0.5, 0.0)), 0.0)
        a0, info = brain.decide(tr, 0.0)
        self.assertEqual(info["track"], ["seen"])
        tr.on_packet(self._pkt(None), 0.3)                  # car not seen for 0.3 s
        a1, info = brain.decide(tr, 0.3)
        self.assertEqual(info["track"], ["coasting"])
        self.assertIsNotNone(a1[0])                          # keeps going, doesn't stop
        tr.on_packet(self._pkt(None), 1.5)                  # gone for 1.5 s
        a2, info = brain.decide(tr, 1.5)
        self.assertEqual(info["track"], ["searching"])
        self.assertIsNotNone(a2[0])                          # retracing / turning / pausing

    def test_object_position_held(self):
        tr, brain = self._brain()
        tr.on_packet(self._pkt((0.2, 0.5, 0.0)), 0.0)
        brain.decide(tr, 0.0)
        tr.on_packet(self._pkt((0.2, 0.5, 0.0), target=None), 1.0)   # object hidden
        a, info = brain.decide(tr, 1.0)
        self.assertNotEqual(info["status"], "Object not detected")
        self.assertIsNotNone(a[0])

    def test_edge_learned_only_when_driving_out(self):
        tr, brain = self._brain()
        tr.on_packet(self._pkt((0.7, 0.96, math.pi / 2)), 0.0)        # near top, facing up
        brain.decide(tr, 0.0)
        brain.ctrl._hist[0].append((0.0, FWD))                       # it was driving forward
        tr.on_packet(self._pkt(None), 1.2)
        brain.decide(tr, 1.2)
        self.assertGreater(brain.insets[2], 0.0)                     # top edge learned
        tr2, brain2 = self._brain()
        tr2.on_packet(self._pkt((0.7, 0.96, math.pi / 2)), 0.0)
        brain2.decide(tr2, 0.0)
        brain2.ctrl._hist[0].append((0.0, ROT_L))                    # it was only turning
        tr2.on_packet(self._pkt(None), 1.2)
        brain2.decide(tr2, 1.2)
        self.assertEqual(brain2.insets, [0.0] * 4)

    def test_shorter_run_up_near_edge(self):
        c = PushController(1, PushParams())
        # object near the left edge, goal to the right: full run-up would leave the picture
        a, info = c.step([Pose(0.5, 0.2, 0.0, 0.07)], (0.17, 0.5), (1.1, 0.5), 0.07)
        self.assertIn("shorter run-up", info.get("warning", ""))
        sx = info["targets"][0][0]
        self.assertGreater(sx, 0.0)


def realtime(core: SimCore, coro_fn, swap_ids=False):
    async def go():
        tracker = Tracker()
        world = SimWorld(core, tracker.on_packet)
        await world.start()
        if swap_ids:                       # NAMES order doesn't match the arrow colours
            core.receivers[0].handle("I1", 0)
            core.receivers[1].handle("I0", 0)
        runner = DemoRunner(world, tracker, PushParams.from_cm(9, 10, 10, 14, 14))
        try:
            assert await runner.wait_for_camera(5)
            return await coro_fn(runner, core)
        finally:
            await world.stop()
    return asyncio.run(go())


class RealTimeSim(unittest.TestCase):
    CARS = [(0.4, 0.4, 0.0), (1.2, 0.8, math.pi)]

    def test_car_check_ok(self):
        rep = realtime(SimCore(1, seed=1, cars=self.CARS[:1], obj=(1.2, 0.9)),
                       lambda r, c: r.check_car(0, arrow_cm=9))
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(rep["turn_left_ok"] and rep["arrow_forward_ok"])
        self.assertGreater(rep["turn_rate"], 1.5)

    def test_car_check_finds_flipped_motors_and_backwards_arrow(self):
        core = SimCore(1, seed=1, cars=self.CARS[:1], obj=(1.2, 0.9),
                       motor_flip=True, arrow_backwards=(0,))

        async def check(r, c):
            rep = await r.check_car(0)
            return rep, r.apply_checks([rep]), r.params
        rep, notes, params = realtime(core, check)
        self.assertFalse(rep["turn_left_ok"])
        self.assertFalse(rep["arrow_forward_ok"])
        self.assertTrue(params.turn_flip)
        self.assertAlmostEqual(params.heading_offset[0], math.pi)

    def test_car_check_not_fooled_by_flipping_marker(self):
        core = SimCore(1, seed=1, cars=self.CARS[:1], obj=(1.2, 0.9), flip_prob=0.3)

        async def check(r, c):
            rep = await r.check_car(0, arrow_cm=9)
            r.apply_checks([rep])
            return rep, r.params.turn_flip
        rep, turn_flip = realtime(core, check)
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(rep["turn_left_ok"])
        self.assertFalse(turn_flip)                           # the old check flipped this
        self.assertTrue(any("back to front" in w for w in rep["warnings"]))

    def test_car_check_advises_slower_firmware_for_fast_car(self):
        core = SimCore(1, seed=1, cars=self.CARS[:1], obj=(1.2, 0.9), speed=0.52, turn_rate=6.7)
        rep = realtime(core, lambda r, c: r.check_car(0, arrow_cm=9))
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(rep["turn_left_ok"])                  # 6.7 rad/s: no wrap-around error
        self.assertTrue(any("faster than the controller" in w for w in rep["warnings"]))

    def test_car_check_finds_swapped_names(self):
        rep = realtime(SimCore(2, seed=1, cars=self.CARS, obj=(0.9, 0.3)),
                       lambda r, c: r.check_car(0), swap_ids=True)
        self.assertFalse(rep["ok"])
        self.assertIn("NAMES order", rep["problems"][0])

    def test_calibration_drive_learns_tilt(self):
        core = SimCore(1, seed=3, camera=TILTED, len_noise=0.06, dropout=0.0,
                       cars=[(0.9, 0.5, 0.0)], obj=(0.2, 1.2))

        async def go(r, c):
            return await r.calibrate_camera()
        rep = realtime(core, go)
        self.assertTrue(rep["accepted"], rep)
        self.assertAlmostEqual(rep["far_vs_near"], TILTED["near"] / TILTED["far"], delta=0.08)

    def test_short_run_succeeds(self):
        core = SimCore(1, seed=2, cars=[(0.3, 0.6, 0.0)], obj=(0.6, 0.6))

        async def go(r, c):
            return await r.run(c.to_view(0.95, 0.6), seconds=40)
        res = realtime(core, go)
        self.assertTrue(res["success"], res)


class Cooperation(unittest.TestCase):
    """Cars working together: fixed lanes, and no car driving into another."""

    def test_cars_never_drive_into_each_other(self):
        c = PushController(2, PushParams())
        L = 0.07
        c._pred = [Pose(0.40, 0.5, 0.0, L), Pose(0.48, 0.5, math.pi, L)]   # facing, 1.1 CL apart
        logical, _ = c._separate([FWD, FWD], L, {})
        self.assertNotIn(FWD, logical)
        c._pred = [Pose(0.40, 0.5, 0.0, L), Pose(0.33, 0.5, 0.0, L)]     # car 1 right behind car 0
        logical, yielding = c._separate([REV, STOP], L, {})
        self.assertNotEqual(logical[0], REV)                             # no reversing into it
        self.assertEqual(yielding, [0])

    def test_unseen_car_is_still_avoided(self):
        c = PushController(2, PushParams())
        L = 0.07
        c._pred = [Pose(0.40, 0.5, 0.0, L), None]
        logical, _ = c._separate([FWD, None], L, {1: Pose(0.48, 0.5, 0.0, L)})
        self.assertNotEqual(logical[0], FWD)

    def test_lanes_kept_while_a_car_is_out_of_sight(self):
        c = PushController(2, PushParams())
        L, obj, goal = 0.07, (0.6, 0.5), (1.2, 0.5)
        cars = [Pose(0.3, 0.6, 0.0, L), Pose(0.3, 0.4, 0.0, L)]
        _, info = c.step(cars, obj, goal, L)
        lanes = dict(info["lanes"])
        self.assertGreater(lanes[0], lanes[1])                           # car 0 on the left
        c.step([None, cars[1]], obj, goal, L)                            # car 0 out of sight
        _, info = c.step([Pose(0.3, 0.35, 0.0, L), Pose(0.3, 0.6, 0.0, L)], obj, goal, L)
        self.assertEqual(info["lanes"], lanes)                           # no swapping


class ObjectPerCar(unittest.TestCase):
    """Each car pushes its own assigned object to one shared goal."""

    def test_decodes_one_object_per_car_packet(self):
        raw = bytes([0x82, 25, 25, 255, 255, 0, 0, 127, 0, 254, 254, 127, 254])
        f = decode_arrow_packet(raw, 1.0)
        self.assertEqual(f.n, 2)
        self.assertIsNone(f.target)
        self.assertEqual(len(f.objects), 2)
        self.assertIsNone(f.objects[1])                                  # object 2 not seen
        self.assertAlmostEqual(f.objects[0][0], 25 / 254 * 4 / 3, places=6)
        self.assertIsNotNone(f.robots[0])
        self.assertIsNotNone(f.robots[1])
        self.assertEqual(decode_arrow_packet(NODE_PACKET).objects, None)  # shared format unchanged

    def test_each_car_goes_for_its_own_object(self):
        c = PushController(2, PushParams())
        L = 0.07
        cars = [Pose(0.3, 0.2, 0.0, L), Pose(0.3, 0.8, 0.0, L)]
        objs = [(0.6, 0.8), (0.6, 0.2)]                                  # swapped: each must cross over
        _, info = c.step(cars, None, (1.0, 0.5), L, car_objects=objs)
        for i, o in enumerate(objs):
            tx, ty = info["targets"][i]
            self.assertLess(math.hypot(tx - o[0], ty - o[1]), math.hypot(tx - objs[1 - i][0], ty - objs[1 - i][1]))

    def test_objects_get_separate_places_in_the_goal(self):
        c = PushController(3, PushParams())
        dests = c._destinations([(0.2, 0.5), (0.8, 0.9), (0.8, 0.1)], (0.6, 0.5), 0.07)
        gaps = [math.dist(dests[a], dests[b]) for a in range(3) for b in range(a + 1, 3)]
        self.assertGreater(min(gaps), 0.9 * 1.3 * 0.07)                  # about an object width apart
        self.assertLess(dests[0][0], 0.6)                                # object from the left stays left

    def test_delivered_car_backs_off_and_others_carry_on(self):
        c = PushController(2, PushParams())
        L = 0.07
        c.spots = [math.pi, 0.0]
        d0 = c._destinations([(0, 0), (0, 0)], (0.6, 0.5), L)[0]
        cars = [Pose(d0[0] - 0.08, d0[1], 0.0, L), Pose(0.1, 0.1, 0.0, L)]
        a, info = c.step(cars, None, (0.6, 0.5), L, car_objects=[d0, (0.3, 0.3)])
        self.assertEqual(info["modes"][0], "done")
        self.assertEqual(a[0], REV)                                      # back off its delivered object
        self.assertNotEqual(info["modes"][1], "done")
        self.assertFalse(info["done"])

    def test_delivers_one_object_per_car(self):
        for n in (1, 2, 3):
            for seed in range(4):
                core = SimCore(n, seed=seed, arrow_len=0.09, car_radius=0.05, obj_radius=0.06,
                               objects_per_car=True)
                goal = core.random_goal(random.Random(seed))
                res = simulate(core, PushParams.from_cm(9.0, 10.0, 9.0, 12, 12), goal, seconds=150)
                self.assertTrue(res["success"], f"{n} cars, seed {seed}: {res['info'].get('status')}")
                g = core.to_world(*goal)
                for o in core.objs:                                      # every object near the goal
                    self.assertLess(math.dist(o, g), 0.25)


class SensorFusion(unittest.TestCase):
    """The cars' compass and ultrasonic sensor backing up the camera."""

    @staticmethod
    def _sensors(core, n=1):
        from types import SimpleNamespace
        from sensors import CarSensors
        from sim import still_compass_readings
        S = CarSensors(n, SimpleNamespace(samples=[]), sonar_line=(1.0, 0.0))
        for i in range(n):
            S.compass[i].fit_spin(still_compass_readings(core, i))
        return S

    @staticmethod
    def _readings(S, core, times, i=0):
        from sensors import Sample
        S.tel.samples.extend(Sample(t, i, core.magnetometer(i), 0) for t in times)

    def test_calibration_alignment_ignores_back_to_front_markers(self):
        from sensors import Compass, wrap
        from sim import still_compass_readings
        core = SimCore(1, seed=5, cars=[(0.5, 0.5, 0.3)], obj=(0.2, 1.1), mag_motor=(0, 0, 0))
        mags = still_compass_readings(core, 0)
        heads = [math.remainder(0.3 + k * 2 * math.pi / 16, 2 * math.pi) for k in range(len(mags))]
        cams = [wrap(h + math.pi) if k in (3, 9) else h for k, h in enumerate(heads)]
        c = Compass()
        c.fit_spin(mags)
        al = c.align(mags, cams, reject_deg=45)
        self.assertEqual(al["rejected"], 2)
        self.assertLess(al["rms_deg"], 4)

    def test_compass_zero_comes_from_driving_not_from_markers(self):
        from sensors import wrap
        h = 0.7
        core = SimCore(1, seed=2, cars=[(0.5, 0.5, h)], obj=(0.2, 1.1), mag_motor=(0, 0, 0))
        S = self._sensors(core)
        self._readings(S, core, [0.1 * k for k in range(12)])
        S.learn(0, wrap(h + math.pi), 0.3, False)          # a marker reading cannot set the zero
        self.assertFalse(S.ready(0))
        for t in (0.3, 0.6, 0.9):                            # three straight drives can
            S.learn_motion(0, h, t)
        self.assertTrue(S.ready(0))
        self.assertLess(abs(math.degrees(wrap(S.heading_at(0, 0.6, False) - h))), 5)
        self.assertTrue(S.flipped(0, wrap(h + math.pi), 0.6, False))
        self.assertFalse(S.flipped(0, h + 0.2, 0.6, False))
        S.learn_motion(0, wrap(h + math.pi), 0.3)           # two drives say the zero is back to
        S.learn_motion(0, wrap(h + math.pi), 0.6)           # front: it is turned round
        self.assertEqual(S.turned_round[0], 1)
        self.assertGreater(abs(math.degrees(wrap(S.heading_at(0, 0.6, False) - h))), 170)

    def test_back_to_front_marker_is_turned_round(self):
        from sensors import wrap
        core = SimCore(1, seed=2, cars=[(0.5, 0.5, 0.0)], obj=(0.2, 1.1), mag_motor=(0, 0, 0))
        S = self._sensors(core)
        S.set_offset(0, wrap(0.0 - S._raw(0, core.magnetometer(0))))
        self._readings(S, core, [0.1 * k for k in range(10)])
        self.assertFalse(S.ready(0))                            # not yet confirmed by driving
        S.learn_motion(0, 0.0, 0.5)
        tr, brain = Tracker(), DemoBrain(1, PushParams(), goal_img=(1.1, 0.5), sensors=S)
        tr.on_packet(LostCars._pkt((0.5, 0.5, math.pi)), 0.5)   # camera: facing the other way
        brain.decide(tr, 0.5)
        self.assertEqual(brain.stats["flips_fixed"], [1])
        self.assertLess(abs(brain._last[0][0].heading), 0.2)

    def test_car_lost_driving_out_of_view_turns_back_by_compass(self):
        from sensors import wrap
        core = SimCore(1, seed=2, cars=[(1.2, 0.5, 0.0)], obj=(0.2, 1.1), mag_motor=(0, 0, 0))
        S = self._sensors(core)
        S.set_offset(0, wrap(0.0 - S._raw(0, core.magnetometer(0))))
        self._readings(S, core, [0.1 * k for k in range(20)])
        S.learn_motion(0, 0.0, 0.5)
        tr, brain = Tracker(), DemoBrain(1, PushParams(), goal_img=(0.3, 0.5), sensors=S)
        tr.on_packet(LostCars._pkt((1.2, 0.5, 0.0)), 0.0)       # near the right edge, facing out
        brain.decide(tr, 0.0)
        brain.ctrl._hist[0].clear()
        brain.ctrl._hist[0].append((-1.0, FWD))                 # driving forward
        tr.on_packet(LostCars._pkt(None), 1.2)
        a, info = brain.decide(tr, 1.2)
        self.assertEqual(info["track"], ["returning (compass)"])
        self.assertIn(a[0], (ROT_L, ROT_R))                     # turning round toward the middle

    def test_ultrasonic_keeps_track_of_a_hidden_object(self):
        from types import SimpleNamespace
        from sensors import CarSensors, Sample
        S = CarSensors(1, SimpleNamespace(samples=[]), sonar_line=(1.0, 0.0))
        params = PushParams.from_cm(9.0, 10.0, 9.0, 14.0, 14.0)
        tr, brain = Tracker(), DemoBrain(1, params, goal_img=(1.1, 0.8), sensors=S)
        car, obj = (0.4, 0.5, 0.0), (0.6, 0.5)
        tr.on_packet(LostCars._pkt(car, target=obj), 0.0)
        brain.decide(tr, 0.0)
        L = tr.arrow_len
        gap_cm = (obj[0] - params.object_depth / 2 * L - (car[0] + params.car_length / 2 * L)) / L * 9.0
        S.tel.samples.extend(Sample(0.6 + 0.1 * k, 0, (0, 0, 0), round(gap_cm)) for k in range(5))
        tr.on_packet(LostCars._pkt(car, target=None), 1.0)      # object hidden from the camera
        _, info = brain.decide(tr, 1.0)
        self.assertEqual(info["object_track"], "ultrasonic")
        self.assertAlmostEqual(brain._last_obj[0][0], obj[0], delta=0.01)
        S.tel.samples.extend(Sample(1.3 + 0.1 * k, 0, (0, 0, 0), 60) for k in range(4))
        tr.on_packet(LostCars._pkt(car, target=None), 1.7)      # reading something else: ignored
        _, info = brain.decide(tr, 1.7)
        self.assertEqual(info["object_track"], "held")

    def test_sensors_help_when_markers_stay_back_to_front(self):
        """Simulated real compass (stretched field, motor shift, jumps) and
        flips lasting 2 s: with sensors every run succeeds, much faster."""
        mag = dict(mag_h=20.0, mag_scale=(1.0, 1.0, 1.35), mag_jump=(0.3, 2.5), sonar_wild=0.07)
        times = {False: [], True: []}
        for seed in range(6):
            for sens in (False, True):
                core = SimCore(1, seed=seed, arrow_len=0.09, car_radius=0.05, obj_radius=0.07,
                               flip_prob=0.03, flip_frames=25, **mag)
                r = simulate(core, PushParams.from_cm(9.0, 10.0, 9.0, 14, 14),
                             core.random_goal(random.Random(seed)), seconds=150, sensors=sens)
                if sens:
                    self.assertTrue(r["success"], seed)
                times[sens].append(r["time"])
        self.assertLess(sum(times[True]), 0.6 * sum(times[False]))


class LiveGoalAndSafety(unittest.TestCase):
    """Goal dot found in every frame; cars pause (not restart) while a marker is
    hidden; a car turning on the spot too long ends the run."""
    GOAL, OBJS = (0.95, 0.5), [(0.55, 0.32), (0.55, 0.68)]
    CARS = [((0.20, 0.30), (0.27, 0.30)), ((0.20, 0.70), (0.27, 0.70))]

    def feed(self, tr, t, goal=GOAL, objs=OBJS, seen=(True, True)):
        rears = [c[0] if s else None for c, s in zip(self.CARS, seen)]
        fronts = [c[1] if s else None for c, s in zip(self.CARS, seen)]
        tr.on_packet(encode_live_goal_packet(goal, objs, rears, fronts, True), t)

    def run_steps(self, brain, tr, t0, t1, **kw):
        t, out = t0, None
        while t <= t1 + 1e-9:
            self.feed(tr, t, **kw)
            out = brain.decide(tr, t)
            t += 0.14
        return out

    def test_flicker_is_ridden_out_and_a_pause_keeps_progress(self):
        tr, brain = Tracker(), DemoBrain(2, PushParams(stop_on_lost_robot=True), None)
        actions, _ = self.run_steps(brain, tr, 0.0, 0.56)
        self.assertTrue(any(a is not None for a in actions))
        spots = list(brain.ctrl.spots)                          # each object's place at the goal
        actions, info = self.run_steps(brain, tr, 0.70, 1.12, seen=(True, False))   # 0.56 s hidden
        self.assertTrue(any(a is not None for a in actions), info["status"])
        actions, info = self.run_steps(brain, tr, 1.26, 1.82, seen=(True, False))   # > 0.8 s hidden
        self.assertEqual(actions, [None, None])
        self.assertIn("Robot marker missing (car 1)", info["status"])
        self.assertEqual(brain.ctrl.spots, spots)              # paused, not restarted
        actions, _ = self.run_steps(brain, tr, 1.96, 2.24)      # car 1 back: carries on
        self.assertTrue(any(a is not None for a in actions))

    def test_hidden_goal_dot_is_held_while_something_stands_on_it(self):
        tr, brain = Tracker(), DemoBrain(2, PushParams(), None)
        self.run_steps(brain, tr, 0.0, 0.28)
        _, info = self.run_steps(brain, tr, 0.42, 2.8, goal=None)          # briefly hidden: held
        self.assertNotIn("Goal marker missing", info["status"])
        _, info = self.run_steps(brain, tr, 2.94, 3.8, goal=None)          # > 3 s: the tracker still holds it
        self.assertNotIn("Goal marker missing", info["status"])
        self.assertIsNotNone(tr.latest.img_goal)

        tr, brain = Tracker(), DemoBrain(2, PushParams(), None)
        near = [(0.97, 0.47), self.OBJS[1]]                               # object 1 delivered onto the dot
        self.run_steps(brain, tr, 0.0, 0.28, objs=near)
        _, info = self.run_steps(brain, tr, 0.42, 6.0, goal=None, objs=near)
        self.assertNotIn("Goal marker missing", info["status"])

    def test_spin_watch(self):
        w = SpinWatch(2, 1.0)
        self.assertIsNone(w.update([ROT_L, FWD], 0.0))
        self.assertIsNone(w.update([ROT_R, FWD], 0.6))          # still turning on the spot
        self.assertEqual(w.update([ROT_L, STOP], 1.0), 0)
        w = SpinWatch(1, 1.0)
        for t, a in ((0.0, ROT_L), (0.5, FWD), (1.2, ROT_L)):    # a break resets the clock
            self.assertIsNone(w.update([a], t))
        self.assertIsNone(SpinWatch(1, 0.0).update([ROT_L], 99.0))   # 0 = off

    def test_handheld_camera_and_goal_dot_three_cars(self):
        for seed in range(6):
            core = SimCore(3, seed=seed, sway=HANDHELD, objects_per_car=True, dropout=0.03, dropout_frames=4)
            core.goal_dot = core.to_world(*core.random_goal(random.Random(seed), clear_of_cars=0.15))
            self.assertTrue(core.packet()[0] & 0x40)            # live-goal packets, as the page sends
            p = PushParams.from_cm(9.0, 10.0, 9.0, 14.0, 14.0, stop_on_lost_robot=True, max_spin_s=4.0)
            p.cam_latency += 0.08                               # SMOOTH = 3
            r = simulate(core, p, None, seconds=150, smooth=3)
            self.assertTrue(r["success"], (seed, r["reason"]))
            self.assertLess(r["goal_err_cm"], 0.7 * 9.0, seed)   # really at the dot, not just in view


if __name__ == "__main__":
    unittest.main()
