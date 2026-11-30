"""Hardware-free tests for the demo.   cd demo && python -m unittest -v test_demo"""
import asyncio
import math
import random
import unittest

import _paths  # noqa: F401
import protocol
from controller import (FWD, FWD_L, ROT_L, ROT_R, STOP, PushController, PushParams, drive_to)
from runner import DemoRunner
from scene import Pose, Tracker, byte_to_view, decode_arrow_packet, view_to_byte
from sim import SimCore, SimWorld, simulate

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
                rng = random.Random(seed)
                core = SimCore(n, seed=seed, obj_radius=obj_r)
                while True:
                    g = (rng.uniform(0.3, core.view_w - 0.3), rng.uniform(0.3, core.view_h - 0.3))
                    if math.dist(g, core.obj) > 0.45:
                        break
                d = 2 * obj_r * 100
                res = simulate(core, PushParams.from_cm(9, 10, 10, d, d), core.to_view(*g), seconds=150)
                self.assertTrue(res["success"], f"{n} cars, seed {seed}: {res['info'].get('status')}")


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

    def test_car_check_finds_swapped_names(self):
        rep = realtime(SimCore(2, seed=1, cars=self.CARS, obj=(0.9, 0.3)),
                       lambda r, c: r.check_car(0), swap_ids=True)
        self.assertFalse(rep["ok"])
        self.assertIn("NAMES order", rep["problems"][0])

    def test_short_run_succeeds(self):
        core = SimCore(1, seed=2, cars=[(0.3, 0.6, 0.0)], obj=(0.6, 0.6))

        async def go(r, c):
            return await r.run(c.to_view(0.95, 0.6), seconds=40)
        res = realtime(core, go)
        self.assertTrue(res["success"], res)


if __name__ == "__main__":
    unittest.main()
