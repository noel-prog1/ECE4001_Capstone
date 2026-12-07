#!/usr/bin/env python3
"""
jitter_test.py - how steady is the phone's tracking? Put the car(s) and the
object still under the camera, connect the phone, and run:

    python jitter_test.py --arrow-cm 9            # 10 s of data

For every car (and the Target) it reports how often it was seen and how much
its position / heading wobble from frame to frame, with no smoothing and with
the notebook's SMOOTH = 3 and 5, then says which setting is enough.
(Don't run it while the notebook is connected in "ble" mode - only one
program can host the phone link.)

What the controller tolerates (simulation, 1-3 cars):
    per-axis jitter <= 1.5 cm and <= 12 deg   delivers every time without smoothing
    <= 2.5 cm / 20 deg                        needs SMOOTH = 3
    <= 4 cm / 30 deg                          needs SMOOTH = 5 (slower)
    worse                                     fix the setup (see the notebook)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import time

import _paths  # noqa: F401
from scene import Tracker

LIMITS = [(1, 1.5, 12), (3, 2.5, 20), (5, 4.0, 30)]   # (smooth, cm, deg)


def analyse(records: list[tuple[bytes, float]], smooth: int, arrow_cm: float) -> dict:
    """Replay recorded packets through Tracker(smooth) and measure wobble."""
    tr = Tracker(smooth=smooth)
    frames = []
    tr.add_listener(frames.append)
    for raw, t in records:
        tr.on_packet(raw, t)
    if not frames or not tr.arrow_len:
        return {}
    cm = arrow_cm / tr.arrow_len                        # cm per view unit
    out = {}
    n = max(f.n for f in frames)
    keys = [("car", i) for i in range(n)] + [("object", None)]
    for kind, i in keys:
        if kind == "car":
            poses = [f.robots[i] for f in frames if i < len(f.robots) and f.robots[i] is not None]
            pts = [(p.x, p.y) for p in poses]
        else:
            poses, pts = [], [f.target for f in frames if f.target is not None]
        name = f"car {i}" if kind == "car" else "object"
        if len(pts) < 5:
            out[name] = {"seen": len(pts) / len(frames)}
            continue
        mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        var = sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in pts) / len(pts) / 2
        worst = max(math.hypot(p[0] - mx, p[1] - my) for p in pts)
        row = {"seen": len(pts) / len(frames), "sigma_cm": math.sqrt(var) * cm, "worst_cm": worst * cm}
        if poses:
            mh = math.atan2(sum(math.sin(p.heading) for p in poses), sum(math.cos(p.heading) for p in poses))
            dev = [math.degrees((p.heading - mh + math.pi) % (2 * math.pi) - math.pi) for p in poses]
            row["sigma_deg"] = math.sqrt(sum(d * d for d in dev) / len(dev))
            row["flips"] = sum(abs(d) > 90 for d in dev)
        out[name] = row
    return out


def verdict(results: dict[int, dict]) -> str:
    """Compare the RAW jitter with what the controller tolerated in simulation
    at each smoothing level (the limits are raw per-frame noise levels)."""
    cars = [r for k, r in results[1].items() if k.startswith("car") and "sigma_cm" in r]
    if not cars:
        return "no car measured - is its arrow visible?"
    msg = "too jittery even with SMOOTH = 5: improve the setup (see the notebook's tracking tips)"
    for smooth, cm, deg in LIMITS:
        if all(r["sigma_cm"] <= cm and r["sigma_deg"] <= deg for r in cars):
            msg = (f"OK with SMOOTH = {smooth}" if smooth > 1 else
                   "OK without smoothing (SMOOTH = 3 still makes it calmer)")
            break
    if any(r["flips"] for r in cars):
        msg += ("\nWARNING: the page sometimes saw an arrow pointing backwards - use a solid, "
                "clearly tapered triangle (about 2:1), not an arrow with a shaft")
    if any(r["seen"] < 0.8 for r in cars):
        msg += "\nWARNING: a car was missed in over 20% of frames - bigger marker / re-teach its colour"
    return msg


def report(records, arrow_cm) -> None:
    results = {k: analyse(records, k, arrow_cm) for k, _, _ in LIMITS}
    if not results[1]:
        print("no usable frames - is a car's arrow visible and the phone connected?")
        return
    print(f"{len(records)} frames over {records[-1][1] - records[0][1]:.1f} s\n")
    print(f"{'':10s} {'SMOOTH':>6s} {'seen':>6s} {'jitter cm':>10s} {'worst cm':>9s} {'jitter deg':>11s} {'flips':>6s}")
    for name in results[1]:
        for k in results:
            r = results[k].get(name, {})
            if "sigma_cm" not in r:
                print(f"{name:10s} {k:6d} {r.get('seen', 0):6.0%}   (seen too rarely to measure)")
                continue
            deg = f"{r['sigma_deg']:11.1f}" if "sigma_deg" in r else f"{'-':>11s}"
            flips = f"{r['flips']:6d}" if "flips" in r else f"{'-':>6s}"
            print(f"{name:10s} {k:6d} {r['seen']:6.0%} {r['sigma_cm']:10.2f} {r['worst_cm']:9.2f} {deg} {flips}")
    print("\nflips = frames where the page thought the arrow pointed the other way")
    print("verdict:", verdict(results))


async def record(seconds: float) -> list[tuple[bytes, float]]:
    from laptop_hub import Hub
    records = []
    hub = Hub(on_camera=lambda pkt: records.append((pkt.raw, pkt.timestamp)), max_bots=0)
    await hub.start()
    print("connect the phone (arrow page -> Connect to laptop); keep everything still")
    try:
        while not records:
            await asyncio.sleep(0.2)
        print(f"recording {seconds:.0f} s ...")
        start = len(records)
        await asyncio.sleep(seconds)
        return records[start:]
    finally:
        await hub.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrow-cm", type=float, required=True, help="triangle length, tip to base")
    ap.add_argument("--seconds", type=float, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    report(asyncio.run(record(args.seconds)), args.arrow_cm)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
