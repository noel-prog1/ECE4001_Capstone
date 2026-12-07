"""
sensors.py - the cars' own sensors, read over Bluetooth telemetry:
  * compass heading from the micro:bit's raw magnetometer;
  * distance ahead from the Cutebot's ultrasonic sensor.

The micro:bit stands upright on the Cutebot, so its built-in compass heading
(which assumes a flat board) is not used. Instead the car turns on the spot:
the horizontal part of the Earth's field then traces an ellipse in the raw
readings. Its plane gives the horizontal directions however the board is
mounted, its centre the constant offset from the car's own magnets and steel
(hard iron), and its shape the stretching by nearby steel (soft iron).
Heading = angle around that ellipse, with its direction set so that "rotate
left" increases it (as the camera's heading does) and its zero matched to the
camera when available.

Running motors move the field by a few microtesla (first real test: 3 uT on
the floor, which is about 8 degrees), so the calibration readings should be
taken in short stops with the motors off rather than during a continuous spin.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

import _paths  # noqa: F401
import protocol


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def circ_mean(angles: Sequence[float]) -> float:
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


def circ_std_deg(angles: Sequence[float]) -> float:
    if not angles:
        return float("nan")
    r = math.hypot(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles)) / len(angles)
    return math.degrees(math.sqrt(max(0.0, -2 * math.log(max(r, 1e-12)))))


@dataclass
class Sample:
    t: float                    # laptop time.monotonic() at arrival
    bot: int
    mag: tuple[int, int, int]   # microtesla, board axes
    cm: int                     # ultrasonic distance, 0 = no echo


class Telemetry:
    """Collects the cars' 'Y' telemetry lines from a link."""

    def __init__(self, link) -> None:
        self.link = link
        self.samples: list[Sample] = []
        link.add_listener(self._on_line)

    def _on_line(self, line: str) -> None:
        p = protocol.parse_telemetry(line)
        if p is not None:
            self.samples.append(Sample(time.monotonic(), p[0], (p[1], p[2], p[3]), p[4]))

    async def start(self, bots: Sequence[int], period_ms: int = 100) -> None:
        for b in bots:
            await self.link.send_line(protocol.encode_telemetry(b, period_ms))

    async def stop(self, bots: Sequence[int]) -> None:
        for b in bots:
            await self.link.send_line(protocol.encode_telemetry(b, 0))

    def window(self, bot: int, t0: float, t1: Optional[float] = None) -> list[Sample]:
        t1 = math.inf if t1 is None else t1
        return [s for s in self.samples if s.bot == bot and t0 <= s.t <= t1]

    async def collect(self, bot: int, seconds: float) -> list[Sample]:
        t0 = time.monotonic()
        await asyncio.sleep(seconds)
        return self.window(bot, t0)

    async def fresh(self, bot: int, timeout: float = 1.5) -> Optional[Sample]:
        """The first sample that arrives after now."""
        t0, t_end = time.monotonic(), time.monotonic() + timeout
        while time.monotonic() < t_end:
            got = self.window(bot, t0)
            if got:
                return got[0]
            await asyncio.sleep(0.02)
        return None

    def rate(self, bot: int, seconds: float = 3.0) -> float:
        now = time.monotonic()
        return len(self.window(bot, now - seconds)) / seconds


class Compass:
    """Heading (radians, anticlockwise like the camera) from raw field samples."""

    def __init__(self) -> None:
        self.fitted = False
        self.center3 = np.zeros(3)
        self.axes = np.eye(3)[:2]           # rows: the horizontal plane's two directions
        self.center2 = np.zeros(2)
        self.whiten = np.eye(2)
        self.sign = 1.0
        self.offset = 0.0
        self.report: dict = {}

    # -- learning --------------------------------------------------------------
    MAX_STRETCH = 3.0                       # beyond this an ellipse fit is not trusted

    def fit_spin(self, samples: Sequence, turning_left: bool = True) -> dict:
        """Fit from field readings taken in order around at least one full turn
        on the spot: Samples or plain (mx, my, mz) vectors. Best are the
        averages of short stops with the motors off; a continuous spin also
        works but carries the motors' own field. turning_left=True means the car
        was turned anticlockwise ('rotate left'), which makes heading increase."""
        X = np.array([s.mag if isinstance(s, Sample) else s for s in samples], dtype=float)
        rep = {"samples": len(X)}
        if len(X) < 8:
            rep["problem"] = "too few readings"
            self.report = rep
            return rep
        c3 = X.mean(axis=0)
        _, sv, vt = np.linalg.svd(X - c3, full_matrices=False)
        axes = vt[:2]
        P = (X - c3) @ axes.T
        c2, M, method = self._ellipse(P)
        evals, evecs = np.linalg.eigh(M)
        whiten = evecs @ np.diag(np.sqrt(evals)) @ evecs.T / float(np.prod(evals)) ** 0.25
        W = (P - c2) @ whiten.T
        radius = np.hypot(W[:, 0], W[:, 1])
        ang = np.arctan2(W[:, 1], W[:, 0])
        coverage = len(set((((ang + math.pi) / (2 * math.pi)) * 12).astype(int) % 12)) / 12   # 30-degree sectors
        srt = np.sort(ang)
        gap = float(np.max(np.diff(np.concatenate([srt, [srt[0] + 2 * math.pi]]))))
        net = float(np.unwrap(ang)[-1] - np.unwrap(ang)[0])
        self.center3, self.axes, self.center2, self.whiten = c3, axes, c2, whiten
        self.sign = 1.0 if (net > 0) == turning_left else -1.0
        self.offset = 0.0
        self.fitted = True
        rep.update(
            method=method,
            horizontal_field_uT=round(float(radius.mean()), 1),
            out_of_plane_uT=round(float(sv[2] / math.sqrt(len(X))), 2),
            roundness_pct=round(float(100 * radius.std() / max(radius.mean(), 1e-9)), 1),
            stretch=round(float(math.sqrt(evals.max() / evals.min())), 2),
            hard_iron_uT=[round(float(v), 1) for v in c3 + c2 @ axes],
            coverage_pct=round(100 * coverage),
            max_gap_deg=round(math.degrees(gap)),
            turns=round(abs(net) / (2 * math.pi), 2),
        )
        self.report = rep
        return rep

    @classmethod
    def _ellipse(cls, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        """Centre c and shape M with (p - c)^T M (p - c) = 1 for the points P
        (already centred near the origin). Algebraic ellipse fit, which does not
        depend on how evenly the points are spread; a circle when that fails."""
        x, y = P[:, 0], P[:, 1]
        if len(P) >= 8:
            A = np.column_stack([x * x, x * y, y * y, x, y])
            a, b, c, d, e = np.linalg.lstsq(A, np.ones(len(P)), rcond=None)[0]
            Q = np.array([[a, b / 2], [b / 2, c]])
            if a > 0 and np.linalg.det(Q) > 0:
                cen = np.linalg.solve(2 * Q, -np.array([d, e]))
                M = Q / (1 + cen @ Q @ cen)
                ev = np.linalg.eigvalsh(M)
                if ev.min() > 0 and math.sqrt(ev.max() / ev.min()) < cls.MAX_STRETCH:
                    return cen, M, "ellipse"
        A = np.column_stack([x, y, np.ones(len(P))])                 # x^2 + y^2 + D x + E y + F = 0
        D, E, F = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)[0]
        cen = np.array([-D / 2, -E / 2])
        r2 = max(float(cen @ cen - F), 1e-6)
        return cen, np.eye(2) / r2, "circle"

    def plane_point(self, mag) -> np.ndarray:
        """A reading in the corrected horizontal plane (a circle of radius = the
        horizontal field once calibrated)."""
        return self.whiten @ ((np.asarray(mag, dtype=float) - self.center3) @ self.axes.T - self.center2)

    def spin_rate(self, samples: Sequence[Sample]) -> float:
        """Mean turn rate (rad/s) over samples taken during a continuous spin."""
        if len(samples) < 3:
            return float("nan")
        t = np.array([s.t for s in samples])
        a = np.unwrap([self.raw_angle(s.mag) for s in samples])
        return abs(float(np.polyfit(t - t[0], a, 1)[0]))

    def field_shift(self, samples: Sequence[Sample]) -> dict:
        """How far the field circle's centre moved for readings taken under
        other conditions, e.g. a continuous spin with the motors running. The
        heading error this causes is up to about asin(shift / field)."""
        Q = np.array([self.plane_point(s.mag) for s in samples])
        if len(Q) < 6:
            return {"problem": "too few readings"}
        x, y = Q[:, 0], Q[:, 1]
        D, E, _ = np.linalg.lstsq(np.column_stack([x, y, np.ones(len(Q))]), -(x * x + y * y), rcond=None)[0]
        shift = float(math.hypot(D / 2, E / 2))
        field = float(self.report.get("horizontal_field_uT") or np.hypot(x, y).mean())
        return {"shift_uT": round(shift, 1),
                "heading_error_deg": round(math.degrees(math.asin(min(1.0, shift / max(field, 1e-9)))), 1)}

    # -- using -------------------------------------------------------------------
    def raw_angle(self, mag) -> float:
        q = self.plane_point(mag)
        return math.atan2(q[1], q[0])

    def heading(self, mag) -> float:
        return wrap(self.sign * self.raw_angle(mag) + self.offset)

    def align(self, mags: Sequence, ref: Sequence[float], reject_deg: Optional[float] = None) -> dict:
        """Match compass zero (and, if needed, direction) to reference headings
        (e.g. the camera's). Returns the error statistics in degrees. With
        reject_deg, pairs further off than that (e.g. a marker read back to
        front) are left out of a second pass; 'rejected' counts them."""
        best = None
        for sign in (self.sign, -self.sign):
            raw = [sign * self.raw_angle(m) for m in mags]
            off = circ_mean([wrap(r - a) for r, a in zip(ref, raw)])
            if reject_deg is not None:
                keep = [k for k, (r, a) in enumerate(zip(ref, raw))
                        if abs(math.degrees(wrap(a + off - r))) <= reject_deg]
                if len(keep) >= max(3, len(raw) // 2):
                    off = circ_mean([wrap(ref[k] - raw[k]) for k in keep])
            err = [math.degrees(wrap(a + off - r)) for a, r in zip(raw, ref)]
            used = [e for e in err if reject_deg is None or abs(e) <= reject_deg] or err
            rms = math.sqrt(sum(e * e for e in used) / len(used))
            if best is None or (len(used), -rms) > (best["_used"], -best["rms_deg"]):
                best = {"sign": sign, "offset": off, "rms_deg": round(rms, 1), "_used": len(used),
                        "max_deg": round(max(abs(e) for e in used), 1), "errors_deg": err,
                        "rejected": len(err) - len(used)}
        best.pop("_used")
        best["direction_agrees_with_spin"] = best["sign"] == self.sign
        self.sign, self.offset = best["sign"], best["offset"]
        return best


def median_cm(samples: Sequence[Sample]) -> Optional[float]:
    """Median ultrasonic reading (echoes only). The sensor gives an occasional
    wild reading (first real test: 80 cm in a run of ~20 cm readings, more often
    while the motors run), so single readings should not be trusted."""
    good = sorted(s.cm for s in samples if s.cm > 0)
    if not good:
        return None
    m = len(good) // 2
    return float(good[m]) if len(good) % 2 else (good[m - 1] + good[m]) / 2


def sonar_stats(samples: Sequence[Sample], actual_cm: Optional[float] = None) -> dict:
    """Mean and spread of the readings, leaving out wild ones (more than
    max(5 cm, 15%) from the median)."""
    vals = [s.cm for s in samples]
    good = [v for v in vals if v > 0]
    out = {"readings": len(vals), "no_echo_pct": round(100 * (len(vals) - len(good)) / max(1, len(vals)))}
    med = median_cm(samples)
    if med is not None:
        keep = [v for v in good if abs(v - med) <= max(5.0, 0.15 * med)]
        mean = sum(keep) / len(keep)
        out.update(mean_cm=round(mean, 1),
                   std_cm=round(math.sqrt(sum((v - mean) ** 2 for v in keep) / len(keep)), 1),
                   wild_pct=round(100 * (len(good) - len(keep)) / len(good)))
        if actual_cm is not None:
            out["error_cm"] = round(mean - actual_cm, 1)
    return out


def sonar_line(rows: Sequence[dict]) -> Optional[dict]:
    """Straight-line fit reading = scale * actual + offset over distance-test
    rows; the residuals are what remains after correcting with it."""
    pts = [(r["actual_cm"], r["mean_cm"]) for r in rows if "mean_cm" in r]
    if len({a for a, _ in pts}) < 3:
        return None
    a = np.array(pts, dtype=float)
    scale, offset = np.polyfit(a[:, 0], a[:, 1], 1)
    res = a[:, 1] - (scale * a[:, 0] + offset)
    return {"scale": round(float(scale), 3), "offset_cm": round(float(offset), 1),
            "worst_residual_cm": round(float(np.abs(res).max()), 1)}


# Ultrasonic straight-line correction measured on the real car (guvop):
# reading = SONAR_SCALE * gap + SONAR_OFFSET_CM, within 1 cm from 10 to 50 cm.
SONAR_SCALE, SONAR_OFFSET_CM = 0.907, 4.2


class CarSensors:
    """Every car's compass and ultrasonic sensor, for the live controller.

    Compass: each car's Compass (fitted by the calibration turns) gives a raw
    heading. Its zero relative to the camera is set when calibrating and then
    kept up to date whenever the camera sees the car clearly while it is not
    turning, separately for motors off and on (running motors shift the field).
    This also absorbs the sudden 8-16 degree jumps seen on the real car after
    the motors run. A sighting more than LEARN_MAX_DEG off is never learned from
    (it is a marker read back to front, which flipped() detects). Without a
    calibration, the zero is set from the direction cars drive in
    (learn_motion), which cannot be back to front.

    Ultrasonic: the median of the latest readings, converted to the gap ahead
    of the car with the measured straight-line correction.

    `telemetry` only needs a `samples` list of Sample in arrival order."""

    TEL_DELAY = 0.05            # s from measurement to arrival at the laptop
    ALPHA = 0.3                 # how fast the camera alignment follows changes
    LEARN_MAX_DEG = 60.0
    FLIP_DEG = 110.0

    def __init__(self, n: int, telemetry, compasses: Optional[list] = None,
                 sonar_line: tuple[float, float] = (SONAR_SCALE, SONAR_OFFSET_CM)) -> None:
        self.n, self.tel = n, telemetry
        self.compass = compasses or [Compass() for _ in range(n)]
        self.sonar_scale, self.sonar_offset = sonar_line
        self.offset: list[dict] = [{} for _ in range(n)]          # "off" / "on" -> radians
        self._init: list[list] = [[] for _ in range(n)]
        self._contra = [0] * n
        self.confirmed = [False] * n
        self.learned = [0] * n
        self.rejected = [0] * n
        self.turned_round = [0] * n

    # -- readings ----------------------------------------------------------------
    def window(self, i: int, t0: float, t1: float = math.inf) -> list[Sample]:
        """Samples of car i that arrived between t0 and t1, oldest first."""
        out = []
        for s in reversed(self.tel.samples):
            if s.t < t0:
                break
            if s.bot == i and s.t <= t1:
                out.append(s)
        return out[::-1]

    def latest(self, i: int, now: float, max_age: float = 0.5) -> Optional[Sample]:
        got = self.window(i, now - max_age, now)
        return got[-1] if got else None

    # -- compass -------------------------------------------------------------------
    def calibrated(self, i: int) -> bool:
        return self.compass[i].fitted

    def ready(self, i: int) -> bool:
        """Compass zero set AND confirmed by a straight drive: only then may the
        compass overrule the camera or steer a car it cannot see."""
        return self.compass[i].fitted and bool(self.offset[i]) and self.confirmed[i]

    def set_offset(self, i: int, offset: float) -> None:
        """Zero from a calibration against the camera (motors off); still to be
        confirmed by a straight drive."""
        self.offset[i] = {"off": offset}
        self.confirmed[i] = False

    def _raw(self, i: int, mag) -> float:
        return self.compass[i].sign * self.compass[i].raw_angle(mag)

    def _offset(self, i: int, moving: bool) -> Optional[float]:
        o = self.offset[i]
        return o.get("on" if moving else "off", o.get("off" if moving else "on"))

    def _sample_at(self, i: int, t: float, tol: float = 0.15) -> Optional[Sample]:
        got = self.window(i, t - tol + self.TEL_DELAY, t + tol + self.TEL_DELAY)
        return min(got, key=lambda s: abs(s.t - self.TEL_DELAY - t)) if got else None

    def heading_at(self, i: int, t: float, moving: bool) -> Optional[float]:
        """Heading (camera frame) at time t, from the reading measured nearest then."""
        off = self._offset(i, moving)
        s = self._sample_at(i, t) if off is not None and self.compass[i].fitted else None
        return None if s is None else wrap(self._raw(i, s.mag) + off)

    def heading_now(self, i: int, now: float, moving: bool) -> Optional[tuple[float, float]]:
        """(heading, time it was measured) from the latest reading."""
        off = self._offset(i, moving)
        s = self.latest(i, now) if off is not None and self.compass[i].fitted else None
        return None if s is None else (wrap(self._raw(i, s.mag) + off), s.t - self.TEL_DELAY)

    def flipped(self, i: int, cam_heading: float, t: float, moving: bool) -> bool:
        """The camera's heading for car i is back to front."""
        h = self.heading_at(i, t, moving) if self.ready(i) else None
        return h is not None and abs(wrap(cam_heading - h)) > math.radians(self.FLIP_DEG)

    def learn(self, i: int, cam_heading: float, t: float, moving: bool) -> None:
        """A clear camera sighting at time t while car i was not turning. Only
        refines an existing zero: a marker's heading can be back to front, so
        the zero itself comes from calibration or from learn_motion."""
        off = self._offset(i, moving)
        s = self._sample_at(i, t) if off is not None and self.compass[i].fitted else None
        if s is None:
            return
        e = wrap(cam_heading - self._raw(i, s.mag) - off)
        if abs(e) > math.radians(self.LEARN_MAX_DEG):
            self.rejected[i] += 1
            return
        self.offset[i]["on" if moving else "off"] = wrap(off + self.ALPHA * e)
        self.learned[i] += 1

    def learn_motion(self, i: int, heading: float, t: float) -> None:
        """Car i drove straight with heading `heading` around time t, measured
        from the direction its POSITION moved (not from its marker, so never
        back to front). Sets the compass zero when there is none (three
        agreeing drives), and turns it round if two drives in a row say it is
        back to front."""
        s = self._sample_at(i, t, tol=0.3) if self.compass[i].fitted else None
        if s is None:
            return
        obs = wrap(heading - self._raw(i, s.mag))
        off = self._offset(i, True)
        if off is None:
            buf = self._init[i]
            buf.append(obs)
            del buf[:-3]
            if len(buf) == 3 and circ_std_deg(buf) < 25.0:
                self.offset[i]["on"] = circ_mean(buf)
                self.confirmed[i] = True
            return
        e = abs(wrap(obs - off))
        if e > math.radians(120):
            self._contra[i] += 1
            self.confirmed[i] = False
            if self._contra[i] >= 2:
                self.offset[i] = {k: wrap(v + math.pi) for k, v in self.offset[i].items()}
                self._contra[i] = 0
                self.turned_round[i] += 1
        else:
            self._contra[i] = 0
            if e <= math.radians(45):
                self.confirmed[i] = True

    # -- ultrasonic ------------------------------------------------------------------
    def sonar_gap_cm(self, i: int, now: float, window: float = 0.45) -> Optional[float]:
        """Gap ahead of car i (cm), from the median of the latest readings."""
        m = median_cm(self.window(i, now - window, now))
        if m is None:
            return None
        return max(0.0, (m - self.sonar_offset) / self.sonar_scale)

    # -- upkeep ------------------------------------------------------------------------
    async def keep_alive(self, link, now: float, period_ms: int = 100) -> None:
        """Ask again for telemetry from any car that has gone quiet (a car that
        reconnects forgets the request)."""
        for i in range(self.n):
            if self.latest(i, now, 1.5) is None:
                await link.send_line(protocol.encode_telemetry(i, period_ms))

    def summary(self) -> dict:
        return {"compass_ready": [self.ready(i) for i in range(self.n)],
                "compass_confirmed": list(self.confirmed),
                "offset_deg": [{k: round(math.degrees(v), 1) for k, v in o.items()} for o in self.offset],
                "learned": list(self.learned), "rejected": list(self.rejected),
                "turned_round": list(self.turned_round)}


VERDICTS = {
    # metric: (good if <=, usable if <=)
    "heading_noise_deg": (2.0, 5.0),
    "motor_shift_deg": (5.0, 15.0),
    "floor_shift_deg": (5.0, 15.0),
    "camera_mismatch_deg": (8.0, 15.0),
    "sonar_error_cm": (2.0, 5.0),
    "stop_error_cm": (3.0, 6.0),
}


def verdict(metric: str, value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not measured"
    good, usable = VERDICTS[metric]
    v = abs(value)
    return "good" if v <= good else "usable" if v <= usable else "poor"
