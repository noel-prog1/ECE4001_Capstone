# demo: Cutebots push an object to a goal

Open **`swarm_demo.ipynb`** and run it top to bottom. `MODE = "sim"` needs no hardware. `MODE = "ble"` uses the real cars, plus the phone running the **arrow** camera page at **https://noel-prog1.github.io/ECE4001_Capstone/arrow/** (source: [`../arrow/`](../arrow/README.md)). It works with **1 to 4 cars**: list their micro:bit names in `NAMES`, robot 0 first.

```
phone arrow page ─BLE─▶ scene.Tracker ─────────▶ controller.DemoBrain ─▶ protocol line ─BLE─▶ cars
 1 triangle / car        decode, remove camera     memory, recovery,       "C123:154"        (firmware/cutebot_ble.ts)
 + Target on object      tilt (Rectifier)          approach/align/push
                                                          ▲
cars' compass + ultrasonic ─BLE─▶ sensors.CarSensors ─────┘  (telemetry "Y<id>:…")
```

| File | What it does |
|---|---|
| `swarm_demo.ipynb` | The demo: connect → camera → car check → compass → goal → run → results. One object per car or one shared object (`OBJECTS`) |
| `scene.py` | Decodes arrow-page packets (front *i* belongs to car *i*). `Rectifier` learns the camera's tilt; `ViewBounds` is the usable part of the picture. |
| `controller.py` | Cooperative push for any number of cars, in floor coordinates. Predicts each car's pose from the commands sent since the frame, keeps lost cars and the object on their last-seen positions, makes lost cars retrace their path, and learns where cars leave the picture. Follows a live goal dot, and can pause every car while a marker is hidden (below). With `sensors`, also uses each car's compass and ultrasonic sensor (below). |
| `runner.py` | Live loop (one command every 140 ms; stops on stale camera data; ends a run if a car keeps turning on the spot), car check, compass calibration, goal teaching. |
| `sim.py` | Simulated cars, objects and camera: same packets, same firmware rules, policy-simulator speeds (or each car its own speed). The camera can be tilted, with far markers too small to detect, darker patches, the object hiding cars and markers read back to front for seconds at a time, or hand-held (the view drifts, turns, zooms and shakes a little), with a goal dot sent in live-goal packets. Markers can drop out for several frames at a time, as real ones do. Each car has a simulated compass (with the real car's motor effects and sudden offset jumps) and ultrasonic sensor. |
| `plot.py` | Top-down pictures, in floor coordinates |
| `jitter_test.py` | Measures tracking jitter and recommends `SMOOTH` |
| `sensor_test.ipynb` | Tests the car's own compass and ultrasonic sensor; saves every reading to `runs/sensor_test_*.json` |
| `sensors.py` | Compass heading from the raw magnetometer (works with the board upright), ultrasonic filtering, and `CarSensors`: each car's compass and ultrasonic state for the controller |
| `test_demo.py` | `python -m unittest -v test_demo` |

**Markers.** Each car carries one long solid triangle (about 2:1), tip forward, centred, with a different colour per car. The object carries the page's **Target** colour (one object per car: **Object 1**, **Object 2**, …). The goal is a flat dot on the floor in the page's **Goal marker** colour (`LIVE_GOAL = True`), or is taught by placing the object at the destination and running the goal cell (`LIVE_GOAL = False`).

**Physical setup that matters** (from the first real test): the marker must lie **flat and level**, mounted on a card across the top of the car rather than bent over the upright micro:bit. The object should be a box **as low as the ultrasonic sensors allow**: a tall cup hides cars behind it and appears shifted when viewed at an angle. The camera should be **high and pointing as straight down as possible**, covering about 1.2 m of floor.

**Car check.** Each car turns left then right, then drives forward and back. Turns are summed frame by frame, so readings can't wrap around, and every direction is cross-checked by its opposite. Consistent results correct reversed motors or a backwards triangle in software; inconsistent readings are reported instead of changing a setting. The check measures turn rate and speed, suggests firmware `FWD`/`SPIN` changes for cars much faster than the 20 cm/s / 3 rad/s design speed, and reports how often the marker is read back to front.

**One object per car** (`OBJECTS = "per car"`, page *Objects: 1 per bot*, up to 3 cars). As in the team's trained policy: each car pushes its own assigned object (`ASSIGN`, default car *i* → *Object i+1*) to the one shared goal. Each object gets its own place in the goal: evenly spread round it, about an object width apart, keeping the order in which the objects lie round the goal, so each arrives from its own side. A car whose object is delivered backs off it and waits; the run ends when all objects are in. Cars steer round every object, not just their own. Simulated (30 layouts, 2 cars): 30/30 delivered with a straight-down camera (median 15 s, cars touching 0.2 s per run); about 25/30 with the hard tilted camera, where failures are objects starting at the far side, where markers are too small to track, so place the objects in the middle or near part of the view. `OBJECTS = "shared"` keeps the one-object mode below.

**Working together.** Each car gets a lane behind the object when it is first seen and keeps it for the whole run, also while out of sight, so cars never swap sides. Every move, including reversing and a lost car's search moves, is checked against every other car, including the best guess for cars the camera cannot see. A move that would bring two cars closer than 1.1 car sizes becomes an arc away from the other car, or a turn on the spot. A car held up by a lower-priority car (pushing beats approaching, then the lower number) makes that car back off if it safely can. Simulated (30 layouts, tilted camera): time cars spend touching drops from 7.5 s to 3.4 s per run with 3 cars, and from 2.2 s to 0.2 s with a straight-down camera, with the same success rate.

**Front/back flips.** The page judges a triangle's front from its shape and sometimes gets it wrong. A car can't turn 180° between two frames, so the tracker turns such readings back round, and re-locks if its own reference was the wrong way round.

**Camera calibration** (`runner.calibrate_camera`; removed from the notebook because it was unreliable on real hardware, so a straight-down camera is the recommended setup). With the object out of view, each car drives to five points and turns a full circle at each. Every triangle has the same real length, so how its apparent length changes across the picture and with direction gives the camera's tilt. A fit is used only if it makes the lengths clearly more uniform; a camera looking straight down is left uncorrected. Picture edges and margins stay in picture units, since what limits tracking (the frame edge, markers too small to see) is a property of the picture.

**When tracking drops out.**
- **Brief loss** (glare, shadow, behind the object): the car keeps going on its last-seen position, predicted forward from its commands, for up to 0.8 s. The object's last position is held for up to 3 s.
- **Longer loss:** with `STOP_WHEN_HIDDEN = True` (the notebook default), every car waits after 0.8 s until the car is seen again, then carries on where it was. With `False`, the car retraces its path back to where it was last seen, then turns on the spot in steps, then backs up a little and looks again, for up to 25 s.
- **Leaving the picture:** a car lost while driving toward an edge marks that edge, and later targets keep further from it for the rest of the session.

**Car sensors in the demo** (`SENSORS = True`). Every car streams its raw magnetic field and ultrasonic distance about 8 times a second (`T<id>:<ms>` → `Y<id>:…`).
- **Calibration** (notebook step 4): all cars turn on the spot in short steps and read the compass at each stop with the motors off; the camera's headings at the stops set each compass's zero (back-to-front marker readings left out).
- **During the run** the zero is kept aligned whenever the camera sees a car clearly while it is not turning. It is also checked against the direction the car actually drives, which can never be back to front: if two straight drives disagree with the compass by more than 120°, its zero is turned round.
- **Back-to-front markers:** a camera heading more than 110° from the compass is turned round.
- **Brief dropouts:** a coasting car steers by its compass heading.
- **Driving out of view:** the car turns toward the middle of the view by compass and drives back (position dead-reckoned from its commands), going round the object.
- **Hidden object:** a car facing the object whose ultrasonic reading roughly agrees with where the object should be (within 8 cm or 35%) updates its position, so an object being pushed is followed.

Simulated benefit (100 layouts per cell, hard tilted camera, compass with the real car's errors; successes and median time):

| Condition | 1 car: off → on | 3 cars: off → on |
|---|---|---|
| No back-to-front markers | 100 → 100 (16 s) | 100 → 99 |
| Markers back to front for 2 s at a time | 87 (48 s) → 95 (31 s) | 92 (37 s) → 97 (30 s) |
| Same for 4 s at a time | 91 (57 s) → 97 (30 s) | 92 (36 s) → 96 (25 s) |
| 2 s flips, cars turn at 2 rad/s, controller assumes 3 | 80 (68 s) → 95 (45 s) | 92 (45 s) → 99 (35 s) |

**Sensor measurements** (`sensor_test.ipynb`, two real runs with one car, `runs/sensor_test_*_ble.json`):
- **Compass:** steady to 1.3–2.5° while still. Calibrated with the motors off, it agrees with the camera to 9° rms (near 12°, middle 7.5°, far 8.4°). The worst single reading was 25° off.
  - At the far spot, the camera's own heading was the jumpier of the two.
  - The car's own magnetic offset sometimes jumps by 3–4 µT (8–16°) after the motors run, so the compass needs to be re-aligned to the camera regularly.
  - Calibrating during a continuous spin gives 16° rms instead, because running motors move the field.
- **Ultrasonic:** within 3 cm from 10 to 50 cm when facing the object, and within 1 cm after a straight-line correction. In one approach it lost the object between about 30 and 18 cm and read something behind it (61–69 cm), so it should only be trusted when it roughly agrees with the camera.
- **Turn rate:** `SPIN` 12 gives no turn, 20 gives 1.65 rad/s and 30 gives 7.7 rad/s. 22 should give about 3 rad/s.

**Why not the trained RL policy?** `CameraHost` needs exactly 3 cars and 3 objects. The arrow page reports 1–4 cars and one Target. Once the phone packet carries three objects, `DemoBrain.decide()` is the place to switch to it for 3-car runs.

**Simulation results** (fast sim, 100 random layouts per row unless noted):

| Condition | 1 car | 3 cars |
|---|---|---|
| Camera straight down | 100 | 100 |
| Straight down; latency 0.18 s, heavy noise, motor flip, backwards triangle (each separately) | 100 | 100 |
| Tilted camera (far side 0.56× size), far markers undetectable, dark patch, object hides cars: **old behaviour** (40 layouts) | 5% | 12% |
| Same, current version, no calibration | 98 | 97 |
| Same, current version, with calibration | 95 | 100 |

(Before the car sensors and the longer search for lost cars; see the table above for those.)

Real cars will need tuning: see `PushParams`.

### Goal dot, three cars and safety settings

**Goal dot** (`LIVE_GOAL = True`). A flat dot on the floor (e.g. a 5 cm paper circle) marks the destination, in a colour used by no car, object or the floor. On the camera page choose **Goal marker** and tap it. The page then sends the goal with the cars and objects in every frame (packet format: [`../arrow/README.md`](../arrow/README.md)), so the destination follows the picture when the camera moves, for example when the phone is held by hand. One dot corrects for the camera shifting, not for its tilt, so keep it pointing straight down. While a car or object stands on the dot (objects pushed into the goal often do), its last-seen position is kept; with nothing near it, the cars stop after 3 s (`goal_hold`). `LIVE_GOAL = False` teaches a fixed goal as before, for a camera on a fixed mount. The camera page must be the current `arrow/index.html` (with *Goal marker*); the GitHub Pages site serves the `main` branch.

**Safety settings** (notebook setup; used in `sim` mode too):
- `STOP_WHEN_HIDDEN = True`: every car stops while any car's marker has been unseen for more than 0.8 s (`lost_grace`, the same as the coast time), and carries on where it was once the marker is back. Shorter flicker is ridden out as before. Use `False` with a tilted camera: far markers drop out so often there that the cars would hardly move (see the table).
- `MAX_SPIN_S = 4.0`: a run ends if a car keeps turning on the spot that long without a break (about two full turns at the real cars' turn rate). In normal runs the longest unbroken turn is typically 1.3 s and now and then up to 3 s, so a shorter limit ends good runs.

**Before any car moves** (`ble`), setup sends each car its ID and pings it, and repeats the check once the phone is streaming. A car that fails is reported as *missing or ambiguous*, *disconnected*, *ID write failed* (the laptop could not write to it) or *no firmware reply* (written, but no answer: check the firmware and the ID on the car's display). Step 2 also reports the camera's frame rate: below about 5 frames/s, lower *Detail* on the page and turn off other Bluetooth devices. If the phone stops sending during the car check, the check says so rather than reporting the markers as undetected. The laptop writes to the cars one at a time, and a car whose write fails is reconnected and sent its ID again.

Simulated (200 layouts per row, 3 cars, one 14 cm object each, the real cars' speeds and turn rates (6.8–15.6 cm/s, 2.5–3.5 rad/s), markers missing for about 0.3 s at a time, the goal dot hidden whenever something stands on it, compass and ultrasonic on). *On target*: the objects really are within 6.3 cm of their places at the goal, measured on the floor.

| Setup | Delivered | On target | Median time |
|---|---|---|---|
| Fixed goal, steady camera | 84% | 84% | 35 s |
| Fixed goal, hand-held camera | 96% | 89% | 48 s |
| Goal dot, hand-held camera; all cars stop at once when any marker or the goal dot is missing, restarting the plan; 2 s turn limit; no smoothing | 8% | 8% | 136 s |
| **Goal dot, hand-held camera, current settings** | **96%** | **92%** | **39 s** |
| Goal dot, steady camera, current settings | 90% | 88% | 37 s |
| Goal dot, hand-held camera, current settings, 2 cars | 99% | 95% | 35 s |
| Hard tilted camera, fixed goal | 56% | 30% | 54 s |
| Hard tilted + hand-held camera, goal dot, `STOP_WHEN_HIDDEN` on / off | 4% / 49% | 2% / 24% | |
