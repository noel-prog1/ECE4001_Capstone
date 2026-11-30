# demo: Cutebots push an object to a goal

Open **`swarm_demo.ipynb`** and run it top to bottom. `MODE = "sim"` needs no hardware. `MODE = "ble"` uses the real cars, plus the phone running the **arrow** camera page at **https://noel-prog1.github.io/ECE4001_Capstone/arrow/** (source: `../Cutebot_Arrow_Update/phone_camera.html`). It works with **1 to 4 cars**: list their micro:bit names in `NAMES`, robot 0 first.

```
phone arrow page ─BLE─▶ scene.Tracker ─────────▶ controller.DemoBrain ─▶ protocol line ─BLE─▶ cars
 1 triangle / car        decode, remove camera     memory, recovery,       "C123:154"        (firmware/cutebot_ble.ts)
 + Target on object      tilt (Rectifier)          approach/align/push
```

| File | What it does |
|---|---|
| `swarm_demo.ipynb` | The demo: connect → camera → car check → **camera calibration** → goal → run → results |
| `scene.py` | Decodes arrow-page packets (front *i* belongs to car *i*). `Rectifier` learns the camera's tilt; `ViewBounds` is the usable part of the picture. |
| `controller.py` | Cooperative push for any number of cars, in floor coordinates. Predicts each car's pose from the commands sent since the frame, keeps lost cars and the object on their last-seen positions, makes lost cars retrace their path, and learns where cars leave the picture. |
| `runner.py` | Live loop (one command every 140 ms; stops on stale camera data), car check, calibration drive, goal teaching. |
| `sim.py` | Simulated cars, object and camera: same packets, same firmware rules, policy-simulator speeds. The camera can be tilted, with far markers too small to detect, darker patches and the object hiding cars. |
| `plot.py` | Top-down pictures, in floor coordinates |
| `jitter_test.py` | Measures tracking jitter and recommends `SMOOTH` |
| `test_demo.py` | `python -m unittest -v test_demo` |

**Markers.** Each car carries one long solid triangle (about 2:1), tip forward, centred, with a different colour per car. The object carries the page's **Target** colour. The goal is taught by placing the object at the destination and running the goal cell.

**Car check.** Each car rotates and then drives briefly. This verifies that `NAMES` order matches the colours, that rotate-left turns anticlockwise, and that the triangle points forward. It also measures turn rate and speed. Reversed motors and backwards triangles are corrected in software.

**Camera calibration.** With the object out of view, each car drives to five points and turns a full circle at each. Every triangle has the same real length, so how its apparent length changes across the picture and with direction gives the camera's tilt. A fit is used only if it makes the lengths clearly more uniform; a camera looking straight down is left uncorrected. Picture edges and margins stay in picture units, since what limits tracking (the frame edge, markers too small to see) is a property of the picture.

**When tracking drops out.**
- **Brief loss** (glare, shadow, behind the object): the car keeps going on its last-seen position, predicted forward from its commands, for up to 0.8 s. The object's last position is held for up to 3 s.
- **Longer loss:** the car retraces its path back to where it was last seen, then turns on the spot in steps until the camera finds it.
- **Leaving the picture:** a car lost while driving toward an edge marks that edge, and later targets keep further from it for the rest of the session.

**Why not the trained RL policy?** `CameraHost` needs exactly 3 cars and 3 objects. The arrow page reports 1–4 cars and one Target. Once the phone packet carries three objects, `DemoBrain.decide()` is the place to switch to it for 3-car runs.

**Simulation results** (fast sim, 100 random layouts per row unless noted):

| Condition | 1 car | 3 cars |
|---|---|---|
| Camera straight down | 100 | 100 |
| Straight down; latency 0.18 s, heavy noise, motor flip, backwards triangle (each separately) | 100 | 100 |
| Tilted camera (far side 0.56× size), far markers undetectable, dark patch, object hides cars: **old behaviour** (40 layouts) | 5% | 12% |
| Same, current version, no calibration | 98 | 97 |
| Same, current version, with calibration | 95 | 100 |

Real cars will need tuning: see `PushParams`.
