# demo: Cutebots push an object to a goal

Open **`swarm_demo.ipynb`** and run it top to bottom. `MODE = "sim"` needs no hardware. `MODE = "ble"` uses the real cars, plus the phone running the **arrow** camera page at **https://noel-prog1.github.io/ECE4001_Capstone/arrow/** (source: `../Cutebot_Arrow_Update/phone_camera.html`). It works with **1 to 4 cars**: list their micro:bit names in `NAMES`, robot 0 first.

```
phone arrow page ─BLE─▶ scene.Tracker ─▶ controller.DemoBrain ─▶ protocol line ─BLE─▶ cars
 1 triangle / car        decode poses      approach/align/push     "C123:154"        (firmware/cutebot_ble.ts)
 + Target on object      (view units)      in car lengths
```

| File | What it does |
|---|---|
| `swarm_demo.ipynb` | The demo: connect → camera → car check → goal → run → results |
| `scene.py` | Decodes arrow-page packets. Front *i* belongs to car *i*, unlike `laptop_hub.parse_scene`. View frame: x right, y up, heading anticlockwise. |
| `controller.py` | Cooperative push for any number of cars. It predicts each car's pose from the commands sent since the frame was taken, which compensates for latency. |
| `runner.py` | Live loop (one command every 140 ms; stops on stale camera data). Car check and goal teaching. |
| `sim.py` | Simulated cars, object and camera: same packets, same firmware rules, policy-simulator speeds |
| `plot.py` | Top-down pictures |
| `test_demo.py` | `python -m unittest -v test_demo` |

**Markers.** Each car carries one long solid triangle (about 2:1), tip forward, centred, with a different colour per car. The object carries the page's **Target** colour. The goal is taught by placing the object at the destination and running the goal cell.

**Car check.** Each car rotates and then drives briefly. This verifies that `NAMES` order matches the colours, that rotate-left turns anticlockwise, and that the triangle points forward. It also measures turn rate and speed. Reversed motors and backwards triangles are corrected in software.

**Why not the trained RL policy?** `CameraHost` needs exactly 3 cars and 3 objects. The arrow page reports 1–4 cars and one Target. Once the phone packet carries three objects, `DemoBrain.decide()` is the place to switch to it for 3-car runs.

**Simulation results** (fast sim, 100 random layouts each): 1–3 cars delivered 100/100 in every tested condition, which were:
- baseline
- camera latency 0.18 s
- 6 mm / 5° noise with 10% dropped frames
- cars turning at 2 rad/s or driving at 0.12 m/s while the controller assumes faster
- reversed motors
- a backwards triangle

4 cars: 99–100/100. Real cars will need tuning: see `PushParams`.
