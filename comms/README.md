# comms: phone → laptop → Cutebots

```
 phone (arrow page) ──BLE──▶ LAPTOP ──BLE UART──▶ Cutebot 0
   colour tracking            peripheral role: phone     one command line, ─▶ Cutebot 1
   on the phone itself        central role: each car     same for all      ─▶ ...
```

The laptop holds one Bluetooth connection to the phone plus one per car (1 to 10 cars; the demo is tested with 1–4). Every car runs the same firmware. This laptop's Intel adapter supports both roles at the same time.

For the full camera → controller → cars demo, see [`../demo/`](../demo/README.md).

## Files

| File | What it is |
|---|---|
| `protocol.py` | Wire format, plus `BotReceiver`, a Python copy of the firmware logic |
| `links.py` | `BleDirectLink` (real cars), `SimLink` (fake cars), `Pinger` (latency) |
| `laptop_hub.py` | The team's BLE hub (originally from `reference/files.zip`), used by `BleDirectLink` |
| `firmware/cutebot_ble.ts` | MakeCode program for every car |
| `link_test.py` | Latency, motion and watchdog test (command line) |
| `phone_test.py` | Phone page → laptop link on its own: prints the packets it receives |
| `test_comms.py` | Hardware-free tests: `python -m unittest -v test_comms` |

## Protocol

```
I<id>                   laptop → one car after every (re)connect: "you are robot <id>"
C<seq>:<a0>..<aN-1>     laptop → all cars, one slot per car, e.g. C1042:15x
                        a = action 0..6, x = tracking invalid → stop
S                       emergency stop
P<id>:<n> / R<id>:<n>   ping / reply, for latency measurement
T<id>:<ms>              laptop → one car: sensor telemetry every <ms> ms (0 = off)
Y<id>:<mx>,<my>,<mz>,<cm>  car → laptop: magnetic field (µT, board axes), ultrasonic cm (0 = no echo)
```

* **Which car is which** is decided in one place: the `names` list on the laptop, robot 0 first. Each micro:bit has a fixed 5-letter name (press **B** on the car to scroll it). On every connect the laptop sends that car its ID. A car without an ID ignores all commands, so a rebooted car can't drive as the wrong robot.
* Robot 0 wears the page's "Bot 1" colour, robot 1 "Bot 2", and so on.
* Each car reads only its own slot and ignores duplicate or out-of-order sequence numbers. It **stops by itself if no command arrives for 300 ms**, and immediately on disconnect.
* If a car drops, or a write to it fails, the laptop reconnects it and re-sends its ID automatically.
* The laptop writes to the cars one at a time (writes to several cars at once on the same adapter are unreliable). Pings and telemetry requests go only to the car they name.
* `BleDirectLink.check_commands()` checks every car without moving it: it re-sends the ID and pings the firmware, reporting *OK*, *missing or ambiguous*, *disconnected*, *ID write failed* or *no firmware reply*. The demo notebook runs it before any car moves.

## Flashing the cars

MakeCode (https://makecode.microbit.org), micro:bit V2:

1. Extensions: add `bluetooth` and `Cutebot` (ELECFREAKS). Remove `radio`.
2. Project Settings → Bluetooth Pairing → *No Pairing Required*.
3. JavaScript view: paste `firmware/cutebot_ble.ts`. Check the Problems panel is empty, then Download.

`pip install bleak`. Turn off other Bluetooth devices on the laptop (headphones, controllers) during runs, because they share the same radio.

## Link checks (command line)

```
python link_test.py --link sim --drive                    # no hardware
python link_test.py --link ble --names guvop              # ping one car
python link_test.py --link ble --names guvop --drive      # wheels off the floor: turn, then watchdog stop
python link_test.py --link ble --names a b c --drive      # cars must turn one at a time, in robot order
python link_test.py --link ble --names guvop --phone      # ping while the phone streams
```

Only one program can host the phone link at a time, so close the demo notebook or `phone_test.py` first. A car that isn't found during the startup scan isn't retried; switch every car on before starting.

## Phone packets

The arrow page (`../arrow/`) sends one of two formats, 0–254 across/down the picture, 255 = not seen:

```
one shared object:   [N, target x,y, rear x,y * N, front x,y * N]                 N <= 4
one object per car:  [0x80 | N, object x,y * N, rear x,y * N, front x,y * N]      N <= 3, 1 + 6N bytes
with a goal dot:     [0x40 | (0x80 per car) | N, goal x,y, then as above]          7-bit values, packed, <= 19 bytes
```

The second is what the trained policy (`reference/Cutebot_Project.zip`) needs: one assigned object per car, all pushed to one goal. The third is sent once the page's *Goal marker* colour is taught (details in `../arrow/README.md`). `demo/scene.decode_arrow_packet` decodes all three; `laptop_hub.parse_scene` only understands the first (the raw bytes are passed on either way).
