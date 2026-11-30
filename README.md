# ECE4001 Capstone: SwarmRob

Micro:bit Cutebots work together to push an object to a goal, guided by an overhead phone camera. A laptop runs the controller and talks to the phone and every car over Bluetooth.

```
phone camera page ──BLE──▶ laptop: tracker + controller ──BLE UART──▶ Cutebots
 (arrow/)                    (demo/, comms/)                            (comms/firmware/)
```

## Folders

| Folder | Contents |
|---|---|
| [`demo/`](demo/README.md) | **Start here.** `swarm_demo.ipynb` runs the whole system (or a simulation); `sensor_test.ipynb` tests the cars' compass and ultrasonic sensor |
| [`comms/`](comms/README.md) | Wire protocol, Bluetooth links, car firmware (`firmware/cutebot_ble.ts`), link test tools |
| [`arrow/`](arrow/README.md) | The phone camera page (one triangle marker per car), served at https://noel-prog1.github.io/ECE4001_Capstone/arrow/ |
| [`reference/`](reference/README.md) | Team material: the trained policy project, the original hub code, the simulation requirements |

`index.html` at the top level is the original two-marker camera page, served at the site root.

## Quick start

```
pip install bleak numpy matplotlib nbformat
cd demo
python -m unittest test_demo          # hardware-free tests
```

Then open `demo/swarm_demo.ipynb`: `MODE = "sim"` needs no hardware; `MODE = "ble"` needs the flashed cars (see `comms/README.md`) and the phone page.
