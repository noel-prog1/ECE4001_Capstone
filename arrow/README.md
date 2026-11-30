# arrow: phone camera page

The overhead phone tracks one coloured triangle per car, plus the object, and sends the positions to the laptop over Bluetooth.

**Live page:** https://noel-prog1.github.io/ECE4001_Capstone/arrow/ (GitHub Pages serves `main`; this file is the same as `main:arrow/index.html`).

## Markers

One solid triangle per car, about twice as long as its base is wide, tip forward, centred on the car. It must lie **flat and level** on a card across the top of the car. Use a different bright matte colour for each car and for the object (**Target**).

## Use

1. Mount the phone high above the floor, looking as straight down as possible.
2. **Camera** picks the lens (ultra-wide gives the most floor). **Zoom** appears when the phone supports it. **Detail** trades analysis resolution against frame rate.
3. Select each car, or Target, and tap inside its marker in the preview to teach its colour.
4. **Connect to laptop** once the laptop program is advertising (the demo notebook, or `comms/phone_test.py`).

The dot should stay on the pointed end as each triangle moves and turns. The packet format is described in `comms/laptop_hub.py`: one front and one rear point per car, derived from its triangle, plus the Target.

## Test

`node test_arrow.cjs` checks the detection code on synthetic markers, with no phone needed.
