# Cutebot phone camera arrow test

Use one solid colored triangle per robot. Make it about twice as long as its
base is wide. Use a different bright matte color for each bot and the target.
Place the midpoint from the tip to the base over the center of the bot and
point the tip forward.

Replace the contents of the page served by the team's HTTPS site with this
phone_camera.html when ready to test. Open it on the Pixel in the browser
used for the team's camera and Bluetooth test. Start with one triangle on
the floor. A Cutebot and Bluetooth are optional for the preview test.

1. Put the phone 3 to 4 ft above the floor with the full field visible.
2. Select one bot, choose Bot 1 arrow, then tap inside the triangle in the
   preview to teach its color.
3. Move the triangle from the center to each corner and rotate it. The dot
   should stay on the pointed end. Cover it and the indicator should disappear.
4. Repeat with three different colored triangles in view at the same time.
5. For the Bluetooth check, run the team's laptop_hub.py, connect from the
   phone, and use the hub's camera command to check that the data arrives.

The code estimates the long axis of each colored blob. The narrow end is
the front. The laptop receives the same wire format as before, with virtual
rear and front points calculated from that one marker. The laptop decoder
still exposes fronts without IDs, and this packet still has one target and
no capture timestamp. Full policy integration needs the three-object
packet and timing work described in the team's requirements.

Run node test_arrow.cjs to test synthetic markers without hardware.
