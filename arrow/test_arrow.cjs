const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(__dirname + "/index.html", "utf8");
const pure = html.split("/*PURE*/")[1].split("/*END_PURE*/")[0];
const { analyze, arrowPose, buildPacket, buildObjectsPacket, buildLiveGoalPacket } = vm.runInNewContext(
  pure + "\n({ analyze, arrowPose, buildPacket, buildObjectsPacket, buildLiveGoalPacket })", { MIN_BLOB: 4, NO_VALUE: 255 }
);

const w = 320, h = 240;
const colors = [[230,230,0], [255,0,0], [0,255,0], [0,0,255]];
const refs = [60, 0, 120, 240].map(h => ({h, s:1, v:1}));
for (let degrees = 0; degrees < 360; degrees += 15) {
  const angles = [degrees, degrees + 90, degrees + 180].map(d => d*Math.PI/180);
  const centers = [[40,40], [100,110], [160,170], [240,110]];
  const image = new Uint8ClampedArray(w*h*4).fill(255);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    centers.forEach(([cx, cy], i) => {
      const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
      const a = angles[i-1], u = dx*Math.cos(a) + dy*Math.sin(a),
            v = -dx*Math.sin(a) + dy*Math.cos(a);
      const inside = i === 0 ? Math.hypot(dx, dy) < 5 :
        u >= -12 && u <= 12 && Math.abs(v) <= (12-u)/4;
      if (inside) image.set(colors[i], (y*w + x)*4);
    });
  }
  const blobs = analyze(image, w, h, refs, 12);
  const poses = blobs.slice(1).map(b => arrowPose(b[0], w));
  poses.forEach((p, i) => {
    const a = angles[i];
    assert.ok(p);
    assert.ok(Math.hypot(p.x-centers[i+1][0], p.y-centers[i+1][1]) <= 2);
    const measured = Math.atan2(p.front.y-p.rear.y, p.front.x-p.rear.x);
    assert.ok(Math.cos(measured-a) > Math.cos(8*Math.PI/180));
  });
  const packet = buildPacket(blobs[0][0], poses, w, h);
  assert.equal(packet.length, 15);
  assert.equal(packet[0], 3);
  assert.ok(packet.slice(1).every(v => v < 255));
  poses[1] = null;
  const missing = buildPacket(blobs[0][0], poses, w, h);
  for (const i of [5, 6, 11, 12]) assert.equal(missing[i], 255);
  if (process.argv.includes("--packet") && degrees === 0) {
    console.log(JSON.stringify(Array.from(missing)));
  }
}
// one object per bot: [0x80 | N, objects, rears, fronts], 1 + 6N bytes
{
  const objs = [{x: 32, y: 24}, null, {x: 160, y: 120}];
  const poses = [{rear: {x: 0, y: 0}, front: {x: 320, y: 240}}, null,
                 {rear: {x: 160, y: 0}, front: {x: 160, y: 240}}];
  const pk = buildObjectsPacket(objs, poses, 320, 240);
  assert.equal(pk.length, 19);
  assert.equal(pk[0], 0x80 | 3);
  assert.deepEqual(Array.from(pk.slice(1, 7)), [25, 25, 255, 255, 127, 127]);
  assert.deepEqual(Array.from(pk.slice(7, 13)), [0, 0, 255, 255, 127, 0]);
  assert.deepEqual(Array.from(pk.slice(13, 19)), [254, 254, 255, 255, 127, 254]);
}
if (!process.argv.includes("--packet")) console.log("PASS: three robot IDs, 24 rotations, center, heading and missing data; one-object-per-bot packet.");

// Matches the three-car decoding fixture in demo/test_demo.py.
const goalPacket = buildLiveGoalPacket({x: 160, y: 120},
  [{x: 0, y: 240}, null, {x: 320, y: 0}],
  [{rear: {x: 0, y: 0}, front: {x: 320, y: 240}}, null,
   {rear: {x: 160, y: 0}, front: {x: 160, y: 240}}], 320, 240, true);
assert.deepEqual(Array.from(goalPacket),
  [195, 191, 31, 192, 255, 255, 251, 1, 0, 192, 255, 255, 3, 248, 253, 255, 255, 207, 15]);
if (process.argv.includes("--goal-packet")) console.log(JSON.stringify(Array.from(goalPacket)));
