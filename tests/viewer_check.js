// Called by tests/test_viewer.py: decode a .splat, print covariances and a depth order as JSON.
const fs = require("fs");
const { decodeSplat, depthOrder } = require("../viewer/splat-math.js");
const buf = fs.readFileSync(process.argv[2]);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const { N, data } = decodeSplat(ab);
const order = depthOrder(data, N, [0, 0, 1]);
process.stdout.write(JSON.stringify({ N, data: Array.from(data), order: Array.from(order) }));
