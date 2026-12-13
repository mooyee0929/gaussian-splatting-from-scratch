// Pure functions shared by the viewer and its tests (no DOM, no WebGL).
"use strict";

// Decode the 32-byte .splat records into per-Gaussian [x, y, z, s00, s01, s02, s11, s12, s22]
// (3D covariance from scale and quantised quaternion) and RGBA bytes.
function decodeSplat(buffer) {
  const N = Math.floor(buffer.byteLength / 32);
  const f = new Float32Array(buffer, 0, N * 8), u = new Uint8Array(buffer, 0, N * 32);
  const data = new Float32Array(N * 9), rgba = new Uint8Array(N * 4);
  for (let i = 0; i < N; i++) {
    const sx = f[8 * i + 3], sy = f[8 * i + 4], sz = f[8 * i + 5];
    let w = (u[32 * i + 28] - 128) / 128, x = (u[32 * i + 29] - 128) / 128,
        y = (u[32 * i + 30] - 128) / 128, z = (u[32 * i + 31] - 128) / 128;
    const qn = Math.hypot(w, x, y, z) || 1;
    w /= qn; x /= qn; y /= qn; z /= qn;
    const r = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
               2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
               2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
    const M = [r[0] * sx, r[1] * sy, r[2] * sz, r[3] * sx, r[4] * sy, r[5] * sz, r[6] * sx, r[7] * sy, r[8] * sz];
    const s = (a, b) => M[3 * a] * M[3 * b] + M[3 * a + 1] * M[3 * b + 1] + M[3 * a + 2] * M[3 * b + 2];
    data.set([f[8 * i], f[8 * i + 1], f[8 * i + 2], s(0, 0), s(0, 1), s(0, 2), s(1, 1), s(1, 2), s(2, 2)], 9 * i);
    rgba.set(u.subarray(32 * i + 24, 32 * i + 28), 4 * i);
  }
  return { N, data, rgba };
}

// Back-to-front order along the viewing direction `fwd` (16-bit counting sort, stable).
function depthOrder(data, N, fwd, order, key) {
  order = order || new Uint32Array(N);
  key = key || new Uint16Array(N);
  let lo = Infinity, hi = -Infinity;
  const depth = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const d = fwd[0] * data[9 * i] + fwd[1] * data[9 * i + 1] + fwd[2] * data[9 * i + 2];
    depth[i] = d;
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  const scale = 65535 / Math.max(hi - lo, 1e-6);
  const counts = new Uint32Array(65536);
  for (let i = 0; i < N; i++) { key[i] = (hi - depth[i]) * scale; counts[key[i]]++; }  // far first
  for (let k = 1; k < 65536; k++) counts[k] += counts[k - 1];
  for (let i = N - 1; i >= 0; i--) order[--counts[key[i]]] = i;
  return order;
}

if (typeof module !== "undefined") module.exports = { decodeSplat, depthOrder };
