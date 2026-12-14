// Minimal WebGL2 viewer (needs splat-math.js) for the 32-byte .splat format written by `gs export`.
// Gaussians are depth-sorted on the CPU (16-bit counting sort) and drawn back to front as
// instanced quads; each quad's shape comes from the EWA-projected 2D covariance.
"use strict";

const canvas = document.getElementById("c");
const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true });
const msg = (t) => (document.getElementById("msg").textContent = t);
if (!gl) msg("WebGL2 is not available in this browser.");

const VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 corner;
layout(location=1) in vec3 center;
layout(location=2) in vec4 color;
layout(location=3) in vec3 covA;   // s00 s01 s02
layout(location=4) in vec3 covB;   // s11 s12 s22
uniform vec3 R0, R1, R2, T;         // world-to-camera (OpenCV: x right, y down, z forward)
uniform vec2 focal, principal, viewport;
uniform float maxRadius;            // > 0: drop splats whose 3-sigma radius exceeds this (pixels)
out vec4 vColor;
out vec2 vPos;
void main() {
  vec3 p = vec3(dot(R0, center), dot(R1, center), dot(R2, center)) + T;
  if (p.z < 0.2) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  mat3 S = mat3(covA.x, covA.y, covA.z, covA.y, covB.x, covB.y, covA.z, covB.y, covB.z);
  float iz = 1.0 / p.z;
  // Jacobian at a clamped position (|x/z| <= 1.3 tan(fov/2)), as the CUDA renderer and the original
  // 3DGS code do. Without it, Gaussians just outside the view and close to the camera get an
  // exploding Jacobian and turn into screen-wide translucent sheets: the "fog".
  vec2 lim = 1.3 * 0.5 * viewport / focal;
  vec2 txy = p.z * clamp(p.xy * iz, -lim, lim);
  vec3 j0 = vec3(focal.x * iz, 0.0, -focal.x * txy.x * iz * iz);
  vec3 j1 = vec3(0.0, focal.y * iz, -focal.y * txy.y * iz * iz);
  mat3 W = mat3(R0, R1, R2);        // columns = rows of R, i.e. W = R^T
  vec3 t0 = W * j0, t1 = W * j1;     // rows of J R
  float a = dot(t0, S * t0) + 0.3, b = dot(t0, S * t1), c = dot(t1, S * t1) + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  if (maxRadius > 0.0 && 3.0 * sqrt(l1) > maxRadius) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec2 v1 = abs(b) > 1e-8 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1, 0) : vec2(0, 1));
  vec2 ax1 = 3.0 * sqrt(l1) * v1, ax2 = 3.0 * sqrt(l2) * vec2(-v1.y, v1.x);
  vec2 px = focal * p.xy * iz + principal + corner.x * ax1 + corner.y * ax2;
  vec2 ndc = vec2(px.x / viewport.x * 2.0 - 1.0, 1.0 - px.y / viewport.y * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  vColor = color;
  vPos = 3.0 * corner;
}`;
const FS = `#version 300 es
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 frag;
void main() {
  float alpha = min(0.99, vColor.a * exp(-0.5 * dot(vPos, vPos)));
  if (alpha < 1.0 / 255.0) discard;
  frag = vec4(vColor.rgb * alpha, alpha);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const U = {};
for (const k of ["R0", "R1", "R2", "T", "focal", "principal", "viewport", "maxRadius"]) U[k] = gl.getUniformLocation(prog, k);

const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
const fbuf = gl.createBuffer();   // per instance: center(3) covA(3) covB(3) floats
const cbuf = gl.createBuffer();   // per instance: rgba bytes
gl.bindBuffer(gl.ARRAY_BUFFER, fbuf);
for (const [loc, off] of [[1, 0], [3, 12], [4, 24]]) {
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 36, off);
  gl.vertexAttribDivisor(loc, 1);
}
gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
gl.enableVertexAttribArray(2);
gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 4, 0);
gl.vertexAttribDivisor(2, 1);

let N = 0, data = null, rgba = null, sortedF = null, sortedC = null, depthKey = null, order = null;

function load(buffer) {
  ({ N, data, rgba } = decodeSplat(buffer));
  sortedF = new Float32Array(N * 9);
  sortedC = new Uint8Array(N * 4);
  depthKey = new Uint16Array(N);
  order = new Uint32Array(N);
  needSort = true;
  document.getElementById("stats").textContent = `${N.toLocaleString()} Gaussians`;
}

// Camera: world-to-camera rotation rows + translation; orbit about `target`.
const cam = { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], pos: [0, 0, -3], target: [0, 0, 0], f: 1.0 };
let cameras = [], needSort = true, lastSortR = null;

function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); }
function rot(v, k, ang) {  // Rodrigues: rotate v about unit axis k
  const c = Math.cos(ang), s = Math.sin(ang), kv = cross(k, v), d = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  return v.map((vi, i) => vi * c + kv[i] * s + k[i] * d * (1 - c));
}
function axes() { return [cam.R.slice(0, 3), cam.R.slice(3, 6), cam.R.slice(6, 9)]; } // x, y(down), z(fwd) in world
function setAxes(x, y, z) { cam.R = [...x, ...y, ...z]; }
function orbit(dx, dy) {
  // Yaw about the world up vector, then pitch about the camera x axis, both around target.
  const up = cameras.up || [0, -1, 0];
  const a1 = -dx * 0.005, a2 = -dy * 0.005;
  let [x, y, z] = axes();
  let rel = cam.pos.map((p, i) => p - cam.target[i]);
  [rel, x, y, z] = [rel, x, y, z].map((v) => rot(v, up, a1));
  [rel, y, z] = [rel, y, z].map((v) => rot(v, norm(x), a2));
  cam.pos = cam.target.map((t, i) => t + rel[i]);
  setAxes(norm(x), norm(y), norm(z));
}
function pan(dx, dy) {
  const [x, y] = axes();
  const d = Math.hypot(...cam.pos.map((p, i) => p - cam.target[i])) * 0.0015;
  for (let i = 0; i < 3; i++) { const m = -(x[i] * dx + y[i] * dy) * d; cam.pos[i] += m; cam.target[i] += m; }
}
function zoom(s) {
  for (let i = 0; i < 3; i++) cam.pos[i] = cam.target[i] + (cam.pos[i] - cam.target[i]) * s;
}
function useCamera(k) {
  const c = cameras[k];
  if (!c) return;
  cam.R = c.R.flat();
  const [x, y, z] = axes();
  cam.pos = [0, 1, 2].map((i) => -(x[i] * c.t[0] + y[i] * c.t[1] + z[i] * c.t[2]));
  cam.f = c.fx / c.width;
  const d = Math.hypot(...cam.pos.map((p, i) => p - cameras.center[i]));
  cam.target = cam.pos.map((p, i) => p + z[i] * d);
  needSort = true;
}

function sortByDepth() {
  depthOrder(data, N, axes()[2], order, depthKey);
  for (let j = 0; j < N; j++) {
    const i = order[j];
    sortedF.set(data.subarray(9 * i, 9 * i + 9), 9 * j);
    sortedC.set(rgba.subarray(4 * i, 4 * i + 4), 4 * j);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, fbuf);
  gl.bufferData(gl.ARRAY_BUFFER, sortedF, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
  gl.bufferData(gl.ARRAY_BUFFER, sortedC, gl.DYNAMIC_DRAW);
  lastSortR = cam.R.slice();
}

function frame() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (N > 0) {
    const moved = !lastSortR || cam.R.some((v, i) => Math.abs(v - lastSortR[i]) > 0.02);
    if (needSort || moved) { sortByDepth(); needSort = false; }
    const [x, y, z] = axes();
    const t = [0, 1, 2].map((r) => -(axes()[r][0] * cam.pos[0] + axes()[r][1] * cam.pos[1] + axes()[r][2] * cam.pos[2]));
    gl.uniform3fv(U.R0, x); gl.uniform3fv(U.R1, y); gl.uniform3fv(U.R2, z); gl.uniform3fv(U.T, t);
    gl.uniform2f(U.focal, cam.f * w, cam.f * w);
    gl.uniform2f(U.principal, w / 2, h / 2);
    gl.uniform2f(U.viewport, w, h);
    gl.uniform1f(U.maxRadius, hideHuge ? Math.max(w, h) : 0.0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
  }
  requestAnimationFrame(frame);
}

let drag = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => (drag = null));
canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  drag.pan ? pan(dx, dy) : orbit(dx, dy);
});
// Wheel: lens zoom (focal length), so the camera stays where it was trained and does not fly into
// near-camera floaters. Shift+wheel: dolly (move the camera), the old behaviour.
let hideHuge = false;
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (e.shiftKey) zoom(Math.exp(e.deltaY * 0.001));
  else cam.f = Math.min(20, Math.max(0.1, cam.f * Math.exp(-e.deltaY * 0.001)));
}, { passive: false });
window.addEventListener("keydown", (e) => {
  if (e.key >= "1" && e.key <= "9") useCamera(Number(e.key) - 1);
  if (e.key === "h") { hideHuge = !hideHuge; msg(hideHuge ? "hiding screen-covering splats (h to show)" : ""); }
});

async function fetchScene(name) {
  msg(`loading ${name} ...`);
  const [buf, cams] = await Promise.all([
    fetch(`scenes/${name}.splat`, { cache: "no-cache" }).then((r) => r.arrayBuffer()),
    fetch(`scenes/${name}.cameras.json`, { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  load(buf);
  if (cams) { cameras = cams.cameras; cameras.up = cams.up; cameras.center = cams.center; useCamera(0); }
  msg("");
}
document.getElementById("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) { load(await f.arrayBuffer()); cameras = []; }
});
fetch("scenes/index.json", { cache: "no-cache" }).then((r) => r.json()).then((list) => {
  const sel = document.getElementById("scene");
  for (const s of list) sel.add(new Option(s, s));
  sel.addEventListener("change", () => fetchScene(sel.value));
  if (list.length) fetchScene(list[0]);
}).catch(() => msg("No scenes/index.json: open a .splat file instead."));
requestAnimationFrame(frame);
