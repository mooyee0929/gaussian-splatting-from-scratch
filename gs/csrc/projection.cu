// Fused per-Gaussian preprocessing: EWA projection to a 2D Gaussian plus SH colour, with a
// handwritten backward. Matches gs/projection.py and gs/sh.py (same clamps and culling).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

constexpr int TILE = 16;
constexpr float NEAR_PLANE = 0.2f;
constexpr float LOW_PASS = 0.3f;

__constant__ float SH_C0 = 0.28209479177387814f;
__constant__ float SH_C1 = 0.4886025119029199f;
__constant__ float SH_C2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
                               -1.0925484305920792f, 0.5462742152960396f};
__constant__ float SH_C3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
                               0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
                               -0.5900435899266435f};

// SH coefficients, either one (N, K, 3) array (sh0 = sh, shN = sh + 3, s0 = sN = K) or two
// arrays (N, 1, 3) and (N, K - 1, 3) (s0 = 1, sN = K - 1). Strides count coefficients.
struct SH {
    const float* sh0;
    const float* shN;
    int s0, sN;
    __device__ __forceinline__ const float* at(int i, int k) const {
        return k == 0 ? sh0 + 3 * (i * s0) : shN + 3 * (i * sN + k - 1);
    }
};
struct DSH {
    float* sh0;
    float* shN;
    int s0, sN;
    __device__ __forceinline__ float* at(int i, int k) const {
        return k == 0 ? sh0 + 3 * (i * s0) : shN + 3 * (i * sN + k - 1);
    }
};

constexpr float ALPHA_MIN = 1.0f / 255.0f;

struct Cam {
    float R[9];
    float t[3];
    float c[3];  // camera centre
    float fx, fy, cx, cy;
    int width, height;
};

// SH basis values at unit direction d; returns the number of bases used.
__device__ __forceinline__ void sh_basis(int degree, float x, float y, float z, float* b) {
    b[0] = SH_C0;
    if (degree < 1) return;
    b[1] = -SH_C1 * y;
    b[2] = SH_C1 * z;
    b[3] = -SH_C1 * x;
    if (degree < 2) return;
    const float xx = x * x, yy = y * y, zz = z * z;
    b[4] = SH_C2[0] * x * y;
    b[5] = SH_C2[1] * y * z;
    b[6] = SH_C2[2] * (2.0f * zz - xx - yy);
    b[7] = SH_C2[3] * x * z;
    b[8] = SH_C2[4] * (xx - yy);
    if (degree < 3) return;
    b[9] = SH_C3[0] * y * (3.0f * xx - yy);
    b[10] = SH_C3[1] * x * y * z;
    b[11] = SH_C3[2] * y * (4.0f * zz - xx - yy);
    b[12] = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
    b[13] = SH_C3[4] * x * (4.0f * zz - xx - yy);
    b[14] = SH_C3[5] * z * (xx - yy);
    b[15] = SH_C3[6] * x * (xx - 3.0f * yy);
}

// Gradient of sum_k w_k * basis_k(d) with respect to the (unit) direction d.
__device__ __forceinline__ float3 sh_basis_grad(int degree, float x, float y, float z,
                                                const float* w) {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (degree < 1) return make_float3(0.0f, 0.0f, 0.0f);
    gy += -SH_C1 * w[1];
    gz += SH_C1 * w[2];
    gx += -SH_C1 * w[3];
    if (degree >= 2) {
        gx += SH_C2[0] * y * w[4];
        gy += SH_C2[0] * x * w[4];
        gy += SH_C2[1] * z * w[5];
        gz += SH_C2[1] * y * w[5];
        gx += SH_C2[2] * -2.0f * x * w[6];
        gy += SH_C2[2] * -2.0f * y * w[6];
        gz += SH_C2[2] * 4.0f * z * w[6];
        gx += SH_C2[3] * z * w[7];
        gz += SH_C2[3] * x * w[7];
        gx += SH_C2[4] * 2.0f * x * w[8];
        gy += SH_C2[4] * -2.0f * y * w[8];
    }
    if (degree >= 3) {
        const float xx = x * x, yy = y * y, zz = z * z;
        gx += SH_C3[0] * 6.0f * x * y * w[9];
        gy += SH_C3[0] * (3.0f * xx - 3.0f * yy) * w[9];
        gx += SH_C3[1] * y * z * w[10];
        gy += SH_C3[1] * x * z * w[10];
        gz += SH_C3[1] * x * y * w[10];
        gx += SH_C3[2] * -2.0f * x * y * w[11];
        gy += SH_C3[2] * (4.0f * zz - xx - 3.0f * yy) * w[11];
        gz += SH_C3[2] * 8.0f * y * z * w[11];
        gx += SH_C3[3] * -6.0f * x * z * w[12];
        gy += SH_C3[3] * -6.0f * y * z * w[12];
        gz += SH_C3[3] * (6.0f * zz - 3.0f * xx - 3.0f * yy) * w[12];
        gx += SH_C3[4] * (4.0f * zz - 3.0f * xx - yy) * w[13];
        gy += SH_C3[4] * -2.0f * x * y * w[13];
        gz += SH_C3[4] * 8.0f * x * z * w[13];
        gx += SH_C3[5] * 2.0f * x * z * w[14];
        gy += SH_C3[5] * -2.0f * y * z * w[14];
        gz += SH_C3[5] * (xx - yy) * w[14];
        gx += SH_C3[6] * (3.0f * xx - 3.0f * yy) * w[15];
        gy += SH_C3[6] * -6.0f * x * y * w[15];
    }
    return make_float3(gx, gy, gz);
}

__device__ __forceinline__ void quat_to_rot(const float* q_raw, float* q, float& qnorm, float* Rq) {
    qnorm = fmaxf(sqrtf(q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2] +
                        q_raw[3] * q_raw[3]), 1e-12f);
    for (int i = 0; i < 4; ++i) q[i] = q_raw[i] / qnorm;
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    Rq[0] = 1.f - 2.f * (y * y + z * z); Rq[1] = 2.f * (x * y - w * z); Rq[2] = 2.f * (x * z + w * y);
    Rq[3] = 2.f * (x * y + w * z); Rq[4] = 1.f - 2.f * (x * x + z * z); Rq[5] = 2.f * (y * z - w * x);
    Rq[6] = 2.f * (x * z - w * y); Rq[7] = 2.f * (y * z + w * x); Rq[8] = 1.f - 2.f * (x * x + y * y);
}

// Everything the forward computes for one Gaussian; recomputed in the backward.
struct Geo {
    float p[3];      // camera-space mean
    float tx, ty;    // clamped off-axis position used in J
    bool clamp_x, clamp_y;
    float J[6];      // 2x3
    float T[6];      // J @ R, 2x3
    float M[9];      // Rq @ diag(s)
    float Rq[9];
    float q[4], qnorm;
    float Sigma[9];  // 3D covariance
    float a, b, c;   // 2D covariance (+ low-pass)
};

__device__ __forceinline__ void compute_geo(const Cam& cam, const float* m, const float* s,
                                            const float* qr, Geo& g) {
    for (int i = 0; i < 3; ++i)
        g.p[i] = cam.R[3 * i] * m[0] + cam.R[3 * i + 1] * m[1] + cam.R[3 * i + 2] * m[2] + cam.t[i];
    const float z = g.p[2] > NEAR_PLANE ? g.p[2] : 1.0f;
    const float lim_x = 1.3f * (0.5f * cam.width / cam.fx);
    const float lim_y = 1.3f * (0.5f * cam.height / cam.fy);
    const float ux = g.p[0] / z, uy = g.p[1] / z;
    g.clamp_x = ux < -lim_x || ux > lim_x;
    g.clamp_y = uy < -lim_y || uy > lim_y;
    g.tx = z * fminf(fmaxf(ux, -lim_x), lim_x);
    g.ty = z * fminf(fmaxf(uy, -lim_y), lim_y);
    g.J[0] = cam.fx / z; g.J[1] = 0.f; g.J[2] = -cam.fx * g.tx / (z * z);
    g.J[3] = 0.f; g.J[4] = cam.fy / z; g.J[5] = -cam.fy * g.ty / (z * z);
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k)
            g.T[3 * r + k] = g.J[3 * r] * cam.R[k] + g.J[3 * r + 1] * cam.R[3 + k] +
                             g.J[3 * r + 2] * cam.R[6 + k];
    quat_to_rot(qr, g.q, g.qnorm, g.Rq);
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) g.M[3 * i + k] = g.Rq[3 * i + k] * s[k];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            g.Sigma[3 * i + j] = g.M[3 * i] * g.M[3 * j] + g.M[3 * i + 1] * g.M[3 * j + 1] +
                                 g.M[3 * i + 2] * g.M[3 * j + 2];
    float TS[6];  // T @ Sigma
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k)
            TS[3 * r + k] = g.T[3 * r] * g.Sigma[k] + g.T[3 * r + 1] * g.Sigma[3 + k] +
                            g.T[3 * r + 2] * g.Sigma[6 + k];
    g.a = TS[0] * g.T[0] + TS[1] * g.T[1] + TS[2] * g.T[2] + LOW_PASS;
    g.b = TS[0] * g.T[3] + TS[1] * g.T[4] + TS[2] * g.T[5];
    g.c = TS[3] * g.T[3] + TS[4] * g.T[4] + TS[5] * g.T[5] + LOW_PASS;
}

// bbox_mode 0: square tile footprint of radius ceil(3 sqrt(lambda_max)) (the paper's).
// bbox_mode 1: gsplat >= 1.5's footprint: cull opacity < 1/255, per-axis half-extents
//   ceil(e sqrt(cov_xx)), ceil(e sqrt(cov_yy)) with e = min(3.33, sqrt(2 ln(255 opacity))),
//   i.e. exactly where alpha can still reach 1/255. ``radii`` stays the paper radius (the
//   densifier's visibility and screen-size input), zeroed where gsplat would cull.
__global__ void project_forward_kernel(int n, int degree, Cam cam,
                                       const float* __restrict__ means,
                                       const float* __restrict__ scales,
                                       const float* __restrict__ quats, SH sh,
                                       const float* __restrict__ opacities, int bbox_mode,
                                       float bound_sigma,
                                       float* __restrict__ means2d, float* __restrict__ conics,
                                       float* __restrict__ depths, int* __restrict__ radii,
                                       int* __restrict__ extent, float* __restrict__ colors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Geo g;
    compute_geo(cam, means + 3 * i, scales + 3 * i, quats + 4 * i, g);
    const float z = g.p[2] > NEAR_PLANE ? g.p[2] : 1.0f;
    const float det = g.a * g.c - g.b * g.b;
    const float det_s = det > 0.f ? det : 1.f;
    conics[3 * i] = g.c / det_s;
    conics[3 * i + 1] = -g.b / det_s;
    conics[3 * i + 2] = g.a / det_s;
    const float mid = 0.5f * (g.a + g.c);
    const float lam = mid + sqrtf(fmaxf(mid * mid - det, 0.1f));
    int r = static_cast<int>(ceilf(bound_sigma * sqrtf(lam)));
    const float mx = cam.fx * g.p[0] / z + cam.cx;
    const float my = cam.fy * g.p[1] / z + cam.cy;
    means2d[2 * i] = mx;
    means2d[2 * i + 1] = my;
    depths[i] = g.p[2];
    if (!(g.p[2] > NEAR_PLANE && det > 0.f)) r = 0;
    const int tw = (cam.width + TILE - 1) / TILE, th = (cam.height + TILE - 1) / TILE;
    auto rect_empty = [&](int rx, int ry) {
        const float fx = static_cast<float>(rx), fy = static_cast<float>(ry);
        const int x0 = min(tw, max(0, static_cast<int>(floorf((mx - fx) / TILE))));
        const int x1 = min(tw, max(0, static_cast<int>(floorf((mx + fx + (TILE - 1)) / TILE))));
        const int y0 = min(th, max(0, static_cast<int>(floorf((my - fy) / TILE))));
        const int y1 = min(th, max(0, static_cast<int>(floorf((my + fy + (TILE - 1)) / TILE))));
        return x1 <= x0 || y1 <= y0;
    };
    int ex = 0, ey = 0;
    if (bbox_mode == 0) {
        if (r > 0 && rect_empty(r, r)) r = 0;
        ex = ey = r;
    } else if (r > 0) {
        const float op = opacities[i];
        if (op >= ALPHA_MIN) {
            const float e = fminf(3.33f, sqrtf(2.0f * logf(op / ALPHA_MIN)));
            ex = static_cast<int>(ceilf(e * sqrtf(g.a)));
            ey = static_cast<int>(ceilf(e * sqrtf(g.c)));
            if (rect_empty(ex, ey)) ex = ey = 0;
        }
        if (ex == 0 || rect_empty(r, r)) r = 0;
    }
    radii[i] = r;
    extent[2 * i] = ex;
    extent[2 * i + 1] = ey;

    // Colour: max(SH(dir) + 0.5, 0), dir from the camera centre to the mean.
    float d[3] = {means[3 * i] - cam.c[0], means[3 * i + 1] - cam.c[1], means[3 * i + 2] - cam.c[2]};
    const float dn = fmaxf(sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12f);
    float basis[16];
    sh_basis(degree, d[0] / dn, d[1] / dn, d[2] / dn, basis);
    const int nb = (degree + 1) * (degree + 1);
    for (int ch = 0; ch < 3; ++ch) {
        float v = 0.0f;
        for (int k = 0; k < nb; ++k) v += basis[k] * sh.at(i, k)[ch];
        colors[3 * i + ch] = fmaxf(v + 0.5f, 0.0f);
    }
}

__global__ void project_backward_kernel(int n, int degree, Cam cam,
                                        const float* __restrict__ means,
                                        const float* __restrict__ scales,
                                        const float* __restrict__ quats, SH sh,
                                        const int* __restrict__ radii,
                                        const float* __restrict__ colors,
                                        const float* __restrict__ g_means2d,
                                        const float* __restrict__ g_conics,
                                        const float* __restrict__ g_colors,
                                        float* __restrict__ d_means, float* __restrict__ d_scales,
                                        float* __restrict__ d_quats, DSH d_sh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || radii[i] <= 0) return;
    Geo g;
    const float* s = scales + 3 * i;
    compute_geo(cam, means + 3 * i, s, quats + 4 * i, g);
    const float z = g.p[2];  // visible => z > NEAR_PLANE
    float dp[3] = {0.f, 0.f, 0.f};

    // means2d = (fx x / z + cx, fy y / z + cy)
    const float gmx = g_means2d[2 * i], gmy = g_means2d[2 * i + 1];
    dp[0] += gmx * cam.fx / z;
    dp[1] += gmy * cam.fy / z;
    dp[2] += -gmx * cam.fx * g.p[0] / (z * z) - gmy * cam.fy * g.p[1] / (z * z);

    // conic = inverse of [[a, b], [b, c]]; dL/dCov = -Inv G Inv with G symmetric.
    const float det = g.a * g.c - g.b * g.b;
    const float A = g.c / det, B = -g.b / det, C = g.a / det;
    const float GA = g_conics[3 * i], GB = 0.5f * g_conics[3 * i + 1], GC = g_conics[3 * i + 2];
    // Inv * G * Inv for symmetric 2x2 matrices.
    const float t00 = A * GA + B * GB, t01 = A * GB + B * GC;
    const float t10 = B * GA + C * GB, t11 = B * GB + C * GC;
    const float dA = -(t00 * A + t01 * B);   // d cov00
    const float dB = -(t00 * B + t01 * C);   // d cov01 (= d cov10)
    const float dC = -(t10 * B + t11 * C);   // d cov11
    // Symmetric gradient wrt the 2D covariance matrix: [[dA, dB], [dB, dC]].
    const float Gc[4] = {dA, dB, dB, dC};

    // cov2 = T Sigma T^T: dSigma = T^T Gc T, dT = 2 Gc T Sigma.
    float dSigma[9];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            float v = 0.f;
            for (int r = 0; r < 2; ++r)
                for (int q = 0; q < 2; ++q) v += g.T[3 * r + a] * Gc[2 * r + q] * g.T[3 * q + b];
            dSigma[3 * a + b] = v;
        }
    float TSig[6];
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k)
            TSig[3 * r + k] = g.T[3 * r] * g.Sigma[k] + g.T[3 * r + 1] * g.Sigma[3 + k] +
                              g.T[3 * r + 2] * g.Sigma[6 + k];
    float dT[6];
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k)
            dT[3 * r + k] = 2.f * (Gc[2 * r] * TSig[k] + Gc[2 * r + 1] * TSig[3 + k]);
    // T = J R: dJ = dT R^T.
    float dJ[6];
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k)
            dJ[3 * r + k] = dT[3 * r] * cam.R[3 * k] + dT[3 * r + 1] * cam.R[3 * k + 1] +
                            dT[3 * r + 2] * cam.R[3 * k + 2];
    const float z2 = z * z, z3 = z2 * z;
    dp[2] += -dJ[0] * cam.fx / z2 + dJ[2] * 2.f * cam.fx * g.tx / z3 - dJ[4] * cam.fy / z2 +
             dJ[5] * 2.f * cam.fy * g.ty / z3;
    const float dtx = -dJ[2] * cam.fx / z2, dty = -dJ[5] * cam.fy / z2;
    if (g.clamp_x) dp[2] += dtx * g.tx / z; else dp[0] += dtx;
    if (g.clamp_y) dp[2] += dty * g.ty / z; else dp[1] += dty;

    // Sigma = M M^T, M = Rq diag(s): dM = 2 dSigma M (dSigma symmetric).
    float dM[9];
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 3; ++k)
            dM[3 * a + k] = (dSigma[3 * a] + dSigma[a]) * g.M[k] +
                            (dSigma[3 * a + 1] + dSigma[3 + a]) * g.M[3 + k] +
                            (dSigma[3 * a + 2] + dSigma[6 + a]) * g.M[6 + k];
    for (int k = 0; k < 3; ++k)
        d_scales[3 * i + k] = dM[k] * g.Rq[k] + dM[3 + k] * g.Rq[3 + k] + dM[6 + k] * g.Rq[6 + k];
    float G[9];
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 3; ++k) G[3 * a + k] = dM[3 * a + k] * s[k];
    const float w = g.q[0], x = g.q[1], y = g.q[2], qz = g.q[3];
    float dq[4];
    dq[0] = 2.f * (-qz * G[1] + y * G[2] + qz * G[3] - x * G[5] - y * G[6] + x * G[7]);
    dq[1] = 2.f * (y * G[1] + qz * G[2] + y * G[3] - 2.f * x * G[4] - w * G[5] + qz * G[6] +
                   w * G[7] - 2.f * x * G[8]);
    dq[2] = 2.f * (-2.f * y * G[0] + x * G[1] + w * G[2] + x * G[3] + qz * G[5] - w * G[6] +
                   qz * G[7] - 2.f * y * G[8]);
    dq[3] = 2.f * (-2.f * qz * G[0] - w * G[1] + x * G[2] + w * G[3] - 2.f * qz * G[4] + y * G[5] +
                   x * G[6] + y * G[7]);
    const float qd = g.q[0] * dq[0] + g.q[1] * dq[1] + g.q[2] * dq[2] + g.q[3] * dq[3];
    for (int k = 0; k < 4; ++k) d_quats[4 * i + k] = (dq[k] - g.q[k] * qd) / g.qnorm;

    // p = R m + t: dm = R^T dp.
    float dm[3];
    for (int k = 0; k < 3; ++k)
        dm[k] = cam.R[k] * dp[0] + cam.R[3 + k] * dp[1] + cam.R[6 + k] * dp[2];

    // Colour: zero gradient where the 0 clamp was active.
    float v[3] = {means[3 * i] - cam.c[0], means[3 * i + 1] - cam.c[1], means[3 * i + 2] - cam.c[2]};
    const float vn = fmaxf(sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1e-12f);
    const float d[3] = {v[0] / vn, v[1] / vn, v[2] / vn};
    float basis[16];
    sh_basis(degree, d[0], d[1], d[2], basis);
    const int nb = (degree + 1) * (degree + 1);
    float gc[3];
    for (int ch = 0; ch < 3; ++ch) gc[ch] = colors[3 * i + ch] > 0.f ? g_colors[3 * i + ch] : 0.f;
    float wk[16];
    for (int k = 0; k < nb; ++k) {
        float acc = 0.f;
        for (int ch = 0; ch < 3; ++ch) {
            d_sh.at(i, k)[ch] = basis[k] * gc[ch];
            acc += sh.at(i, k)[ch] * gc[ch];
        }
        wk[k] = acc;
    }
    const float3 gd = sh_basis_grad(degree, d[0], d[1], d[2], wk);
    const float dd = gd.x * d[0] + gd.y * d[1] + gd.z * d[2];
    dm[0] += (gd.x - d[0] * dd) / vn;
    dm[1] += (gd.y - d[1] * dd) / vn;
    dm[2] += (gd.z - d[2] * dd) / vn;
    for (int k = 0; k < 3; ++k) d_means[3 * i + k] = dm[k];
}

Cam make_cam(torch::Tensor viewmat, double fx, double fy, double cx, double cy, int64_t width,
             int64_t height) {
    auto v = viewmat.to(torch::kCPU, torch::kFloat64).contiguous();
    const double* p = v.data_ptr<double>();  // (3, 4): [R | t]
    Cam cam;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) cam.R[3 * r + k] = static_cast<float>(p[4 * r + k]);
        cam.t[r] = static_cast<float>(p[4 * r + 3]);
    }
    for (int k = 0; k < 3; ++k) {  // centre = -R^T t
        double c = 0.0;
        for (int r = 0; r < 3; ++r) c -= p[4 * r + k] * p[4 * r + 3];
        cam.c[k] = static_cast<float>(c);
    }
    cam.fx = fx; cam.fy = fy; cam.cx = cx; cam.cy = cy;
    cam.width = static_cast<int>(width); cam.height = static_cast<int>(height);
    return cam;
}

// SH either as one (N, K, 3) tensor in sh0 with shN empty, or split into (N, 1, 3) and (N, K-1, 3).
SH make_sh(const torch::Tensor& sh0, const torch::Tensor& shN, int& K) {
    TORCH_CHECK(sh0.is_contiguous() && shN.is_contiguous(), "SH tensors must be contiguous");
    if (shN.numel() == 0) {
        K = static_cast<int>(sh0.size(1));
        const float* p = sh0.data_ptr<float>();
        return SH{p, p + 3, K, K};
    }
    TORCH_CHECK(sh0.size(1) == 1, "split SH: sh0 must be (N, 1, 3)");
    K = 1 + static_cast<int>(shN.size(1));
    return SH{sh0.data_ptr<float>(), shN.data_ptr<float>(), 1, K - 1};
}

}  // namespace

std::vector<torch::Tensor> project_forward(torch::Tensor means, torch::Tensor scales,
                                           torch::Tensor quats, torch::Tensor sh0,
                                           torch::Tensor shN, torch::Tensor viewmat, double fx,
                                           double fy, double cx, double cy, int64_t width,
                                           int64_t height, int64_t degree,
                                           torch::Tensor opacities, int64_t bbox_mode,
                                           double bound_sigma) {
    const at::cuda::CUDAGuard guard(means.device());
    int K = 0;
    const SH sh = make_sh(sh0, shN, K);
    TORCH_CHECK(degree >= 0 && degree <= 3 && K >= (degree + 1) * (degree + 1));
    TORCH_CHECK(bbox_mode == 0 || (opacities.numel() == means.size(0) && opacities.is_contiguous()),
                "bbox_mode 1 needs (N,) opacities");
    const int n = static_cast<int>(means.size(0));
    const Cam cam = make_cam(viewmat, fx, fy, cx, cy, width, height);
    auto f = means.options();
    auto means2d = torch::empty({n, 2}, f), conics = torch::empty({n, 3}, f);
    auto depths = torch::empty({n}, f), colors = torch::empty({n, 3}, f);
    auto radii = torch::empty({n}, f.dtype(torch::kInt32));
    auto extent = torch::empty({n, 2}, f.dtype(torch::kInt32));
    if (n > 0) {
        project_forward_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            n, static_cast<int>(degree), cam, means.data_ptr<float>(), scales.data_ptr<float>(),
            quats.data_ptr<float>(), sh, bbox_mode == 0 ? nullptr : opacities.data_ptr<float>(),
            static_cast<int>(bbox_mode), static_cast<float>(bound_sigma),
            means2d.data_ptr<float>(), conics.data_ptr<float>(),
            depths.data_ptr<float>(), radii.data_ptr<int>(), extent.data_ptr<int>(),
            colors.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {means2d, conics, depths, radii, colors, extent};
}

std::vector<torch::Tensor> project_backward(torch::Tensor means, torch::Tensor scales,
                                            torch::Tensor quats, torch::Tensor sh0,
                                            torch::Tensor shN, torch::Tensor viewmat, double fx, double fy, double cx,
                                            double cy, int64_t width, int64_t height,
                                            int64_t degree, torch::Tensor radii,
                                            torch::Tensor colors, torch::Tensor g_means2d,
                                            torch::Tensor g_conics, torch::Tensor g_colors) {
    const at::cuda::CUDAGuard guard(means.device());
    const int n = static_cast<int>(means.size(0));
    const Cam cam = make_cam(viewmat, fx, fy, cx, cy, width, height);
    auto d_means = torch::zeros_like(means), d_scales = torch::zeros_like(scales);
    auto d_quats = torch::zeros_like(quats);
    auto d_sh0 = torch::zeros_like(sh0), d_shN = torch::zeros_like(shN);
    int K = 0;
    const SH sh = make_sh(sh0, shN, K);
    DSH dsh{d_sh0.data_ptr<float>(), nullptr, sh.s0, sh.sN};
    dsh.shN = shN.numel() == 0 ? dsh.sh0 + 3 : d_shN.data_ptr<float>();
    if (n > 0) {
        project_backward_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            n, static_cast<int>(degree), cam, means.data_ptr<float>(),
            scales.data_ptr<float>(), quats.data_ptr<float>(), sh,
            radii.data_ptr<int>(), colors.data_ptr<float>(), g_means2d.data_ptr<float>(),
            g_conics.data_ptr<float>(), g_colors.data_ptr<float>(), d_means.data_ptr<float>(),
            d_scales.data_ptr<float>(), d_quats.data_ptr<float>(), dsh);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {d_means, d_scales, d_quats, d_sh0, d_shN};
}
