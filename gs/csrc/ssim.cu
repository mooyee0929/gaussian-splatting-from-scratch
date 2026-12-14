// Fused SSIM (11x11 Gaussian window, sigma 1.5, zero "same" padding) with a handwritten
// backward, matching gs/losses.py::ssim. Images are (H, W, C) float32, channel-last.
//
// Forward, per 16x16 output tile and channel: load the 26x26 input halo of x and y into
// shared memory, run the horizontal then the vertical 11-tap pass for the five moments
// (x, y, x^2, y^2, xy), and write the SSIM map plus three per-pixel partial derivatives:
//   P = df/dmu_x (with E[x^2] and E[xy] held fixed), Q = df/dE[x^2], R = df/dE[xy].
// Backward: dL/dx(p) = g * (G*P + 2 x(p) G*Q + y(p) G*R)(p), where G* is the same window
// (it is symmetric, so correlation and convolution agree) and g = dL/dmean / (H W C).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

constexpr int T = 16;          // output tile
constexpr int R = 5;           // window radius
constexpr int S = T + 2 * R;   // halo tile side (26)
constexpr float C1 = 0.01f * 0.01f;
constexpr float C2 = 0.03f * 0.03f;

__constant__ float W1[2 * R + 1];

__device__ __forceinline__ float load(const float* img, int H, int Wd, int C, int c, int y, int x) {
    return (y >= 0 && y < H && x >= 0 && x < Wd) ? img[(y * Wd + x) * C + c] : 0.0f;
}

// Separable 11-tap blur of NQ shared halo arrays (S x S each) into the centre T x T,
// through a horizontal buffer hb (NQ x S x T). Returns the blurred values at (ty, tx).
template <int NQ>
__device__ __forceinline__ void blur_tile(float (*src)[S][S], float (*hb)[S][T], int tid,
                                          int ty, int tx, float* out) {
    for (int e = tid; e < S * T; e += T * T) {
        const int r = e / T, col = e % T;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 2 * R + 1; ++k) acc += W1[k] * src[q][r][col + k];
            hb[q][r][col] = acc;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 2 * R + 1; ++k) acc += W1[k] * hb[q][ty + k][tx];
        out[q] = acc;
    }
}

__global__ void ssim_forward_kernel(int H, int Wd, int C, const float* __restrict__ x,
                                    const float* __restrict__ y, float* __restrict__ map,
                                    float* __restrict__ P, float* __restrict__ Q,
                                    float* __restrict__ Rm, bool need_grad) {
    __shared__ float src[2][S][S];
    __shared__ float hb[5][S][T];
    const int c = blockIdx.z;
    const int x0 = blockIdx.x * T - R, y0 = blockIdx.y * T - R;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * T + tx;
    for (int e = tid; e < S * S; e += T * T) {
        const int r = e / S, col = e % S;
        src[0][r][col] = load(x, H, Wd, C, c, y0 + r, x0 + col);
        src[1][r][col] = load(y, H, Wd, C, c, y0 + r, x0 + col);
    }
    __syncthreads();
    // Horizontal pass for the five moments, built from the two loaded images.
    for (int e = tid; e < S * T; e += T * T) {
        const int r = e / T, col = e % T;
        float a = 0.f, b = 0.f, aa = 0.f, bb = 0.f, ab = 0.f;
#pragma unroll
        for (int k = 0; k < 2 * R + 1; ++k) {
            const float u = src[0][r][col + k], v = src[1][r][col + k], w = W1[k];
            a += w * u; b += w * v; aa += w * u * u; bb += w * v * v; ab += w * u * v;
        }
        hb[0][r][col] = a; hb[1][r][col] = b; hb[2][r][col] = aa; hb[3][r][col] = bb; hb[4][r][col] = ab;
    }
    __syncthreads();
    float m[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 2 * R + 1; ++k) acc += W1[k] * hb[q][ty + k][tx];
        m[q] = acc;
    }
    const int px = blockIdx.x * T + tx, py = blockIdx.y * T + ty;
    if (px >= Wd || py >= H) return;
    const float mu1 = m[0], mu2 = m[1];
    const float s11 = m[2] - mu1 * mu1, s22 = m[3] - mu2 * mu2, s12 = m[4] - mu1 * mu2;
    const float N1 = 2.f * mu1 * mu2 + C1, N2 = 2.f * s12 + C2;
    const float D1 = mu1 * mu1 + mu2 * mu2 + C1, D2 = s11 + s22 + C2;
    const float f = (N1 * N2) / (D1 * D2);
    const int o = (py * Wd + px) * C + c;
    map[o] = f;
    if (need_grad) {
        const float df_dmu1 = 2.f * mu2 * N2 / (D1 * D2) - f * 2.f * mu1 / D1;
        const float df_ds11 = -f / D2;
        const float df_ds12 = 2.f * N1 / (D1 * D2);
        P[o] = df_dmu1 - 2.f * mu1 * df_ds11 - mu2 * df_ds12;
        Q[o] = df_ds11;
        Rm[o] = df_ds12;
    }
}

__global__ void ssim_backward_kernel(int H, int Wd, int C, float inv_n,
                                     const float* __restrict__ grad_mean,
                                     const float* __restrict__ x,
                                     const float* __restrict__ y, const float* __restrict__ P,
                                     const float* __restrict__ Q, const float* __restrict__ Rm,
                                     float* __restrict__ dx) {
    __shared__ float src[3][S][S];
    __shared__ float hb[3][S][T];
    const int c = blockIdx.z;
    const int x0 = blockIdx.x * T - R, y0 = blockIdx.y * T - R;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * T + tx;
    for (int e = tid; e < S * S; e += T * T) {
        const int r = e / S, col = e % S;
        src[0][r][col] = load(P, H, Wd, C, c, y0 + r, x0 + col);
        src[1][r][col] = load(Q, H, Wd, C, c, y0 + r, x0 + col);
        src[2][r][col] = load(Rm, H, Wd, C, c, y0 + r, x0 + col);
    }
    __syncthreads();
    float b[3];
    blur_tile<3>(src, hb, tid, ty, tx, b);
    const int px = blockIdx.x * T + tx, py = blockIdx.y * T + ty;
    if (px >= Wd || py >= H) return;
    const int o = (py * Wd + px) * C + c;
    dx[o] = grad_mean[0] * inv_n * (b[0] + 2.f * x[o] * b[1] + y[o] * b[2]);
}

void set_window() {
    static bool done = false;
    if (done) return;
    float w[2 * R + 1];
    double sum = 0.0, wd[2 * R + 1];
    for (int k = 0; k < 2 * R + 1; ++k) {
        const double t = k - R;
        wd[k] = std::exp(-(t * t) / (2.0 * 1.5 * 1.5));
        sum += wd[k];
    }
    for (int k = 0; k < 2 * R + 1; ++k) w[k] = static_cast<float>(wd[k] / sum);
    cudaMemcpyToSymbol(W1, w, sizeof(w));
    done = true;
}

}  // namespace

// Returns the SSIM map (H, W, C) and, if need_grad, the P, Q, R maps for the backward.
std::vector<torch::Tensor> ssim_forward(torch::Tensor x, torch::Tensor y, bool need_grad) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.dim() == 3);
    TORCH_CHECK(y.sizes() == x.sizes() && y.is_contiguous() && y.scalar_type() == torch::kFloat32);
    const at::cuda::CUDAGuard guard(x.device());
    set_window();
    const int H = x.size(0), Wd = x.size(1), C = x.size(2);
    auto map = torch::empty_like(x);
    auto P = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto Q = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto Rm = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());
    const dim3 grid((Wd + T - 1) / T, (H + T - 1) / T, C), block(T, T);
    ssim_forward_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        H, Wd, C, x.data_ptr<float>(), y.data_ptr<float>(), map.data_ptr<float>(),
        need_grad ? P.data_ptr<float>() : nullptr, need_grad ? Q.data_ptr<float>() : nullptr,
        need_grad ? Rm.data_ptr<float>() : nullptr, need_grad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {map, P, Q, Rm};
}

// dL/dx given dL/d(mean SSIM) = grad_mean.
torch::Tensor ssim_backward(torch::Tensor x, torch::Tensor y, torch::Tensor P, torch::Tensor Q,
                            torch::Tensor Rm, torch::Tensor grad_mean) {
    TORCH_CHECK(grad_mean.numel() == 1 && grad_mean.scalar_type() == torch::kFloat32 && grad_mean.is_cuda());
    const at::cuda::CUDAGuard guard(x.device());
    set_window();
    const int H = x.size(0), Wd = x.size(1), C = x.size(2);
    auto dx = torch::empty_like(x);
    const float inv_n = static_cast<float>(1.0 / (static_cast<double>(H) * Wd * C));
    auto gm = grad_mean.contiguous();
    const dim3 grid((Wd + T - 1) / T, (H + T - 1) / T, C), block(T, T);
    ssim_backward_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        H, Wd, C, inv_n, gm.data_ptr<float>(), x.data_ptr<float>(), y.data_ptr<float>(), P.data_ptr<float>(),
        Q.data_ptr<float>(), Rm.data_ptr<float>(), dx.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}
