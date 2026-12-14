// Selective ("sparse") Adam: one fused elementwise Adam step that touches only the rows
// (Gaussians) visible in the current view, as in Taming 3DGS / gsplat's SelectiveAdam.
// Invisible rows keep their parameters and moments unchanged (no moment decay).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

namespace {

__global__ void selective_adam_kernel(int64_t n, int D, float* __restrict__ p,
                                      const float* __restrict__ g, float* __restrict__ m,
                                      float* __restrict__ v, const bool* __restrict__ visible,
                                      float step_size, float b1, float b2, float eps,
                                      float inv_sqrt_bc2) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!visible[i / D]) return;
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.0f - b1) * gi;
    const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= step_size * mi / (sqrtf(vi) * inv_sqrt_bc2 + eps);
}

}  // namespace

// In-place step on param / exp_avg / exp_avg_sq (same shape, first dim = Gaussians).
void selective_adam_step(torch::Tensor param, torch::Tensor grad, torch::Tensor exp_avg,
                         torch::Tensor exp_avg_sq, torch::Tensor visible, double lr, double b1,
                         double b2, double eps, int64_t step) {
    for (auto* t : {&param, &grad, &exp_avg, &exp_avg_sq}) {
        TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->scalar_type() == torch::kFloat32);
        TORCH_CHECK(t->sizes() == param.sizes());
    }
    TORCH_CHECK(visible.scalar_type() == torch::kBool && visible.numel() == param.size(0));
    const at::cuda::CUDAGuard guard(param.device());
    const int64_t n = param.numel();
    if (n == 0) return;
    const int D = static_cast<int>(n / param.size(0));
    const double bc1 = 1.0 - std::pow(b1, static_cast<double>(step));
    const double bc2 = 1.0 - std::pow(b2, static_cast<double>(step));
    selective_adam_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                            at::cuda::getCurrentCUDAStream()>>>(
        n, D, param.data_ptr<float>(), grad.data_ptr<float>(), exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(), visible.contiguous().data_ptr<bool>(),
        static_cast<float>(lr / bc1), static_cast<float>(b1), static_cast<float>(b2),
        static_cast<float>(eps), static_cast<float>(1.0 / std::sqrt(bc2)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
