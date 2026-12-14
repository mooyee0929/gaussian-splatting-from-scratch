// Tile-based Gaussian rasterizer: binning, per-tile depth sort, forward and backward.
//
// Semantics match gs/rasterize_ref.py exactly (same thresholds, same tile rectangles,
// pixel centres at (u + 0.5, v + 0.5), same early-termination rule).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <vector>

namespace {

constexpr int TILE = 16;
constexpr int BLOCK = TILE * TILE;
constexpr int CH = 3;
constexpr int NG0 = 9;  // gradient values per Gaussian: colour 3, mean 2, conic 3, opacity 1
constexpr float ALPHA_MIN = 1.0f / 255.0f;
constexpr float T_MIN = 1e-4f;
constexpr float T_FLOOR_RATIO = 1e-3f;

__device__ __forceinline__ float ucc_rand01(uint32_t a, uint32_t b, uint32_t seed) {
    uint32_t h = seed ^ (a * 0x9e3779b9u) ^ (b * 0x85ebca6bu);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
}

// Tile rectangle [x0, x1) x [y0, y1) of a Gaussian with pixel half-extents (e.x, e.y).
__device__ __forceinline__ void tile_rect(float2 m, int2 e, int tw, int th,
                                          int& x0, int& x1, int& y0, int& y1) {
    const float rx = static_cast<float>(e.x), ry = static_cast<float>(e.y);
    x0 = min(tw, max(0, static_cast<int>(floorf((m.x - rx) / TILE))));
    x1 = min(tw, max(0, static_cast<int>(floorf((m.x + rx + (TILE - 1)) / TILE))));
    y0 = min(th, max(0, static_cast<int>(floorf((m.y - ry) / TILE))));
    y1 = min(th, max(0, static_cast<int>(floorf((m.y + ry + (TILE - 1)) / TILE))));
}

__global__ void count_tiles_kernel(int n, const float2* __restrict__ means2d,
                                   const int* __restrict__ radii, const int2* __restrict__ ext,
                                   int tw, int th,
                                   int64_t* __restrict__ counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t c = 0;
    if (ext[i].x > 0) {
        int x0, x1, y0, y1;
        tile_rect(means2d[i], ext[i], tw, th, x0, x1, y0, y1);
        c = static_cast<int64_t>(x1 - x0) * (y1 - y0);
    }
    counts[i] = c;
}

// One (tile, Gaussian) entry per overlap; key = tile id in the high 32 bits and the depth's
// float bits in the low 32 bits (depths are positive, so their bits sort like the floats).
__global__ void duplicate_kernel(int n, const float2* __restrict__ means2d,
                                 const int* __restrict__ radii, const int2* __restrict__ ext,
                                 const float* __restrict__ depths,
                                 const int64_t* __restrict__ offsets, int tw, int th,
                                 int64_t* __restrict__ keys, int* __restrict__ values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ext[i].x <= 0) return;
    int x0, x1, y0, y1;
    tile_rect(means2d[i], ext[i], tw, th, x0, x1, y0, y1);
    int64_t off = (i == 0) ? 0 : offsets[i - 1];
    const uint32_t dbits = __float_as_uint(depths[i]);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            keys[off] = (static_cast<int64_t>(y * tw + x) << 32) | dbits;
            values[off] = i;
            ++off;
        }
    }
}

__global__ void tile_ranges_kernel(int64_t m, const int64_t* __restrict__ keys,
                                   int2* __restrict__ ranges) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const int tile = static_cast<int>(keys[i] >> 32);
    if (i == 0) {
        ranges[tile].x = 0;
    } else {
        const int prev = static_cast<int>(keys[i - 1] >> 32);
        if (prev != tile) {
            ranges[prev].y = static_cast<int>(i);
            ranges[tile].x = static_cast<int>(i);
        }
    }
    if (i == m - 1) ranges[tile].y = static_cast<int>(m);
}

__global__ void render_forward_kernel(const int2* __restrict__ ranges,
                                      const int* __restrict__ point_list, int width, int height,
                                      const float2* __restrict__ means2d,
                                      const float* __restrict__ conics,
                                      const float* __restrict__ opacities,
                                      const float* __restrict__ colors,
                                      const float* __restrict__ background, float alpha_max,
                                      float alpha_min, float t_min,
                                      int ucc_mode, uint32_t ucc_seed,
                                      float* __restrict__ out_color, float* __restrict__ out_T,
                                      int* __restrict__ n_contrib) {
    const int tw = gridDim.x;
    const int tile = blockIdx.y * tw + blockIdx.x;
    const int tr = threadIdx.y * TILE + threadIdx.x;
    const int px = blockIdx.x * TILE + threadIdx.x;
    const int py = blockIdx.y * TILE + threadIdx.y;
    const bool inside = px < width && py < height;
    const int p = inside ? py * width + px : 0;
    const float2 pix = {px + 0.5f, py + 0.5f};

    const int2 range = ranges[tile];
    const int rounds = (range.y - range.x + BLOCK - 1) / BLOCK;
    int to_do = range.y - range.x;

    __shared__ int s_id[BLOCK];
    __shared__ float2 s_xy[BLOCK];
    __shared__ float4 s_co[BLOCK];
    __shared__ float s_col[BLOCK * CH];

    const bool rr_alpha = (ucc_mode & 1) != 0;
    const bool rr_T = (ucc_mode & 2) != 0;
    const float t_thresh = (rr_T && inside)
        ? t_min * fmaxf(ucc_rand01(static_cast<uint32_t>(p), 0x9e3779b9u, ucc_seed), T_FLOOR_RATIO)
        : t_min;

    bool done = !inside;
    float T = 1.0f;
    int contributor = 0, last = 0;
    float acc[CH] = {0.0f};

    for (int r = 0; r < rounds; ++r, to_do -= BLOCK) {
        if (__syncthreads_count(done) == BLOCK) break;
        const int k = range.x + r * BLOCK + tr;
        if (k < range.y) {
            const int g = point_list[k];
            s_id[tr] = g;
            s_xy[tr] = means2d[g];
            s_co[tr] = make_float4(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2], opacities[g]);
#pragma unroll
            for (int c = 0; c < CH; ++c) s_col[CH * tr + c] = colors[CH * g + c];
        }
        __syncthreads();
        const int n = min(BLOCK, to_do);
        for (int j = 0; !done && j < n; ++j) {
            ++contributor;
            const float dx = s_xy[j].x - pix.x;
            const float dy = s_xy[j].y - pix.y;
            const float4 co = s_co[j];
            const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
            if (power > 0.0f) continue;
            float alpha = fminf(alpha_max, co.w * expf(power));
            if (alpha < alpha_min) {
                if (!rr_alpha) continue;
                const float u_a = ucc_rand01(static_cast<uint32_t>(p), static_cast<uint32_t>(s_id[j]), ucc_seed);
                if (u_a * alpha_min >= alpha) continue;
                alpha = alpha_min;
            }
            const float test_T = T * (1.0f - alpha);
            if (test_T < t_thresh) {
                done = true;
                continue;
            }
            const float w = alpha * T;
#pragma unroll
            for (int c = 0; c < CH; ++c) acc[c] += s_col[CH * j + c] * w;
            T = test_T;
            last = contributor;
        }
    }
    if (inside) {
#pragma unroll
        for (int c = 0; c < CH; ++c) out_color[CH * p + c] = acc[c] + T * background[c];
        out_T[p] = T;
        n_contrib[p] = last;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// Walk each tile's list back to front, reconstructing transmittance by division, and
// accumulate gradients. Lanes of a warp share the same Gaussian at every step, so the
// per-Gaussian gradients are summed with warp shuffles before one atomicAdd per warp.
// ABS: also accumulate sum over pixels of |dL/dmean2d| per axis (AbsGS densification).
template <bool ABS>
__global__ void render_backward_kernel(const int2* __restrict__ ranges,
                                       const int* __restrict__ point_list, int width, int height,
                                       const float2* __restrict__ means2d,
                                       const float* __restrict__ conics,
                                       const float* __restrict__ opacities,
                                       const float* __restrict__ colors,
                                       const float* __restrict__ background, float alpha_max,
                                       float alpha_min, float t_min,
                                       int ucc_mode, uint32_t ucc_seed,
                                       const float* __restrict__ final_T,
                                       const int* __restrict__ n_contrib,
                                       const float* __restrict__ grad_color,
                                       const float* __restrict__ grad_alpha,
                                       float* __restrict__ d_means2d, float* __restrict__ d_conics,
                                       float* __restrict__ d_opacities,
                                       float* __restrict__ d_colors,
                                       float* __restrict__ d_means2d_abs) {
    constexpr int NG = ABS ? NG0 + 2 : NG0;
    const int tw = gridDim.x;
    const int tile = blockIdx.y * tw + blockIdx.x;
    const int tr = threadIdx.y * TILE + threadIdx.x;
    const int lane = tr & 31;
    const int px = blockIdx.x * TILE + threadIdx.x;
    const int py = blockIdx.y * TILE + threadIdx.y;
    const bool inside = px < width && py < height;
    const int p = inside ? py * width + px : 0;
    const float2 pix = {px + 0.5f, py + 0.5f};

    const int2 range = ranges[tile];

    __shared__ int s_id[BLOCK];
    __shared__ float2 s_xy[BLOCK];
    __shared__ float4 s_co[BLOCK];
    __shared__ float s_col[BLOCK * CH];
    __shared__ float s_grad[BLOCK * NG];   // per-Gaussian gradient sums of this tile and batch
    __shared__ int s_max_last;

    // Gaussians behind the last one any pixel of the tile composited get no gradient: start there.
    const int last = inside ? n_contrib[p] : 0;
    if (tr == 0) s_max_last = 0;
    __syncthreads();
    if (inside) atomicMax(&s_max_last, last);
    __syncthreads();
    const int range_end = range.x + s_max_last;
    int to_do = s_max_last;
    const int rounds = (to_do + BLOCK - 1) / BLOCK;

    const float T_final = inside ? final_T[p] : 1.0f;
    float T = T_final;
    int contributor = to_do;
    float dL_dpix[CH], accum[CH] = {0.0f}, last_color[CH] = {0.0f};
    float bg_dot = 0.0f;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        dL_dpix[c] = inside ? grad_color[CH * p + c] : 0.0f;
        bg_dot += background[c] * dL_dpix[c];
    }
    const float dL_dA = inside ? grad_alpha[p] : 0.0f;
    float last_alpha = 0.0f;

    const bool rr_alpha = (ucc_mode & 1) != 0;
    const bool rr_T = (ucc_mode & 2) != 0;

    for (int r = 0; r < rounds; ++r, to_do -= BLOCK) {
        __syncthreads();
        const int k = range_end - 1 - (r * BLOCK + tr);
        if (k >= range.x) {
            const int g = point_list[k];
            s_id[tr] = g;
            s_xy[tr] = means2d[g];
            s_co[tr] = make_float4(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2], opacities[g]);
#pragma unroll
            for (int c = 0; c < CH; ++c) s_col[CH * tr + c] = colors[CH * g + c];
        }
#pragma unroll
        for (int q = 0; q < NG; ++q) s_grad[NG * tr + q] = 0.0f;
        __syncthreads();
        const int n = min(BLOCK, to_do);
        for (int j = 0; j < n; ++j) {
            --contributor;
            bool valid = inside && contributor < last;
            const float dx = s_xy[j].x - pix.x;
            const float dy = s_xy[j].y - pix.y;
            const float4 co = s_co[j];
            const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
            const float G = expf(fminf(power, 0.0f));
            const float raw = co.w * G;
            float alpha = fminf(alpha_max, raw);
            bool stoch_a = false;
            if (valid && power <= 0.0f && alpha < alpha_min) {
                if (rr_alpha) {
                    const float u_a = ucc_rand01(static_cast<uint32_t>(p), static_cast<uint32_t>(s_id[j]), ucc_seed);
                    if (u_a * alpha_min < alpha) {
                        alpha = alpha_min;
                        stoch_a = true;
                    } else {
                        valid = false;
                    }
                } else {
                    valid = false;
                }
            } else {
                valid = valid && power <= 0.0f;
            }
            if (!__any_sync(0xffffffffu, valid)) continue;

            float v[NG] = {0.0f};   // colour (3), mean (2), conic (3), opacity (1)
            if (valid) {
                const float inv_pT = (rr_T && T < t_min) ? (t_min / fmaxf(T, t_min * T_FLOOR_RATIO)) : 1.0f;
                T = T / (1.0f - alpha);
                const float w = alpha * T;
                float dL_dalpha = 0.0f;
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const float col = s_col[CH * j + c];
                    accum[c] = last_alpha * last_color[c] + (1.0f - last_alpha) * accum[c];
                    last_color[c] = col;
                    dL_dalpha += (col - accum[c]) * dL_dpix[c];
                    v[c] = w * inv_pT * dL_dpix[c];
                }
                dL_dalpha *= T;
                last_alpha = alpha;
                dL_dalpha += T_final / (1.0f - alpha) * (dL_dA - bg_dot);
                dL_dalpha *= inv_pT;
                if (stoch_a) {
                    // Exact cancellation: (alpha_min / raw) * co.w * G == alpha_min
                    const float dL_dG_eff = dL_dalpha * alpha_min;
                    v[3] = dL_dG_eff * (-dx * co.x - dy * co.y);
                    v[4] = dL_dG_eff * (-dy * co.z - dx * co.y);
                    v[5] = -0.5f * dx * dx * dL_dG_eff;
                    v[6] = -dx * dy * dL_dG_eff;
                    v[7] = -0.5f * dy * dy * dL_dG_eff;
                    v[8] = dL_dalpha * (alpha_min / fmaxf(co.w, 1e-8f));
                    if (ABS) {
                        v[NG0] = fabsf(v[3]);
                        v[NG0 + 1] = fabsf(v[4]);
                    }
                } else if (raw <= alpha_max) {  // the clamp at alpha_max has zero gradient
                    const float dL_dG = co.w * dL_dalpha;
                    const float gdx = G * dx, gdy = G * dy;
                    v[3] = dL_dG * (-gdx * co.x - gdy * co.y);
                    v[4] = dL_dG * (-gdy * co.z - gdx * co.y);
                    v[5] = -0.5f * gdx * dx * dL_dG;
                    v[6] = -gdx * dy * dL_dG;
                    v[7] = -0.5f * gdy * dy * dL_dG;
                    v[8] = G * dL_dalpha;
                    if (ABS) {
                        v[NG0] = fabsf(v[3]);
                        v[NG0 + 1] = fabsf(v[4]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < NG; ++q) v[q] = warp_sum(v[q]);
            if (lane == 0) {
#pragma unroll
                for (int q = 0; q < NG; ++q) atomicAdd(&s_grad[NG * j + q], v[q]);  // shared memory
            }
        }
        __syncthreads();
        // One global atomicAdd per Gaussian (and value) per tile and batch.
        if (tr < n) {
            const int g = s_id[tr];
            const float* sg = s_grad + NG * tr;
#pragma unroll
            for (int c = 0; c < CH; ++c) if (sg[c] != 0.0f) atomicAdd(&d_colors[CH * g + c], sg[c]);
            if (sg[3] != 0.0f) atomicAdd(&d_means2d[2 * g], sg[3]);
            if (sg[4] != 0.0f) atomicAdd(&d_means2d[2 * g + 1], sg[4]);
            if (sg[5] != 0.0f) atomicAdd(&d_conics[3 * g], sg[5]);
            if (sg[6] != 0.0f) atomicAdd(&d_conics[3 * g + 1], sg[6]);
            if (sg[7] != 0.0f) atomicAdd(&d_conics[3 * g + 2], sg[7]);
            if (sg[8] != 0.0f) atomicAdd(&d_opacities[g], sg[8]);
            if (ABS) {
                if (sg[NG0] != 0.0f) atomicAdd(&d_means2d_abs[2 * g], sg[NG0]);
                if (sg[NG0 + 1] != 0.0f) atomicAdd(&d_means2d_abs[2 * g + 1], sg[NG0 + 1]);
            }
        }
    }
}

inline void check(const torch::Tensor& t, const char* name, torch::ScalarType dtype) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
}

}  // namespace

// Returns image (H, W, 3), final transmittance (H, W), last contributor (H, W),
// tile ranges (T, 2) and the sorted Gaussian ids of every (tile, Gaussian) pair.
std::vector<torch::Tensor> rasterize_forward(torch::Tensor means2d, torch::Tensor conics,
                                             torch::Tensor colors, torch::Tensor opacities,
                                             torch::Tensor depths, torch::Tensor radii,
                                             torch::Tensor extent, torch::Tensor background,
                                             int64_t width, int64_t height, double alpha_max,
                                             double alpha_min, double t_min,
                                             int64_t ucc_mode, int64_t ucc_seed) {
    check(means2d, "means2d", torch::kFloat32);
    check(conics, "conics", torch::kFloat32);
    check(colors, "colors", torch::kFloat32);
    check(opacities, "opacities", torch::kFloat32);
    check(depths, "depths", torch::kFloat32);
    check(radii, "radii", torch::kInt32);
    check(extent, "extent", torch::kInt32);
    TORCH_CHECK(extent.dim() == 2 && extent.size(1) == 2, "extent must be (N, 2)");
    check(background, "background", torch::kFloat32);
    TORCH_CHECK(colors.size(1) == CH, "only 3 colour channels are supported");
    const at::cuda::CUDAGuard guard(means2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    const int n = static_cast<int>(means2d.size(0));
    const int tw = static_cast<int>((width + TILE - 1) / TILE);
    const int th = static_cast<int>((height + TILE - 1) / TILE);
    auto i32 = means2d.options().dtype(torch::kInt32);
    auto i64 = means2d.options().dtype(torch::kInt64);

    auto counts = torch::empty({n}, i64);
    if (n > 0) {
        count_tiles_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            n, reinterpret_cast<const float2*>(means2d.data_ptr<float>()), radii.data_ptr<int>(),
            reinterpret_cast<const int2*>(extent.data_ptr<int>()), tw, th, counts.data_ptr<int64_t>());
    }
    auto offsets = torch::cumsum(counts, 0);
    const int64_t m = n > 0 ? offsets[-1].item<int64_t>() : 0;

    auto ranges = torch::zeros({th * tw, 2}, i32);
    auto point_list = torch::empty({m}, i32);
    if (m > 0) {
        auto keys = torch::empty({m}, i64);
        auto values = torch::empty({m}, i32);
        duplicate_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            n, reinterpret_cast<const float2*>(means2d.data_ptr<float>()), radii.data_ptr<int>(),
            reinterpret_cast<const int2*>(extent.data_ptr<int>()), depths.data_ptr<float>(), offsets.data_ptr<int64_t>(), tw, th,
            keys.data_ptr<int64_t>(), values.data_ptr<int>());
        TORCH_CHECK(m < (int64_t(1) << 31), "too many (tile, Gaussian) pairs: ", m);
        // LSD radix sort (stable) over only the bits in use: 32 depth bits + tile id bits.
        int tile_bits = 0;
        while ((1 << tile_bits) < tw * th) ++tile_bits;
        auto sorted_keys = torch::empty_like(keys);
        auto u64 = [](torch::Tensor& t) { return reinterpret_cast<unsigned long long*>(t.data_ptr<int64_t>()); };
        size_t temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, u64(keys), u64(sorted_keys),
                                        values.data_ptr<int>(), point_list.data_ptr<int>(),
                                        static_cast<int>(m), 0, 32 + tile_bits, stream);
        auto temp = torch::empty({static_cast<int64_t>(temp_bytes)}, means2d.options().dtype(torch::kUInt8));
        cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes, u64(keys), u64(sorted_keys),
                                        values.data_ptr<int>(), point_list.data_ptr<int>(),
                                        static_cast<int>(m), 0, 32 + tile_bits, stream);
        tile_ranges_kernel<<<static_cast<unsigned>((m + 255) / 256), 256, 0, stream>>>(
            m, sorted_keys.data_ptr<int64_t>(), reinterpret_cast<int2*>(ranges.data_ptr<int>()));
    }

    auto out_color = torch::empty({height, width, CH}, means2d.options());
    auto out_T = torch::empty({height, width}, means2d.options());
    auto n_contrib = torch::empty({height, width}, i32);
    const dim3 grid(tw, th), block(TILE, TILE);
    render_forward_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int2*>(ranges.data_ptr<int>()), point_list.data_ptr<int>(),
        static_cast<int>(width), static_cast<int>(height),
        reinterpret_cast<const float2*>(means2d.data_ptr<float>()), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), colors.data_ptr<float>(), background.data_ptr<float>(),
        static_cast<float>(alpha_max), static_cast<float>(alpha_min), static_cast<float>(t_min),
        static_cast<int>(ucc_mode), static_cast<uint32_t>(ucc_seed),
        out_color.data_ptr<float>(), out_T.data_ptr<float>(), n_contrib.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_color, out_T, n_contrib, ranges, point_list};
}

std::vector<torch::Tensor> rasterize_backward(torch::Tensor means2d, torch::Tensor conics,
                                              torch::Tensor colors, torch::Tensor opacities,
                                              torch::Tensor background, torch::Tensor ranges,
                                              torch::Tensor point_list, torch::Tensor final_T,
                                              torch::Tensor n_contrib, torch::Tensor grad_color,
                                              torch::Tensor grad_alpha, double alpha_max,
                                              double alpha_min, double t_min,
                                              int64_t ucc_mode, int64_t ucc_seed,
                                              torch::Tensor means2d_abs) {
    check(grad_color, "grad_color", torch::kFloat32);
    check(grad_alpha, "grad_alpha", torch::kFloat32);
    const at::cuda::CUDAGuard guard(means2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int height = static_cast<int>(final_T.size(0));
    const int width = static_cast<int>(final_T.size(1));
    const int tw = (width + TILE - 1) / TILE;
    const int th = (height + TILE - 1) / TILE;

    auto d_means2d = torch::zeros_like(means2d);
    auto d_conics = torch::zeros_like(conics);
    auto d_opacities = torch::zeros_like(opacities);
    auto d_colors = torch::zeros_like(colors);
    const dim3 grid(tw, th), block(TILE, TILE);
    const bool abs_grad = means2d_abs.numel() > 0;
    if (abs_grad) check(means2d_abs, "means2d_abs", torch::kFloat32);
    auto kernel = abs_grad ? render_backward_kernel<true> : render_backward_kernel<false>;
    kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int2*>(ranges.data_ptr<int>()), point_list.data_ptr<int>(), width,
        height, reinterpret_cast<const float2*>(means2d.data_ptr<float>()),
        conics.data_ptr<float>(), opacities.data_ptr<float>(), colors.data_ptr<float>(),
        background.data_ptr<float>(), static_cast<float>(alpha_max), static_cast<float>(alpha_min),
        static_cast<float>(t_min), static_cast<int>(ucc_mode), static_cast<uint32_t>(ucc_seed),
        final_T.data_ptr<float>(), n_contrib.data_ptr<int>(),
        grad_color.data_ptr<float>(), grad_alpha.data_ptr<float>(), d_means2d.data_ptr<float>(),
        d_conics.data_ptr<float>(), d_opacities.data_ptr<float>(), d_colors.data_ptr<float>(),
        abs_grad ? means2d_abs.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_means2d, d_conics, d_opacities, d_colors};
}
