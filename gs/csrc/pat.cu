// PAT pilot kernels (forward only, no gradients):
//   pat_gather     - for selected tiles, the ids of each pixel's composited fragments in the
//                    global-sort order (the order the standard rasterizer blends them in).
//   pp_count       - per pixel, the number of fragments with power <= 0 and alpha >= 1/255.
//   pp_render_band - per-pixel *exact* sort by the max-density depth along the ray
//                    (StopThePop-style reference), for a band of tile rows. Returns three
//                    composites of the same fragments: global order (G, must equal the
//                    standard renderer), per-pixel order (P), and global order with every
//                    adjacent inversion swapped once (A); plus P's expected depth and alpha.
// Thresholds and pixel conventions are those of rasterizer.cu.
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
constexpr float ALPHA_MIN = 1.0f / 255.0f;
constexpr float T_MIN = 1e-4f;

__device__ __forceinline__ float frag_alpha(float2 m, float4 co, float2 pix, float alpha_max,
                                            bool& ok) {
    const float dx = m.x - pix.x, dy = m.y - pix.y;
    const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
    if (power > 0.0f) { ok = false; return 0.0f; }
    const float a = fminf(alpha_max, co.w * expf(power));
    ok = a >= ALPHA_MIN;
    return a;
}

__global__ void gather_kernel(const int* __restrict__ tile_sel, const int2* __restrict__ ranges,
                              const int* __restrict__ point_list, int width, int height, int tw,
                              const float2* __restrict__ means2d, const float* __restrict__ conics,
                              const float* __restrict__ opacities, float alpha_max, int K,
                              int* __restrict__ out_ids, int* __restrict__ out_pix) {
    const int tile = tile_sel[blockIdx.x];
    const int bx = tile % tw, by = tile / tw;
    const int tr = threadIdx.y * TILE + threadIdx.x;
    const int px = bx * TILE + threadIdx.x, py = by * TILE + threadIdx.y;
    const bool inside = px < width && py < height;
    const float2 pix = {px + 0.5f, py + 0.5f};
    const int2 range = ranges[tile];
    const int rounds = (range.y - range.x + BLOCK - 1) / BLOCK;
    int to_do = range.y - range.x;
    __shared__ int s_id[BLOCK];
    __shared__ float2 s_xy[BLOCK];
    __shared__ float4 s_co[BLOCK];
    const int row = blockIdx.x * BLOCK + tr;
    out_pix[2 * row] = inside ? px : -1;
    out_pix[2 * row + 1] = inside ? py : -1;
    bool done = !inside;
    float T = 1.0f;
    int cnt = 0;
    for (int r = 0; r < rounds; ++r, to_do -= BLOCK) {
        if (__syncthreads_count(done) == BLOCK) break;
        const int k = range.x + r * BLOCK + tr;
        if (k < range.y) {
            const int g = point_list[k];
            s_id[tr] = g;
            s_xy[tr] = means2d[g];
            s_co[tr] = make_float4(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2], opacities[g]);
        }
        __syncthreads();
        const int n = min(BLOCK, to_do);
        for (int j = 0; !done && j < n; ++j) {
            bool ok;
            const float a = frag_alpha(s_xy[j], s_co[j], pix, alpha_max, ok);
            if (!ok) continue;
            const float test_T = T * (1.0f - a);
            if (test_T < T_MIN) { done = true; continue; }
            out_ids[static_cast<int64_t>(row) * K + cnt] = s_id[j];
            T = test_T;
            if (++cnt == K) done = true;
        }
    }
}

// Pass 1 (FILL = false): count fragments per pixel. Pass 2 (FILL = true): write them, in global
// order, with key = (band pixel id << 32) | depth bits, where depth = max-density ray depth t*.
template <bool FILL>
__global__ void pp_frag_kernel(const int2* __restrict__ ranges, const int* __restrict__ point_list,
                               int width, int height, int ty0, int y0,
                               const float2* __restrict__ means2d, const float* __restrict__ conics,
                               const float* __restrict__ opacities, float alpha_max,
                               const float* __restrict__ Ainv, const float* __restrict__ bvec,
                               float fx, float fy, float cx, float cy,
                               int* __restrict__ counts, const int64_t* __restrict__ offsets,
                               uint64_t* __restrict__ keys, int* __restrict__ gbuf,
                               float* __restrict__ tbuf) {
    const int tw = gridDim.x;
    const int by = blockIdx.y + ty0;
    const int tile = by * tw + blockIdx.x;
    const int tr = threadIdx.y * TILE + threadIdx.x;
    const int px = blockIdx.x * TILE + threadIdx.x, py = by * TILE + threadIdx.y;
    const bool inside = px < width && py < height;
    const float2 pix = {px + 0.5f, py + 0.5f};
    const float rx = (pix.x - cx) / fx, ry = (pix.y - cy) / fy;
    const int2 range = ranges[tile];
    const int rounds = (range.y - range.x + BLOCK - 1) / BLOCK;
    int to_do = range.y - range.x;
    __shared__ int s_id[BLOCK];
    __shared__ float2 s_xy[BLOCK];
    __shared__ float4 s_co[BLOCK];
    __shared__ float s_A[BLOCK * 6];
    __shared__ float s_b[BLOCK * 3];
    const int pl = inside ? (py - y0) * width + px : 0;
    int64_t pos = (FILL && inside) ? offsets[pl] : 0;
    int cnt = 0;
    for (int r = 0; r < rounds; ++r, to_do -= BLOCK) {
        __syncthreads();
        const int k = range.x + r * BLOCK + tr;
        if (k < range.y) {
            const int g = point_list[k];
            s_id[tr] = g;
            s_xy[tr] = means2d[g];
            s_co[tr] = make_float4(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2], opacities[g]);
            if (FILL) {
#pragma unroll
                for (int q = 0; q < 6; ++q) s_A[6 * tr + q] = Ainv[6 * g + q];
#pragma unroll
                for (int q = 0; q < 3; ++q) s_b[3 * tr + q] = bvec[3 * g + q];
            }
        }
        __syncthreads();
        if (!inside) continue;
        const int n = min(BLOCK, to_do);
        for (int j = 0; j < n; ++j) {
            bool ok;
            frag_alpha(s_xy[j], s_co[j], pix, alpha_max, ok);
            if (!ok) continue;
            if (FILL) {
                // A = [a00 a01 a02 a11 a12 a22]; ray d = (rx, ry, 1); t* = d.b / d.A.d
                const float* A = s_A + 6 * j;
                const float* b = s_b + 3 * j;
                const float dAd = A[0] * rx * rx + 2.0f * A[1] * rx * ry + 2.0f * A[2] * rx +
                                  A[3] * ry * ry + 2.0f * A[4] * ry + A[5];
                const float db = b[0] * rx + b[1] * ry + b[2];
                float t = db / dAd;
                if (!(t > 0.0f)) t = 0.0f;   // also maps NaN to 0
                keys[pos] = (static_cast<uint64_t>(pl) << 32) | __float_as_uint(t);
                gbuf[pos] = s_id[j];
                tbuf[pos] = t;
                ++pos;
            }
            ++cnt;
        }
    }
    if (!FILL && inside) counts[pl] = cnt;
}

__device__ __forceinline__ void blend(int g, float tz, float2 pix, float alpha_max,
                                      const float2* __restrict__ means2d,
                                      const float* __restrict__ conics,
                                      const float* __restrict__ opacities,
                                      const float* __restrict__ colors, float& T, float* acc,
                                      float& dep, bool& done) {
    bool ok;
    const float4 co = make_float4(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2], opacities[g]);
    const float a = frag_alpha(means2d[g], co, pix, alpha_max, ok);
    if (!ok) return;
    const float test_T = T * (1.0f - a);
    if (test_T < T_MIN) { done = true; return; }
    const float w = a * T;
#pragma unroll
    for (int c = 0; c < CH; ++c) acc[c] += colors[CH * g + c] * w;
    dep += tz * w;
    T = test_T;
}

__global__ void pp_composite_kernel(int npix, int width, int y0,
                                    const int* __restrict__ counts,
                                    const int64_t* __restrict__ offsets,
                                    const int* __restrict__ gbuf, const float* __restrict__ tbuf,
                                    const int* __restrict__ sorted_g,
                                    const uint64_t* __restrict__ sorted_keys,
                                    const float2* __restrict__ means2d,
                                    const float* __restrict__ conics,
                                    const float* __restrict__ opacities,
                                    const float* __restrict__ colors,
                                    const float* __restrict__ background, float alpha_max,
                                    float* __restrict__ outG, float* __restrict__ outP,
                                    float* __restrict__ outA, float* __restrict__ depP,
                                    float* __restrict__ alphaP) {
    const int pl = blockIdx.x * blockDim.x + threadIdx.x;
    if (pl >= npix) return;
    const int px = pl % width, py = y0 + pl / width;
    const float2 pix = {px + 0.5f, py + 0.5f};
    const int64_t s = offsets[pl], e = s + counts[pl];
    {   // G: global order
        float T = 1.0f, acc[CH] = {0.0f, 0.0f, 0.0f}, dep = 0.0f;
        bool done = false;
        for (int64_t i = s; i < e && !done; ++i)
            blend(gbuf[i], 0.0f, pix, alpha_max, means2d, conics, opacities, colors, T, acc, dep, done);
        for (int c = 0; c < CH; ++c) outG[CH * pl + c] = acc[c] + T * background[c];
    }
    {   // P: per-pixel order by t*
        float T = 1.0f, acc[CH] = {0.0f, 0.0f, 0.0f}, dep = 0.0f;
        bool done = false;
        for (int64_t i = s; i < e && !done; ++i)
            blend(sorted_g[i], __uint_as_float(static_cast<uint32_t>(sorted_keys[i] & 0xffffffffull)),
                  pix, alpha_max, means2d, conics, opacities, colors, T, acc, dep, done);
        for (int c = 0; c < CH; ++c) outP[CH * pl + c] = acc[c] + T * background[c];
        depP[pl] = dep;
        alphaP[pl] = 1.0f - T;
    }
    {   // A: global order, each adjacent inversion swapped once, greedily front to back
        float T = 1.0f, acc[CH] = {0.0f, 0.0f, 0.0f}, dep = 0.0f;
        bool done = false;
        int64_t i = s;
        while (i < e && !done) {
            if (i + 1 < e && tbuf[i] > tbuf[i + 1]) {
                blend(gbuf[i + 1], 0.0f, pix, alpha_max, means2d, conics, opacities, colors, T, acc, dep, done);
                if (!done)
                    blend(gbuf[i], 0.0f, pix, alpha_max, means2d, conics, opacities, colors, T, acc, dep, done);
                i += 2;
            } else {
                blend(gbuf[i], 0.0f, pix, alpha_max, means2d, conics, opacities, colors, T, acc, dep, done);
                i += 1;
            }
        }
        for (int c = 0; c < CH; ++c) outA[CH * pl + c] = acc[c] + T * background[c];
    }
}

inline void check(const torch::Tensor& t, const char* name, torch::ScalarType dtype) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
}

}  // namespace

std::vector<torch::Tensor> pat_gather(torch::Tensor ranges, torch::Tensor point_list,
                                      torch::Tensor means2d, torch::Tensor conics,
                                      torch::Tensor opacities, torch::Tensor tile_sel,
                                      int64_t width, int64_t height, double alpha_max, int64_t K) {
    check(ranges, "ranges", torch::kInt32);
    check(point_list, "point_list", torch::kInt32);
    check(means2d, "means2d", torch::kFloat32);
    check(conics, "conics", torch::kFloat32);
    check(opacities, "opacities", torch::kFloat32);
    check(tile_sel, "tile_sel", torch::kInt32);
    const at::cuda::CUDAGuard guard(means2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n = static_cast<int>(tile_sel.size(0));
    const int tw = static_cast<int>((width + TILE - 1) / TILE);
    auto i32 = means2d.options().dtype(torch::kInt32);
    auto ids = torch::full({static_cast<int64_t>(n) * BLOCK, K}, -1, i32);
    auto pix = torch::empty({static_cast<int64_t>(n) * BLOCK, 2}, i32);
    if (n > 0) {
        gather_kernel<<<n, dim3(TILE, TILE), 0, stream>>>(
            tile_sel.data_ptr<int>(), reinterpret_cast<const int2*>(ranges.data_ptr<int>()),
            point_list.data_ptr<int>(), static_cast<int>(width), static_cast<int>(height), tw,
            reinterpret_cast<const float2*>(means2d.data_ptr<float>()), conics.data_ptr<float>(),
            opacities.data_ptr<float>(), static_cast<float>(alpha_max), static_cast<int>(K),
            ids.data_ptr<int>(), pix.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ids, pix};
}

torch::Tensor pp_count(torch::Tensor ranges, torch::Tensor point_list, torch::Tensor means2d,
                       torch::Tensor conics, torch::Tensor opacities, int64_t width,
                       int64_t height, double alpha_max) {
    check(ranges, "ranges", torch::kInt32);
    check(point_list, "point_list", torch::kInt32);
    const at::cuda::CUDAGuard guard(means2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int tw = static_cast<int>((width + TILE - 1) / TILE);
    const int th = static_cast<int>((height + TILE - 1) / TILE);
    auto counts = torch::zeros({height, width}, means2d.options().dtype(torch::kInt32));
    pp_frag_kernel<false><<<dim3(tw, th), dim3(TILE, TILE), 0, stream>>>(
        reinterpret_cast<const int2*>(ranges.data_ptr<int>()), point_list.data_ptr<int>(),
        static_cast<int>(width), static_cast<int>(height), 0, 0,
        reinterpret_cast<const float2*>(means2d.data_ptr<float>()), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), static_cast<float>(alpha_max), nullptr, nullptr, 1.f, 1.f,
        0.f, 0.f, counts.data_ptr<int>(), nullptr, nullptr, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts;
}

// Rows [ty0 * 16, ty1 * 16) of the image. counts_band: (rows, W) int32 from pp_count.
std::vector<torch::Tensor> pp_render_band(torch::Tensor ranges, torch::Tensor point_list,
                                          torch::Tensor means2d, torch::Tensor conics,
                                          torch::Tensor opacities, torch::Tensor colors,
                                          torch::Tensor Ainv, torch::Tensor bvec,
                                          torch::Tensor counts_band, torch::Tensor background,
                                          int64_t ty0, int64_t ty1, int64_t width, int64_t height,
                                          double fx, double fy, double cx, double cy,
                                          double alpha_max) {
    check(colors, "colors", torch::kFloat32);
    check(Ainv, "Ainv", torch::kFloat32);
    check(bvec, "bvec", torch::kFloat32);
    check(counts_band, "counts_band", torch::kInt32);
    check(background, "background", torch::kFloat32);
    const at::cuda::CUDAGuard guard(means2d.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int tw = static_cast<int>((width + TILE - 1) / TILE);
    const int y0 = static_cast<int>(ty0 * TILE);
    const int rows = static_cast<int>(counts_band.size(0));
    const int npix = rows * static_cast<int>(width);
    auto flat = counts_band.reshape({-1}).to(torch::kInt64);
    auto incl = torch::cumsum(flat, 0);
    const int64_t m = npix > 0 ? incl[-1].item<int64_t>() : 0;
    auto offsets = (incl - flat).contiguous();
    TORCH_CHECK(m < (int64_t(1) << 31), "too many fragments in band: ", m);
    auto f32 = means2d.options();
    auto i32 = f32.dtype(torch::kInt32);
    auto i64 = f32.dtype(torch::kInt64);
    auto keys = torch::empty({std::max<int64_t>(m, 1)}, i64);
    auto skeys = torch::empty_like(keys);
    auto gbuf = torch::empty({std::max<int64_t>(m, 1)}, i32);
    auto sg = torch::empty_like(gbuf);
    auto tbuf = torch::empty({std::max<int64_t>(m, 1)}, f32);
    auto u64 = [](torch::Tensor& t) { return reinterpret_cast<uint64_t*>(t.data_ptr<int64_t>()); };
    if (m > 0) {
        pp_frag_kernel<true><<<dim3(tw, static_cast<int>(ty1 - ty0)), dim3(TILE, TILE), 0, stream>>>(
            reinterpret_cast<const int2*>(ranges.data_ptr<int>()), point_list.data_ptr<int>(),
            static_cast<int>(width), static_cast<int>(height), static_cast<int>(ty0), y0,
            reinterpret_cast<const float2*>(means2d.data_ptr<float>()), conics.data_ptr<float>(),
            opacities.data_ptr<float>(), static_cast<float>(alpha_max), Ainv.data_ptr<float>(),
            bvec.data_ptr<float>(), static_cast<float>(fx), static_cast<float>(fy),
            static_cast<float>(cx), static_cast<float>(cy), nullptr, offsets.data_ptr<int64_t>(),
            u64(keys), gbuf.data_ptr<int>(), tbuf.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        int pix_bits = 0;
        while ((int64_t(1) << pix_bits) < npix) ++pix_bits;
        size_t temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, u64(keys), u64(skeys),
                                        gbuf.data_ptr<int>(), sg.data_ptr<int>(),
                                        static_cast<int>(m), 0, 32 + pix_bits, stream);
        auto temp = torch::empty({static_cast<int64_t>(temp_bytes)}, f32.dtype(torch::kUInt8));
        cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes, u64(keys), u64(skeys),
                                        gbuf.data_ptr<int>(), sg.data_ptr<int>(),
                                        static_cast<int>(m), 0, 32 + pix_bits, stream);
    }
    auto outG = torch::empty({rows, width, CH}, f32);
    auto outP = torch::empty({rows, width, CH}, f32);
    auto outA = torch::empty({rows, width, CH}, f32);
    auto depP = torch::empty({rows, width}, f32);
    auto alphaP = torch::empty({rows, width}, f32);
    if (npix > 0) {
        pp_composite_kernel<<<(npix + 255) / 256, 256, 0, stream>>>(
            npix, static_cast<int>(width), y0, counts_band.data_ptr<int>(),
            offsets.data_ptr<int64_t>(), gbuf.data_ptr<int>(), tbuf.data_ptr<float>(),
            sg.data_ptr<int>(), u64(skeys),
            reinterpret_cast<const float2*>(means2d.data_ptr<float>()), conics.data_ptr<float>(),
            opacities.data_ptr<float>(), colors.data_ptr<float>(), background.data_ptr<float>(),
            static_cast<float>(alpha_max), outG.data_ptr<float>(), outP.data_ptr<float>(),
            outA.data_ptr<float>(), depP.data_ptr<float>(), alphaP.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {outG, outP, outA, depP, alphaP, torch::tensor({m})};
}
