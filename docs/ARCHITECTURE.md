# Architecture

This file maps the code and records design decisions. The whiteboard derivations listed in
the plan README are deliberately not written here.

## Pipeline per training step

```
GaussianModel (means, log-scales, quats, opacity logits, SH)
   |  activations (exp, sigmoid, normalise)
   v
projection + SH colour   gs/projection.py + gs/sh.py      (PyTorch, autograd)
                         gs/csrc/projection.cu            (CUDA, handwritten backward)
   |  means2d, conics, depths, radii, colours
   v
rasterizer               gs/rasterize_ref.py              (PyTorch, autograd)
                         gs/csrc/rasterizer.cu            (CUDA, handwritten backward)
   |  image, accumulated alpha
   v
loss = 0.8 L1 + 0.2 (1 - SSIM)      gs/losses.py
   |  backward; screen-space gradient of means2d feeds densification
   v
Adam step; clone / split / prune / opacity reset    gs/densify.py
```

Backends (`--backend`): `ref` = all PyTorch, `cuda_raster` = PyTorch projection + CUDA
rasterizer, `cuda` = both stages in CUDA, `gsplat` = gsplat 1.5.3, used only as the
comparison. The training loop, densification and hyperparameters are shared, so a
benchmark difference between `cuda` and `gsplat` comes from the renderer alone.

## Conventions shared by every backend

- Cameras are OpenCV/COLMAP: `p_cam = R p_world + t`, x right, y down, z forward.
  Pixel centres are at `(u + 0.5, v + 0.5)`, so a point projects to `fx x / z + cx`.
- 16x16 tiles. A Gaussian touches the tile rectangle
  `floor((mean -/+ r [+ 15]) / 16)` clamped to the grid, `r = ceil(3 sqrt(lambda_max))`.
- Culling: camera z <= 0.2, non-positive-definite 2D covariance, or an empty tile rectangle.
- 0.3 px^2 is added to the 2D covariance diagonal (low-pass filter).
- The off-axis position in the Jacobian is clamped to 1.3x the half field of view.
- Compositing is front to back; a Gaussian is skipped when `alpha < 1/255`; alpha is clamped
  at 0.99 (with zero gradient through the clamp); a pixel stops once its transmittance would
  fall below 1e-4, and the Gaussian that would cross the threshold is not composited.
- Colour = `max(SH(dir) + 0.5, 0)` with `dir` from the camera centre to the mean.

The reference rasterizer reproduces the sequential stopping rule with prefix products:
Gaussian i is composited iff the inclusive product of `(1 - alpha)` up to i is still
>= 1e-4. `tests/test_rasterize_ref.py` checks it against a literal per-pixel loop.

## CUDA rasterizer (`gs/csrc/rasterizer.cu`)

1. `count_tiles_kernel`: number of tiles each Gaussian touches; `cumsum` gives offsets.
2. `duplicate_kernel`: one 64-bit key per (tile, Gaussian): tile id in the high 32 bits, the
   float bits of the (positive) depth in the low 32 bits. Values are Gaussian ids.
3. `cub::DeviceRadixSort::SortPairs` over the low `32 + ceil(log2(tiles))` key bits only:
   one stable LSD radix sort orders by tile, then depth, then Gaussian id (the same
   tie-break as the reference's stable sort).
4. `tile_ranges_kernel`: start/end of every tile's slice of the sorted list.
5. `render_forward_kernel`: one 16x16 block per tile; Gaussians are loaded into shared memory
   256 at a time (position, conic, opacity, colour); the block exits early once every pixel is saturated. Per pixel it stores
   the final transmittance and the index of the last composited Gaussian.
6. `render_backward_kernel`: walks the same list back to front, recovering transmittance by
   division and the colour of everything behind with a running sum. It starts at the
   furthest Gaussian that any pixel of the tile composited (a block-wide max of the stored
   last-contributor index), skipping the occluded tail. All lanes of a warp visit the same
   Gaussian at each step, so gradients are summed with warp shuffles, the 8 warps of a tile
   add into shared memory, and each tile writes one global `atomicAdd` per Gaussian and
   value per batch instead of one per pixel.

## CUDA projection (`gs/csrc/projection.cu`)

One thread per Gaussian computes camera-space mean, Jacobian, `Sigma = R S S^T R^T`, the 2D
covariance and its inverse, radius, culling and SH colour. The backward recomputes these and
chains gradients from `means2d`, `conics` and colours back to means, scales, quaternions
(through the normalisation) and SH coefficients, including the gradient of colour through
the viewing direction. Depths and radii are not differentiable.

## Tests

| file | what it checks |
|---|---|
| `test_sh.py` | SH basis orthonormality (Monte Carlo), degree truncation |
| `test_projection.py` | rotation matrices, on-axis closed form, Jacobian approximation vs Monte Carlo projection of samples, culling |
| `test_rasterize_ref.py` | reference vs per-pixel loop (incl. early termination, image size not a multiple of 16), chunking invariance, binning order, float64 `gradcheck` through projection + rasterization |
| `test_rasterize_cuda.py` | CUDA forward and all rasterizer gradients vs reference autograd; binning identical to the reference; empty scene |
| `test_project_cuda.py` | CUDA projection/SH forward and gradients vs PyTorch for SH degree 0-3; full render gradient parity `ref` vs `cuda` |
| `test_densify.py` | clone/split/prune counts, split scale factor 1.6, Adam state kept in sync, opacity reset |
| `test_colmap_export.py` | COLMAP text round trip, camera extent, `.ply` round trip |
