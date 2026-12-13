# gaussian-splatting-from-scratch

不依賴現成 rasterizer，自己實作 3D Gaussian Splatting 的可微分 rasterizer 與訓練流程，再對 gsplat 比品質與速度。

優先度 P1，第一波（2026-12-14 – 2027-01-10），約 70 人時，20–40 GPU 小時。總覽見 `cv-portfolio-roadmap`。

## 要證明什麼

真的懂 3DGS 的數學與實作，而不只是會跑別人的程式。對應 neural rendering、3D reconstruction、simulation 的職缺。和已有的 `nerf-volume-rendering-pytorch`（NeRF 從零寫）與 `Med3D`（3DGS 改做 MRI）連成一條線。

## 範圍

1. PyTorch 參考實作（慢但清楚）：3D covariance 投影成 2D、spherical harmonics 顏色、深度排序、alpha compositing；autograd 的梯度當標準答案
2. CUDA backend：tile binning、每個 tile 內排序、forward 與手寫 backward；對參考實作做梯度比對測試
3. 訓練流程：SfM 點雲初始化、adaptive density control（clone／split／prune）、opacity reset、L1 加 SSIM loss
4. 匯出 `.ply`，可在瀏覽器 viewer 打開

CUDA backend 先求正確，速度對 gsplat 實測，不預設追得上。

Stretch：anti-aliasing（Mip-Splatting）、2DGS、動態場景。

## 成果

- 品質：Mip-NeRF 360 的 PSNR／SSIM／LPIPS，對 gsplat 與原論文
- 效能：訓練時間、render FPS、Gaussian 數量，對 gsplat
- 正確性：CUDA backward 對 PyTorch autograd 的梯度誤差
- Demo：GitHub Pages 上 2–3 個自己訓好的場景，瀏覽器可轉

## 怎麼部署

- `pip install`（含 CUDA extension 編譯）
- CLI：`gs train`、`gs render`、`gs export`
- Dockerfile（CUDA）
- 靜態 web viewer 頁

## 里程碑

- [x] M1 PyTorch 參考 rasterizer 與測試，單張圖 overfit
- [x] M2 訓練流程與 densification，小場景收斂
- [x] M3 CUDA forward／backward，梯度 parity 測試
- [x] M4 Mip-NeRF 360 benchmark，對 gsplat
- [ ] M5 匯出、web viewer 頁、英文 README 與數字表

## 資料與算力

- Mip-NeRF 360、Tanks and Temples（公開下載）
- M1–M2 可在本機用小解析度做；M3 之後要 NVIDIA GPU

## 相依套件

PyTorch、CUDA toolkit、pytest。gsplat 只當對照組。

## 做完要能白板講

- 3D Gaussian 怎麼投影成 2D（透視投影的 Jacobian、EWA splatting）
- Alpha compositing 的 forward 與 backward
- Tile-based rasterization 為什麼快
- Densification 的 clone／split／prune 各在解決什麼問題
- 3DGS 和 NeRF 的取捨，3DGS 的典型 artifact 從哪來

## 和其他 repo 的關係

可以吃 `sfm-from-scratch-cpp` 輸出的 COLMAP 格式。`feedforward-3d-zoom` 可能用它做下游評測，它的退路「per-Gaussian SH 頻寬」也會在這個 rasterizer 裡做。
