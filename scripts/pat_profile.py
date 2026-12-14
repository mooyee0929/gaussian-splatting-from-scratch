"""Time the pieces of one PAT step on a fresh garden model (pilot engineering only)."""
import time
import torch
from gs.data import load_colmap_scene
from gs.model import GaussianModel, render, RenderOptions
from gs.pat import pop_loss, sample_tiles

scene = load_colmap_scene("data/360_v2/garden", images="images_4")
model = GaussianModel.from_points(scene.points.cuda(), scene.colors.cuda(), 3)
cam = scene.train_cams[0].to("cuda")
gen = torch.Generator(device="cuda").manual_seed(0)
def step(pat):
    out = render(model, cam, 3, torch.zeros(3, device="cuda"), backend="cuda", opts=RenderOptions(keep_aux=pat))
    loss = out.image.mean()
    if pat:
        lp, _ = pop_loss(model, cam, out, 0.99, sample_tiles(cam.width, cam.height, 32, gen, "cuda"))
        loss = loss + lp
    loss.backward()
    model.zero_grad(set_to_none=True)
for pat in (False, True):
    for _ in range(3): step(pat)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10): step(pat)
    torch.cuda.synchronize(); print("pat" if pat else "base", (time.time() - t) / 10 * 1e3, "ms/step", flush=True)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(3): step(True)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
