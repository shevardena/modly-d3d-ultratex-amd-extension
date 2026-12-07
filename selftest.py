"""Self-test without the UltraTex weights:  venv\\Scripts\\python selftest.py [mesh.glb] [out_dir]

1. convrot int8 linear layer matches the dense layer it was quantized from;
2. Flux2 sigmas match ComfyUI's exp time shift (2.02 -> 1, .958, .883, .715, 0 at 4 steps);
3. render + bake round trip: the six views painted with their own normal encoding, baked
   onto the UVs, must reproduce each texel's own normal encoding.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent / "vendor")]
import texturing as tx
import ultratex_model as um

dev = "cuda" if torch.cuda.is_available() else "cpu"

# 1. convrot: W -> rotate rows blockwise -> int8 per row; forward rotates x the same way.
torch.manual_seed(0)
w = torch.randn(512, 768, device=dev) * 0.02
h = um.hadamard(device=dev)
assert torch.allclose(h @ h, torch.eye(256, device=dev), atol=1e-5), "H must be its own inverse"
q, s = um.quantize_rows(um.rotate(w, h))
lin = um.QLinear(q, s, h.to(torch.bfloat16)).to(dev)
x = torch.randn(4, 768, device=dev, dtype=torch.bfloat16)
ref = x.float() @ w.T
err = ((lin(x).float() - ref).norm() / ref.norm()).item()
assert err < 0.03, f"convrot linear error {err:.4f}"
print(f"[ok] convrot int8 linear: relative error {err:.4f}")

# 2. ComfyUI's flux2 schedule.
sig = [round(float(v), 4) for v in um.comfy_flux2_sigmas(4)]
assert np.allclose(sig, [1, 0.9577, 0.8829, 0.7153, 0], atol=1e-3), sig
print(f"[ok] sigmas {sig}")

# 3. render + bake: views painted with their own normal encoding must bake back to each
# texel's own normal encoding. Exact on a sphere; a real mesh has hidden inner surfaces and
# texels no view sees, so its error is only reported (and its baked GLB saved to look at).
import trimesh
from PIL import Image

out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
out_dir.mkdir(parents=True, exist_ok=True)


def round_trip(mesh, name, max_faces=100_000):
    t0 = time.time()
    v, f, n, uv = tx.prepare_uvs(mesh, max_faces, 2048, print)
    print(f"     {name}: UVs for {len(f):,} faces in {time.time() - t0:.1f}s")
    rast = tx.Rasterizer(tx.normalize_mesh(v), f, n, uv)
    try:
        renders = [rast.render_view(i, 1024) for i in range(6)]
        assert all(m.any() for _, m, _ in renders), "a view saw nothing"
        enc = [tx.encode_normals(nn, m) for nn, m, _ in renders]
        grid = np.full((2048, 3072, 3), 255, np.uint8)
        for img, (r, c) in zip(enc, tx.VIEW_GRID):
            grid[r * 1024:(r + 1) * 1024, c * 1024:(c + 1) * 1024] = img
        Image.fromarray(grid).save(out_dir / f"selftest_{name}_normals.png")
        t0 = time.time()
        tex = tx.bake(rast, [(e / 255.0, m, d) for e, (_, m, d) in zip(enc, renders)], 2048, device=dev)
        print(f"     {name}: bake 2048 in {time.time() - t0:.1f}s")
        _, uv_nrm, cov = rast.render_uv(2048)
    finally:
        rast.release()
    # Normals carry no reliable sign (views turn them to the camera), so take the closer of +-n.
    un = uv_nrm / np.linalg.norm(uv_nrm, axis=-1, keepdims=True).clip(1e-6)
    diff = np.minimum(*(np.abs(tex[cov].astype(np.int16) - tx.encode_normals(s * un, cov)[cov]).mean(1)
                        for s in (1, -1)))
    print(f"     {name}: texel error median {np.median(diff):.1f}, 90th pct {np.percentile(diff, 90):.1f} (of 255)")
    trimesh.Trimesh(v, f, vertex_normals=n, process=False, visual=trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(tex), metallicFactor=0.0, roughnessFactor=1.0),
    )).export(out_dir / f"selftest_{name}_baked.glb")
    return diff


diff = round_trip(trimesh.creation.icosphere(5), "sphere")
assert np.median(diff) < 2 and np.percentile(diff, 90) < 6, "projection/bake is off"
print("[ok] render + bake round trip on a sphere")
if len(sys.argv) > 1 and sys.argv[1]:  # "" = no mesh, only an output dir
    round_trip(trimesh.load(sys.argv[1], force="mesh", process=False), Path(sys.argv[1]).stem)
print(f"ok -> {out_dir}")
