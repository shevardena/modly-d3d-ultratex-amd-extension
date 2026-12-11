"""Check the pure-PyTorch shims against independent references. Run with a venv that has torch."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "shims"))
import cudavoxelize
import fillhole_cpp
import flash_attn

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
torch.manual_seed(0)


def naive(q, k, v):  # [B,N,H,D]
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / q.shape[-1] ** 0.5
    return torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1), v.float())


# --- flash_attn: dense, packed, chunked and varlen paths
dt = torch.float16 if dev == "cuda" else torch.float32
q, k, v = (torch.randn(2, 300, 4, 64, device=dev, dtype=dt) for _ in range(3))
ref = naive(q, k, v)
assert torch.allclose(flash_attn.flash_attn_func(q, k, v).float(), ref, atol=2e-2)
assert torch.allclose(flash_attn.flash_attn_qkvpacked_func(torch.stack((q, k, v), 2)).float(), ref, atol=2e-2)
budget = flash_attn._SCORE_BUDGET
flash_attn._SCORE_BUDGET = 2 * 4 * 300 * 7  # force 7-query chunks
assert torch.allclose(flash_attn.flash_attn_func(q, k, v).float(), ref, atol=2e-2)
flash_attn._SCORE_BUDGET = budget
lens = [5, 64, 1, 130]
cu = torch.tensor([0] + np.cumsum(lens).tolist(), device=dev, dtype=torch.int32)
T = sum(lens)
qkv = torch.randn(T, 3, 4, 64, device=dev, dtype=dt)
out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu, max(lens))
for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
    r = naive(*(qkv[None, a:b, i] for i in range(3)))[0]
    assert torch.allclose(out[a:b].float(), r, atol=2e-2)
kv_lens = [7, 9, 3, 11]
ck = torch.tensor([0] + np.cumsum(kv_lens).tolist(), device=dev, dtype=torch.int32)
qv, kv = torch.randn(T, 4, 64, device=dev, dtype=dt), torch.randn(sum(kv_lens), 2, 4, 64, device=dev, dtype=dt)
out = flash_attn.flash_attn_varlen_kvpacked_func(qv, kv, cu, ck, max(lens), max(kv_lens))
for i in range(4):
    a, b, c, d = cu[i].item(), cu[i + 1].item(), ck[i].item(), ck[i + 1].item()
    r = naive(qv[None, a:b], kv[None, c:d, 0], kv[None, c:d, 1])[0]
    assert torch.allclose(out[a:b].float(), r, atol=2e-2)
print("flash_attn ok")


# --- cudavoxelize vs a cell-by-cell port of voxel_kernel.cu
def kernel_ref(verts, faces, dim, threshold):
    vox = np.zeros(dim ** 3, bool)
    h = 0.5 / (dim - 1)
    rng = int(threshold + 1)
    for f in faces:
        t = verts[f]
        lo = np.maximum(0, np.floor((t.min(0) + 0.5) * (dim - 1)).astype(int))
        hi = np.minimum(dim - 1, np.floor((t.max(0) + 0.5) * (dim - 1)).astype(int))
        lo, hi = np.maximum(0, lo - rng), np.minimum(dim - 1, hi + rng)
        e = [t[1] - t[0], t[2] - t[1], t[0] - t[2]]
        axes = [np.eye(3)[i] for i in range(3)] + [np.cross(e[0], e[1])]
        axes += [np.cross(ei, np.eye(3)[j]) for j in range(3) for ei in e]
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for kk in range(lo[2], hi[2] + 1):
                    c = np.array([i, j, kk]) / (dim - 1) - 0.5 + h
                    tv = t - c
                    ok = True
                    for a in axes:
                        if not a.any():
                            continue
                        p = tv @ a
                        r = h * np.abs(a).sum()
                        if p.min() > r or p.max() < -r:
                            ok = False
                            break
                    if ok:
                        vox[(i * dim + j) * dim + kk] = True
    return vox


rs = np.random.RandomState(1)
verts = rs.uniform(-0.45, 0.45, (40, 3)).astype(np.float32)
faces = rs.randint(0, 40, (25, 3)).astype(np.int32)
dim = 24
ref = kernel_ref(verts.astype(np.float64), faces, dim, 2.0)
vox = torch.zeros(dim ** 3, dtype=torch.bool, device=dev)
cudavoxelize.voxelize(torch.tensor(verts, device=dev), torch.tensor(faces, device=dev), vox, len(faces), dim, 2.0)
mismatch = int((vox.cpu().numpy() != ref).sum())
assert mismatch <= 2, f"{mismatch} voxels differ (of {ref.sum()} set)"  # float32 vs float64 ties only
budget = cudavoxelize._CELL_BUDGET
cudavoxelize._CELL_BUDGET = 50  # force tiny batches and split boxes
vox2 = torch.zeros_like(vox)
cudavoxelize.voxelize(torch.tensor(verts, device=dev), torch.tensor(faces, device=dev), vox2, len(faces), dim, 2.0)
cudavoxelize._CELL_BUDGET = budget
assert torch.equal(vox, vox2)
print(f"cudavoxelize ok ({int(ref.sum())} voxels, {mismatch} float ties)")

# --- fillhole_cpp: a cube missing one quad must come back closed
import trimesh

cube = trimesh.creation.box()
f = torch.tensor(cube.faces[2:], dtype=torch.int32)  # drop one side (2 triangles)
e = torch.cat((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
key = e.amin(1).long() * 8 + e.amax(1).long()
uniq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
boundary = e[cnt[inv] == 1][:, [1, 0]].contiguous()
unique_edges = torch.stack((uniq // 8, uniq % 8), 1).int().contiguous()
filled = fillhole_cpp.fill_hole_cuda1(torch.tensor(cube.vertices, dtype=torch.float32), f, boundary, unique_edges)
closed = trimesh.Trimesh(cube.vertices, np.concatenate((f.numpy(), filled.numpy())), process=False)
assert filled.shape == (2, 3) and closed.is_watertight and closed.is_winding_consistent, filled
# max_edge_length: the hole's sides are 1 and its only diagonals are sqrt(2).
args = (torch.tensor(cube.vertices, dtype=torch.float32), f, boundary, unique_edges)
assert torch.equal(fillhole_cpp.fill_hole_cuda1(*args, max_edge_length=1.5), filled)
assert fillhole_cpp.fill_hole_cuda1(*args, max_edge_length=1.2).shape == (0, 3)  # diagonal too long: drop loop
assert fillhole_cpp.fill_hole_cuda1(*args, max_edge_length=0.5).shape == (0, 3)  # side too long
print("fillhole_cpp ok")
print("ALL OK")
