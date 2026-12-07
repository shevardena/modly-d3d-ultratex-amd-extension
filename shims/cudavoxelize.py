"""Pure-PyTorch port of Direct3D-V3's third_party/voxelization CUDA kernel.

Marks every grid cube a triangle intersects (13-axis separating-axis test), like
voxel_kernel.cu; it scans each triangle's bounding box grown by 2 cells where the kernel grows
by int(threshold + 1), which only adds cubes the box-axis tests reject.
The tested cube spans [i/(DIM-1) - 0.5, +1/(DIM-1)] on each axis, as in the kernel.
"""
import torch

_CELL_BUDGET = 1 << 22  # candidate (triangle, cube) pairs per batch


def _axes(tri):
    """13 SAT axes per triangle: 3 box axes, the normal, 9 edge x box-axis products. [n,13,3]"""
    n = tri.shape[0]
    e = torch.stack((tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]), 1)  # [n,3,3]
    z = torch.zeros_like(e[:, :, 0])
    box = torch.eye(3, device=tri.device, dtype=tri.dtype).expand(n, 3, 3)
    normal = torch.linalg.cross(e[:, 0], e[:, 1]).unsqueeze(1)
    ex = torch.stack((z, -e[:, :, 2], e[:, :, 1]), -1)   # e x (1,0,0)
    ey = torch.stack((e[:, :, 2], z, -e[:, :, 0]), -1)   # e x (0,1,0)
    ez = torch.stack((-e[:, :, 1], e[:, :, 0], z), -1)   # e x (0,0,1)
    return torch.cat((box, normal, ex, ey, ez), 1)


def voxelize(vertices, faces, voxel, num_triangles, dim, threshold=8.0):
    """In-place: voxel (bool, dim**3, flat i*dim*dim + j*dim + k) |= cubes hit by any triangle."""
    if num_triangles == 0:
        return
    tri = vertices[faces[:num_triangles].long()].float()  # [F,3,3]
    s = float(dim - 1)
    # The kernel scans the box grown by int(threshold + 1) cells, but the SAT box-axis tests
    # reject every cube beyond one cell of the triangle's bounds; 2 keeps a float margin.
    grow = min(int(threshold + 1), 2)
    lo = torch.floor((tri.amin(1) + 0.5) * s).long()
    hi = torch.floor((tri.amax(1) + 0.5) * s).long()
    lo = (lo - grow).clamp(0, dim - 1)
    hi = (hi + grow).clamp(0, dim - 1)
    hi = torch.maximum(hi, lo - 1)  # empty box when the triangle lies fully outside the grid
    ext = (hi - lo + 1).clamp_min(0)

    half = 0.5 / s
    axes_all = _axes(tri)                                            # [F,13,3]
    proj = torch.einsum("fvc,fac->fav", tri, axes_all)               # [F,13,3]
    pmin, pmax = proj.amin(-1), proj.amax(-1)
    radius = half * axes_all.abs().sum(-1)                           # [F,13]
    shift = half * axes_all.sum(-1)                                  # box center = min corner + half

    # Group triangles by exact box size: every box in a group has the same cell offsets, so a
    # batch tests exactly each triangle's own cells. (Growing batches triangle by triangle in
    # Python took ~20 s per call on the multi-million-face meshes between Direct3D stages.)
    keys, group = torch.unique(ext, dim=0, return_inverse=True)
    order = torch.argsort(group)
    for e, members in zip(keys.tolist(), torch.split(order, torch.bincount(group, minlength=len(keys)).tolist())):
        k = e[0] * e[1] * e[2]
        if k == 0:
            continue
        ii, jj, kk = torch.meshgrid(*(torch.arange(int(x), device=tri.device) for x in e), indexing="ij")
        offs_all = torch.stack((ii, jj, kk), -1).reshape(-1, 3)      # [K,3]
        per = max(1, _CELL_BUDGET // k)
        step = max(1, _CELL_BUDGET // min(per, len(members)))  # splits only one huge box
        for t in range(0, len(members), per):
            m = members[t:t + per]
            a, r, l = axes_all[m], radius[m, None, :], lo[m, None, :]
            for o in range(0, k, step):
                idx = l + offs_all[None, o:o + step]                       # [n,K,3]
                corner = idx.float() / s - 0.5                             # cube min corner
                center_proj = torch.einsum("nkc,nac->nka", corner, a) + shift[m, None, :]
                hit = ((pmin[m, None, :] - center_proj) <= r) & ((pmax[m, None, :] - center_proj) >= -r)
                sel = idx[hit.all(-1)]
                if len(sel):
                    voxel[(sel[:, 0] * dim + sel[:, 1]) * dim + sel[:, 2]] = True
