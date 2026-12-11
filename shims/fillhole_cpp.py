"""Python port of Direct3D-V3's third_party/fill_holes extension (fillhole.cpp + fillhole_kernel.cu).

fill_hole_cuda1 walks boundary edges into loops (same traversal as build_boundary_loops1)
and ear-clips each loop by smallest interior angle, penalising ears whose closing edge
already exists in the mesh (same scoring as ear_clipping_batch_kernel). With max_edge_length,
a loop is filled only if every side and every diagonal it uses fits the limit; a loop that
cannot be finished is dropped whole (Direct3D-V3 commit 9429fd8).
"""
import math

import numpy as np
import torch


def _boundary_loops(boundary_edges):
    edge_map, edge_stat = {}, {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = 0
        edge_stat[v1] = 0
    visited, loops = set(), []
    for start in sorted(edge_map):  # std::map iterates in key order
        if start in visited:
            continue
        loop, seen = [start], {start}
        visited.add(start)
        curr, prev, next_v = start, -1, -1
        while True:
            neighbors = edge_map.get(curr, [])
            if not neighbors:
                break
            if len(neighbors) == 1 or prev == -1:
                next_v = neighbors[0]
            else:
                next_v = neighbors[edge_stat.get(curr, 0) % 2]
            if next_v == -1 or next_v in seen:
                break
            loop.append(next_v)
            seen.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] = edge_stat.get(v, 0) + 1
                visited.add(v)
            loops.append(loop)
    return loops


def _ear_clip(loop, verts, edge_keys, max_edge_length):
    """Triangles for one loop, or [] if any edge it would need is longer than the limit."""
    idx = np.asarray(loop, dtype=np.int64)
    p = verts[idx]
    limit_sq = max_edge_length ** 2
    if ((p.astype(np.float64) - np.roll(p, -1, axis=0)) ** 2).sum(1).max() > limit_sq:  # kernel: double
        return []
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(0)
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    tris = []
    while len(idx) > 2:
        prev, nxt = np.roll(idx, 1), np.roll(idx, -1)
        v1 = verts[idx] - verts[prev]
        v2 = verts[nxt] - verts[idx]
        len1 = np.linalg.norm(v1, axis=1) + 1e-8
        len2 = np.linalg.norm(v2, axis=1) + 1e-8
        cos = np.clip(-(v1 * v2).sum(1) / (len1 * len2), -1.0, 1.0)
        theta = np.arccos(cos)
        reflex = np.cross(v1, v2) @ normal < 0
        theta = np.where(reflex, 2 * math.pi - theta, theta)
        keys = (np.minimum(prev, nxt) << 32) | np.maximum(prev, nxt)
        pos = np.searchsorted(edge_keys, keys).clip(max=len(edge_keys) - 1)
        theta = theta + 10.0 * (edge_keys[pos] == keys)
        # Only the new diagonal needs the limit; the loop's own sides were checked above.
        theta = np.where(((verts[prev].astype(np.float64) - verts[nxt]) ** 2).sum(1) > limit_sq, np.inf, theta)
        m = int(np.argmin(theta))  # first minimum, like the kernel's strict "<"
        if theta[m] == np.inf:
            return []  # the kernel drops a loop it cannot finish
        tris.append((prev[m], idx[m], nxt[m]))
        idx = np.delete(idx, m)
    return tris


def fill_hole_cuda1(vertices, faces, boundary_edges, unique_edges, max_edge_length=math.inf):
    if max_edge_length < 0:
        raise RuntimeError("max_edge_length must be nonnegative")
    loops = _boundary_loops(boundary_edges)
    if not loops:
        return torch.empty((0, 3), dtype=torch.int32)
    verts = vertices.detach().float().cpu().numpy()
    ue = unique_edges.cpu().numpy().astype(np.int64)
    edge_keys = np.sort((ue.min(1) << 32) | ue.max(1))
    tris = [t for loop in loops for t in _ear_clip(loop, verts, edge_keys, max_edge_length)]
    return torch.tensor(tris, dtype=torch.int32).reshape(-1, 3)
