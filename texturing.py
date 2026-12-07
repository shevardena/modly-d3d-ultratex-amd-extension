"""
Mesh side of UltraTex: UVs, the six canonical normal views, the reference fit, and the bake.

Conventions follow the UltraTex training renders (G-buffer TexVerse) and ComfyUI's tested
UltraTex graph:
- The mesh is centred on its bounding box and scaled so its bounding sphere has diameter 1.
- Six perspective cameras sit 1.67 from the centre with a 35.5 degree field of view
  (TexVerse intrinsics: fx = 6400 px at 4096 px). The order is front, side (-X), back,
  side (+X), top, bottom, in glTF Y-up axes with the front facing +Z.
- World normals are encoded as (x, -y, z) * 0.5 + 0.5: UltraTex was trained with the up
  axis negated.
Rasterization uses OpenGL through moderngl, so it runs on any GPU driver without CUDA.
"""
import math

import numpy as np

VIEW_DIST = 1.67
VIEW_FOV = 2.0 * math.atan(2048.0 / 6400.0)
# (eye, up) per view, and where each view sits in the 2 x 3 latent grid (row, col).
VIEWS = [
    ((0, 0, 1), (0, 1, 0)),    # 0 front
    ((-1, 0, 0), (0, 1, 0)),   # 1 side, camera on -X
    ((0, 0, -1), (0, 1, 0)),   # 2 back
    ((1, 0, 0), (0, 1, 0)),    # 3 side, camera on +X
    ((0, 1, 0), (0, 0, -1)),   # 4 top, image top towards the back
    ((0, -1, 0), (0, 0, -1)),  # 5 bottom, image top towards the back
]
VIEW_GRID = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (1, 2)]


def camera(view: int):
    """Eye position and orthonormal (right, up, forward) of one canonical view."""
    eye_dir, up = (np.asarray(v, np.float64) for v in VIEWS[view])
    eye = eye_dir * VIEW_DIST
    f = -eye_dir
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return eye, r, u, f


def _view_matrices(view: int, near=0.05, far=10.0):
    eye, r, u, f = camera(view)
    view_m = np.eye(4)
    view_m[0, :3], view_m[1, :3], view_m[2, :3] = r, u, -f
    view_m[:3, 3] = -view_m[:3, :3] @ eye
    t = 1.0 / math.tan(VIEW_FOV / 2)
    proj = np.zeros((4, 4))
    proj[0, 0] = proj[1, 1] = t
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = 2 * far * near / (near - far)
    proj[3, 2] = -1.0
    return proj @ view_m, view_m


def normalize_mesh(vertices: np.ndarray):
    """Centre and scale so the bounding sphere about the box centre has diameter 1."""
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    scale = 1.0 / max(2.0 * float(np.linalg.norm(vertices - center, axis=1).max()), 1e-9)
    return (vertices - center) * scale


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vertex normals that ignore face winding.

    Generated meshes (TRELLIS.2 among them) mix face orientations, so averaging signed face
    normals cancels into noise. Each vertex instead takes the principal axis of its
    area-weighted face planes; its sign follows the signed average where there is one, and
    the renderer turns every normal towards the camera anyway.
    """
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # length = 2 * area
    area = np.linalg.norm(fn, axis=1, keepdims=True)
    outer = (fn[:, :, None] * fn[:, None, :] / np.maximum(area, 1e-20)[:, :, None]).reshape(-1, 9)
    idx = f.reshape(-1)
    m = np.stack([np.bincount(idx, np.repeat(outer[:, k], 3), len(v)) for k in range(9)], 1)
    signed = np.stack([np.bincount(idx, np.repeat(fn[:, k], 3), len(v)) for k in range(3)], 1)
    n = np.linalg.eigh(m.reshape(-1, 3, 3))[1][:, :, 2]
    n *= np.where((n * signed).sum(1, keepdims=True) < 0, -1.0, 1.0)
    return n.astype(np.float32)


def prepare_uvs(mesh, max_faces: int, texture_size: int, log=print):
    """Return (vertices, faces, normals, uvs) ready to bake.

    Existing UVs are reused when the mesh is small enough to keep as is; otherwise the mesh
    is simplified to max_faces (0 keeps every face) and unwrapped with xatlas.
    """
    import trimesh

    uv = getattr(mesh.visual, "uv", None)
    if uv is not None and len(uv) == len(mesh.vertices) and (max_faces <= 0 or len(mesh.faces) <= max_faces):
        log(f"Reusing the mesh's UVs ({len(mesh.faces):,} faces)")
        return (np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64),
                vertex_normals(mesh.vertices, mesh.faces), np.asarray(uv, np.float32))

    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if max_faces > 0 and len(f) > max_faces:
        import pyfqmr

        log(f"Simplifying {len(f):,} -> {max_faces:,} faces for UV unwrapping")
        s = pyfqmr.Simplify()
        s.setMesh(v, f)
        s.simplify_mesh(target_count=max_faces, aggressiveness=5, preserve_border=True, verbose=False)
        v, f, _ = s.getMesh()
    normals = vertex_normals(v, f)

    import xatlas

    log(f"Unwrapping UVs with xatlas ({len(f):,} faces)…")
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = int(texture_size)
    pack.padding = 4
    atlas.generate(xatlas.ChartOptions(), pack)
    vmap, faces, uvs = atlas[0]
    return (v[vmap].astype(np.float32), faces.astype(np.int64), normals[vmap], uvs.astype(np.float32))


class Rasterizer:
    """Headless OpenGL 3.3 rasterizer for the canonical views and the UV-space bake."""

    _VS_VIEW = """
    #version 330
    uniform mat4 mvp; uniform mat4 mv;
    in vec3 in_pos; in vec3 in_nrm;
    out vec3 v_nrm; out vec3 v_pos; out float v_depth;
    void main() {
        v_nrm = in_nrm; v_pos = in_pos;
        v_depth = -(mv * vec4(in_pos, 1.0)).z;
        gl_Position = mvp * vec4(in_pos, 1.0);
    }"""
    _FS_VIEW = """
    #version 330
    uniform vec3 eye;
    in vec3 v_nrm; in vec3 v_pos; in float v_depth;
    layout(location = 0) out vec4 o_nrm;
    layout(location = 1) out vec4 o_depth;
    void main() {
        vec3 n = normalize(v_nrm);
        if (dot(n, eye - v_pos) < 0.0) n = -n;  // winding-agnostic: a visible surface faces the camera
        o_nrm = vec4(n, 1.0); o_depth = vec4(v_depth);
    }"""
    _VS_UV = """
    #version 330
    in vec2 in_uv; in vec3 in_pos; in vec3 in_nrm;
    out vec3 v_pos; out vec3 v_nrm;
    void main() { v_pos = in_pos; v_nrm = in_nrm; gl_Position = vec4(in_uv * 2.0 - 1.0, 0.0, 1.0); }"""
    _FS_UV = """
    #version 330
    in vec3 v_pos; in vec3 v_nrm;
    layout(location = 0) out vec4 o_pos;
    layout(location = 1) out vec4 o_nrm;
    void main() { o_pos = vec4(v_pos, 1.0); o_nrm = vec4(normalize(v_nrm), 1.0); }"""

    def __init__(self, vertices, faces, normals, uvs=None):
        import moderngl

        self.ctx = moderngl.create_standalone_context(require=330)
        ctx = self.ctx
        self.ibo = ctx.buffer(np.ascontiguousarray(faces, np.uint32).tobytes())
        self.pos = ctx.buffer(np.ascontiguousarray(vertices, np.float32).tobytes())
        self.nrm = ctx.buffer(np.ascontiguousarray(normals, np.float32).tobytes())
        self.p_view = ctx.program(vertex_shader=self._VS_VIEW, fragment_shader=self._FS_VIEW)
        self.vao_view = ctx.vertex_array(
            self.p_view, [(self.pos, "3f", "in_pos"), (self.nrm, "3f", "in_nrm")], self.ibo)
        if uvs is not None:
            self.uv = ctx.buffer(np.ascontiguousarray(uvs, np.float32).tobytes())
            self.p_uv = ctx.program(vertex_shader=self._VS_UV, fragment_shader=self._FS_UV)
            self.vao_uv = ctx.vertex_array(
                self.p_uv, [(self.uv, "2f", "in_uv"), (self.pos, "3f", "in_pos"), (self.nrm, "3f", "in_nrm")],
                self.ibo)

    def _targets(self, size, depth_test):
        ctx = self.ctx
        a = ctx.texture((size, size), 4, dtype="f4")
        b = ctx.texture((size, size), 4, dtype="f4")
        depth = ctx.depth_renderbuffer((size, size)) if depth_test else None
        fbo = ctx.framebuffer(color_attachments=[a, b], depth_attachment=depth)
        return fbo, a, b

    @staticmethod
    def _read(tex, size):
        # GL rows run bottom-up; images run top-down.
        return np.frombuffer(tex.read(), np.float32).reshape(size, size, 4)[::-1].copy()

    def render_view(self, view: int, size: int):
        """World normals [H,W,3], foreground mask [H,W] and view-space depth [H,W] of one view."""
        mvp, mv = _view_matrices(view)
        fbo, a, b = self._targets(size, True)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.p_view["mvp"].write(mvp.T.astype("f4").tobytes())
        self.p_view["mv"].write(mv.T.astype("f4").tobytes())
        self.p_view["eye"].value = tuple(float(x) for x in camera(view)[0])
        self.vao_view.render()
        n, d = self._read(a, size), self._read(b, size)
        for o in (fbo, a, b):
            o.release()
        return n[..., :3], n[..., 3] > 0.5, d[..., 0]

    def render_uv(self, size: int):
        """World position [T,T,3], normal [T,T,3] and coverage [T,T] of every texel."""
        fbo, a, b = self._targets(size, False)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.disable(self.ctx.DEPTH_TEST)
        # Conservative coverage: triangles under a texel hold no texel centre, so draw vertices
        # and edges first (filled triangles then overwrite them); else they borrow another chart's colour.
        self.vao_uv.render(self.ctx.POINTS)
        self.ctx.wireframe = True
        self.vao_uv.render()
        self.ctx.wireframe = False
        self.vao_uv.render()
        p, n = self._read(a, size), self._read(b, size)
        for o in (fbo, a, b):
            o.release()
        return p[..., :3], n[..., :3], p[..., 3] > 0.5

    def release(self):
        self.ctx.release()


def encode_normals(normals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World normals -> UltraTex's RGB encoding on white, uint8 [H,W,3]."""
    enc = normals * np.array([0.5, -0.5, 0.5], np.float32) + 0.5
    enc = np.where(mask[..., None], np.clip(enc, 0, 1), 1.0)
    return (enc * 255 + 0.5).astype(np.uint8)


def fit_reference(rgba: np.ndarray, front_mask: np.ndarray):
    """Place the reference cut-out over the front view's silhouette.

    UltraTex reads the reference with the front tile's positions, so the object is scaled
    (aspect kept) and centred into the front mask's bounding box. Returns RGB on white
    uint8 [H,W,3] and the mask [H,W] bool, at the front view's size.
    """
    from PIL import Image

    size = front_mask.shape[0]
    alpha = rgba[..., 3] > 127
    if not alpha.any():
        raise ValueError("The reference image has no foreground after background removal.")
    ys, xs = np.nonzero(alpha)
    crop = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    fy, fx = np.nonzero(front_mask)
    if len(fy):
        y0, y1, x0, x1 = fy.min(), fy.max() + 1, fx.min(), fx.max() + 1
    else:
        y0, y1, x0, x1 = size // 8, size * 7 // 8, size // 8, size * 7 // 8
    k = min((x1 - x0) / crop.shape[1], (y1 - y0) / crop.shape[0])
    w, h = max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))
    img = Image.fromarray(crop).resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(img, ((x0 + x1 - w) // 2, (y0 + y1 - h) // 2))
    out = np.asarray(canvas)
    a = out[..., 3:4] / 255.0
    rgb = (out[..., :3] * a + 255 * (1 - a) + 0.5).astype(np.uint8)
    return rgb, out[..., 3] > 0


_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def match_reference_colors(colors, masks, ref_rgb, ref_mask, strength=1.0):
    """Pull the generated views' colours toward the input image.

    The albedo LoRA strips the lighting, which also leaves colours brighter and more saturated
    than the input. Compare the front view with the fitted reference in YCbCr: shift luma by
    its mean only (the removed shading stays out), match chroma mean and spread (colour cast,
    saturation), and apply the one transform to every view so they stay consistent.
    """
    sel = masks[0] & ref_mask
    if strength <= 0 or sel.sum() < 1000:
        return colors
    gen = colors[0][sel] @ _YCC.T
    ref = (ref_rgb[sel] / 255.0) @ _YCC.T
    g_mean, r_mean = gen.mean(0), ref.mean(0)
    scale = np.ones(3)
    scale[1:] = ref[:, 1:].std(0) / np.maximum(gen[:, 1:].std(0), 1e-6)
    scale = 1 + strength * (scale - 1)
    target = g_mean + strength * (r_mean - g_mean)
    back = np.linalg.inv(_YCC).T
    return [np.clip(((c @ _YCC.T - g_mean) * scale + target) @ back, 0, 1).astype(c.dtype) for c in colors]


def bake(rast: Rasterizer, views, size: int, device="cuda", sharpness=4.0, log=print):
    """Project the generated views onto the UV atlas.

    views: list of (color float [H,W,3] in 0..1, mask [H,W], depth [H,W]) in view order.
    Each texel blends the views that see it, weighted by cos(normal, view)^sharpness;
    texels no view sees take the colour of the nearest seen surface point, and the atlas
    is padded outwards so mip-mapping and bilinear filtering never reach the background.
    """
    import torch
    import torch.nn.functional as F
    from scipy import ndimage
    from scipy.spatial import cKDTree

    pos, nrm, cov = rast.render_uv(size)
    idx = np.flatnonzero(cov)
    if not len(idx):
        raise RuntimeError("The mesh's UVs cover no texels.")
    P = torch.from_numpy(pos.reshape(-1, 3)[idx]).to(device)
    N = F.normalize(torch.from_numpy(nrm.reshape(-1, 3)[idx]).to(device), dim=1)
    acc = torch.zeros(len(idx), 3, device=device)
    wsum = torch.zeros(len(idx), device=device)
    tan = math.tan(VIEW_FOV / 2)
    for i, (color, mask, depth) in enumerate(views):
        eye, r, u, f = (torch.tensor(x, dtype=torch.float32, device=device) for x in camera(i))
        res = mask.shape[0]
        # Keep away from silhouettes, where the generated view blends into the white background.
        inner = ndimage.binary_erosion(mask, iterations=max(1, res // 512))
        d = P - eye
        z = d @ f
        grid = torch.stack([(d @ r) / (z * tan), -(d @ u) / (z * tan)], 1)[None, None]
        tex = torch.from_numpy(np.concatenate(
            [color, inner[..., None], depth[..., None]], 2).astype(np.float32)).to(device)
        tex = tex.permute(2, 0, 1)[None]
        rgb = F.grid_sample(tex[:, :3], grid, mode="bilinear", align_corners=False)[0, :, 0].T
        vis = F.grid_sample(tex[:, 3:4], grid, mode="nearest", align_corners=False)[0, 0, 0]
        zbuf = F.grid_sample(tex[:, 4:5], grid, mode="nearest", align_corners=False)[0, 0, 0]
        cos = (N * F.normalize(eye - P, dim=1)).sum(1).abs()  # normals carry no reliable sign
        seen = (vis > 0.5) & (z <= zbuf + 4e-3) & (grid[0, 0].abs() <= 1).all(1)
        w = torch.where(seen, cos.pow(sharpness), torch.zeros_like(cos))
        acc += rgb * w[:, None]
        wsum += w
    seen = (wsum > 1e-6).cpu().numpy()
    colors = (acc / wsum.clamp(min=1e-6)[:, None]).cpu().numpy()
    if not seen.any():
        raise RuntimeError("No view saw the mesh: check that it is not empty.")
    if not seen.all():
        log(f"Filling {int((~seen).sum()):,} texels no view saw")
        src = pos.reshape(-1, 3)[idx]
        pick = np.flatnonzero(seen)
        if len(pick) > 2_000_000:
            pick = np.random.default_rng(0).choice(pick, 2_000_000, replace=False)
        _, near = cKDTree(src[pick]).query(src[~seen], workers=-1)
        colors[~seen] = colors[pick[near]]
    out = np.zeros((size * size, 3), np.float32)
    out[idx] = colors
    out = out.reshape(size, size, 3)
    # Pad charts outwards with their nearest texel.
    _, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
    out = out[iy, ix]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
