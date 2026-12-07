"""
Model side of UltraTex: FLUX.2 Klein base 9B with the UltraTex albedo LoRA, as one image per view.

The architecture is UltraTex's own FLUX.2 code (vendor/ultratex, unmodified). The weights
come from Comfy-Org/UltraTex:
- The DiT is the int8 "convrot" checkpoint: per-row int8 of W @ H, where H is a normalized
  256-wide block Hadamard. It loads into QLinear and stays int8 in VRAM, about 9.4 GB.
- The LoRAs follow ComfyUI's UltraTex graph: the distillation LoRA at 0.5 under the albedo
  LoRA at 1.0, merged once at load, then 4 Euler steps with no guidance pass.
- The empty-prompt embedding is precomputed, so no text encoder is loaded.
Sampling and token pruning follow UltraTex's inference (train_flux2.inference). The SLA
sparse kernel is Triton-only; its patched form has no weights, so dense attention
(PyTorch SDPA) stands in for it.
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

GROUP = 256


def hadamard(size: int = GROUP, device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalized regular Hadamard matrix (symmetric, so it is its own inverse)."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return (h / math.sqrt(size)).to(device=device, dtype=dtype)


def rotate(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """x @ blockdiag(H) over the last dimension."""
    shape = x.shape
    return (x.reshape(-1, shape[-1] // GROUP, GROUP) @ h).reshape(shape)


def quantize_rows(w: torch.Tensor):
    """Symmetric per-row int8, as comfy-kitchen's quantize_int8_rowwise."""
    scale = (w.abs().amax(dim=1, keepdim=True).float() / 127.0).clamp(min=1e-30)
    q = torch.round(w.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


class QLinear(nn.Module):
    """y = rotate(x) @ (q * s)^T: the int8 weight stays int8, the row scales apply to the output."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, h: torch.Tensor | None):
        super().__init__()
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale.reshape(1, -1).float(), persistent=False)
        self.register_buffer("h", h, persistent=False)
        self.in_features, self.out_features = q.shape[1], q.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.h is not None:
            x = rotate(x, self.h.to(x.dtype))
        y = F.linear(x, self.q.to(x.dtype))
        return (y.float() * self.scale).to(x.dtype)


def _set_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, module)


def lora_deltas(path: str, strength: float):
    """{module: (down [r,in], up [out,r], scale)} and {param: diff} from a PEFT or kohya LoRA."""
    from safetensors.torch import load_file

    sd = load_file(path)
    pairs, diffs = {}, {}
    for k, v in sd.items():
        if k.startswith("base_model.model.") and ".lora_A." in k:     # PEFT (UltraTex), alpha = rank
            mod = k[len("base_model.model."):].split(".lora_A.")[0]
            up = sd[k.replace(".lora_A.", ".lora_B.")]
            pairs[mod] = (v, up, strength)
        elif k.startswith("diffusion_model.") and k.endswith(".lora_down.weight"):  # kohya / ComfyUI
            mod = k[len("diffusion_model."):-len(".lora_down.weight")]
            up = sd[k.replace(".lora_down.", ".lora_up.")]
            alpha = sd.get(k.replace(".lora_down.weight", ".alpha"))
            rank = v.shape[0]
            pairs[mod] = (v, up, strength * (float(alpha) / rank if alpha is not None else 1.0))
        elif k.startswith("diffusion_model.") and k.endswith(".diff"):
            diffs[k[len("diffusion_model."):-len(".diff")]] = v * strength
        elif k.startswith("diffusion_model.") and k.endswith(".diff_b"):
            diffs[k[len("diffusion_model."):-len(".diff_b")] + ".bias"] = v * strength
    return pairs, diffs


def load_dit(dit_path: str, loras: list, device="cuda", log=print):
    """FLUX.2 Klein 9B from the int8 convrot checkpoint, with LoRAs (path, strength) merged."""
    from safetensors import safe_open
    from ultratex.backbones.flux2.model import Flux2, Klein9BParams

    pairs, diffs = {}, {}
    for path, strength in loras:
        p, d = lora_deltas(path, strength)
        for mod, item in p.items():
            pairs.setdefault(mod, []).append(item)
        for name, diff in d.items():
            diffs[name] = diffs[name] + diff if name in diffs else diff

    def delta(mod):
        out = None
        for down, up, scale in pairs.get(mod, []):
            d = (up.to(device, torch.float32) @ down.to(device, torch.float32)) * scale
            out = d if out is None else out + d
        return out

    with torch.device("meta"):
        model = Flux2(Klein9BParams())
    h = hadamard(device=device)
    h_bf16 = h.to(torch.bfloat16)
    merged = 0
    with safe_open(dit_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        quant = sorted(k[:-len(".comfy_quant")] for k in keys if k.endswith(".comfy_quant"))
        for name in quant:
            conf = json.loads(bytes(f.get_tensor(name + ".comfy_quant").tolist()).decode())
            if conf.get("format") != "int8_tensorwise" or int(conf.get("convrot_groupsize", GROUP)) != GROUP:
                raise RuntimeError(f"Unsupported quantization for {name}: {conf}")
            rotated = bool(conf.get("convrot", False))
            q = f.get_tensor(name + ".weight").to(device)
            s = f.get_tensor(name + ".weight_scale").to(device).float().reshape(-1, 1)
            d = delta(name)
            if d is not None:   # merge in the rotated basis, then re-quantize per row
                w = q.float() * s + (rotate(d, h) if rotated else d)
                q, s = quantize_rows(w)
                merged += 1
                del w, d
            _set_module(model, name, QLinear(q, s, h_bf16 if rotated else None))
        state = {}
        for k in keys:
            if k.endswith((".comfy_quant", ".weight_scale")) or ".comfy_attention." in k:
                continue
            mod = k[:-len(".weight")] if k.endswith(".weight") else None
            if mod in quant:
                continue
            t = f.get_tensor(k).to(device)
            if mod is not None and mod in pairs:
                t = (t.float() + delta(mod)).to(torch.bfloat16)
                merged += 1
            base = k.rsplit(".", 1)[0]
            if base in diffs and k.endswith((".scale", ".weight")):
                t = (t.float() + diffs[base].to(device, torch.float32)).to(torch.bfloat16)
            state[k] = t
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k.rsplit(".", 1)[0] not in quant]
    if missing or unexpected:
        raise RuntimeError(f"DiT load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
    wanted = set(pairs)
    log(f"DiT ready: {len(quant)} int8 layers, LoRA merged into {merged} of {len(wanted)} targets")
    return model.eval().requires_grad_(False)


def load_ae(path: str, device="cuda"):
    from safetensors.torch import load_file
    from ultratex.backbones.flux2.autoencoder import AutoEncoder, AutoEncoderParams

    with torch.device("meta"):
        ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(load_file(path, device=str(device)), strict=True, assign=True)
    return ae.eval().requires_grad_(False)


def _vae_attention():
    """The VAE's mid attention (16K tokens x 512 ch, fp32) through plain math SDPA.

    On ROCm the fused fp32 SDPA kernel returns NaN for it once the DiT has run in the same
    process (it is fine in a fresh one), which turned every decoded view into NaN. Math
    attention is exact and costs ~1 GiB more for 3 s; the DiT keeps the fused kernels.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.MATH])


def to_tensor(img: np.ndarray, device) -> torch.Tensor:
    """uint8 [H,W,3] -> [1,3,H,W] in [-1, 1]."""
    # np.array copies: arrays from PIL are read-only, which torch.from_numpy warns about.
    return torch.from_numpy(np.array(img)).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1.0


def token_mask(mask: np.ndarray, latent_size: int) -> np.ndarray:
    """UltraTex's foreground-token mask: bilinear shrink to the token grid, > 0, 2x2 dilation."""
    import cv2
    from PIL import Image

    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (latent_size, latent_size), Image.Resampling.BILINEAR)) > 0
    return cv2.dilate(small.astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1) > 0


def img_ids(h: int, w: int, t: int, device) -> torch.Tensor:
    """FLUX.2 4-axis position ids (t, h, w, l) of an h x w token grid."""
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    ids = torch.stack([torch.full_like(ys, t), ys, xs, torch.zeros_like(ys)], -1)
    return ids.reshape(1, -1, 4).to(device)


def comfy_flux2_sigmas(steps: int, shift: float = 2.02):
    """ComfyUI's 'simple' schedule for FLUX.2 (ModelSamplingFlux, shift 2.02)."""
    t = np.arange(1, 10001) / 10000.0
    table = math.exp(shift) / (math.exp(shift) + (1 / t - 1))
    stride = len(table) / steps
    return [float(table[-(1 + int(x * stride))]) for x in range(steps)] + [0.0]


def _grid_tiles(tiles, rows=2, cols=3):
    """Six [1,C,h,w] tensors in VIEW_GRID order -> one [1,C,2h,3w] grid."""
    from texturing import VIEW_GRID

    h, w = tiles[0].shape[-2:]
    grid = tiles[0].new_zeros(1, tiles[0].shape[1], rows * h, cols * w)
    for t, (r, c) in zip(tiles, VIEW_GRID):
        grid[..., r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return grid


@torch.no_grad()
def sample_views(model, ae, empty_ctx, normal_views, view_masks, reference, ref_mask,
                   steps=4, seed=1, device="cuda", on_step=None):
    """UltraTex albedo latents for six views (decode them with decode_views).

    normal_views: 6 uint8 [R,R,3] encoded normals on white; view_masks: 6 bool [R,R];
    reference: uint8 [R,R,3] on white; ref_mask: bool [R,R]. Returns the [1,128,2n,3n] grid.
    """
    from texturing import VIEW_GRID

    res = normal_views[0].shape[0]
    n = res // 16
    def enc(img):
        with _vae_attention():
            return ae.encode(to_tensor(img, device))
    normal_grid = _grid_tiles([enc(v) for v in normal_views])           # [1,128,2n,3n]
    ref_lat = enc(reference)                                            # [1,128,n,n]
    background = enc(np.zeros((res, res, 3), np.uint8))                 # black: the decoder's background
    bg_grid = background.repeat(1, 1, 2, 3)

    mask_grid = np.zeros((2 * n, 3 * n), bool)
    for m, (r, c) in zip(view_masks, VIEW_GRID):
        mask_grid[r * n:(r + 1) * n, c * n:(c + 1) * n] = token_mask(m, n)
    keep = torch.from_numpy(np.flatnonzero(mask_grid.reshape(-1))).to(device)
    keep_ref = torch.from_numpy(np.flatnonzero(token_mask(ref_mask, n).reshape(-1))).to(device)
    if not len(keep) or not len(keep_ref):
        raise RuntimeError("The views or the reference have no foreground tokens.")

    tokens = lambda lat: lat.flatten(2).transpose(1, 2)                 # [1,C,h,w] -> [1,hw,C]
    x_ids = img_ids(2 * n, 3 * n, 0, device)[:, keep]
    refs = torch.cat([tokens(normal_grid)[:, keep], tokens(ref_lat)[:, keep_ref]], 1).to(torch.bfloat16)
    ref_ids = torch.cat([img_ids(2 * n, 3 * n, 10, device)[:, keep], img_ids(n, n, 20, device)[:, keep_ref]], 1)
    ctx = empty_ctx.to(device, torch.bfloat16)
    l = ctx.shape[1]
    ctx_ids = torch.stack([torch.zeros(l), torch.zeros(l), torch.zeros(l), torch.arange(l)], -1)[None].long().to(device)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(1, len(keep), 128, generator=gen).to(device, torch.bfloat16)
    sigmas = comfy_flux2_sigmas(steps)
    for i, (s, s_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        t = torch.full((1,), s, device=device, dtype=torch.bfloat16)
        pred = model(x=torch.cat([x, refs], 1), x_ids=torch.cat([x_ids, ref_ids], 1), timesteps=t,
                     ctx=ctx, ctx_ids=ctx_ids, guidance=None)[:, :x.shape[1]]
        x = (x + (s_next - s) * pred).to(torch.bfloat16)
        if on_step:
            on_step(i + 1, steps)

    full = tokens(bg_grid).clone().to(torch.bfloat16)
    full[:, keep] = x
    return full.transpose(1, 2).reshape(1, 128, 2 * n, 3 * n).float()


@torch.no_grad()
def decode_views(ae, lat: torch.Tensor):
    """Decode the [1,128,2n,3n] latent grid tile by tile -> 6 float [R,R,3] in 0..1, view order."""
    from texturing import VIEW_GRID

    n = lat.shape[-1] // 3
    views = []
    for r, c in VIEW_GRID:
        with _vae_attention():
            tile = ae.decode(lat[..., r * n:(r + 1) * n, c * n:(c + 1) * n]).float()
        if not torch.isfinite(tile).all():
            raise RuntimeError("The VAE decoded NaN pixels; please report this with Modly's log.")
        tile = tile.clamp(-1, 1)
        views.append(((tile[0].permute(1, 2, 0) + 1) / 2).cpu().numpy())
    return views
