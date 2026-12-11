"""
Direct3D-V3 + UltraTex for Modly: three nodes that each return a GLB.

- generate  image -> VecShape coarse mesh -> Direct3D-V3 cascade -> high-detail geometry.
- refine    image + mesh: Direct3D-V3 re-generates a coarse mesh (e.g. TRELLIS.2 with texture
            off) as high-detail geometry.
- texture   image + mesh: UltraTex paints the reference onto the mesh: six normal views ->
            FLUX.2 Klein 9B + UltraTex LoRA -> six albedo views -> baked onto UVs -> PBR GLB.

Workflows: Image -> Generate Mesh -> Texture Mesh, or Image -> TRELLIS.2 (texture off) ->
Refine Mesh -> Texture Mesh. Generate and Refine share the Direct3D-V3 weights through the
manifest's weight groups, so they download once. Each node loads its models per run and frees
them afterwards, so a chain fits in 20 GB.
"""
import gc
import io
import json
import os
import random
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from services.generators.base import BaseGenerator, GenerationCancelled, smooth_progress

EXT_DIR = Path(__file__).resolve().parent
# Grow GPU memory in place instead of caching fixed blocks: UltraTex's sampling otherwise
# reserves ~21 GB for 14 GB of tensors and spills into shared RAM (minutes slower). Must be
# set before torch first touches the GPU; ROCm builds read the HIP name.
for _var in ("PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    os.environ.setdefault(_var, "expandable_segments:True")
for _p in (EXT_DIR, EXT_DIR / "shims", EXT_DIR / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MANIFEST = json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))
STAGES = (512, 1024, 1536)
# Texture's own download (manifest model_sources), relative to its model dir.
UTX_FILES = {
    "dit": "ultratex/diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors",
    "distill": "ultratex/loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors",
    "albedo": "ultratex/loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
    "ctx": "ultratex/embeddings/flux-2-klein-9b_empty_prompt.safetensors",
    "vae": "ultratex/vae/ultratex_flux2_vae_fp32.safetensors",
}
# ComfyUI's UltraTex graph: distillation LoRA 0.5 under the albedo LoRA 1.0.
LORA_STRENGTHS = {"distill": 0.5, "albedo": 1.0}


def _redirect_birefnet(local_dir: Path) -> None:
    """Upstream loads "ZhengPeng7/BiRefNet" by Hub id; serve it from the local copy."""
    import transformers

    cls = transformers.AutoModelForImageSegmentation
    if getattr(cls, "_modly_birefnet", None) == str(local_dir):
        return
    original = getattr(cls, "_modly_original_from_pretrained", cls.from_pretrained)

    def from_pretrained(name, *args, **kwargs):
        if name == "ZhengPeng7/BiRefNet":
            name = str(local_dir)
            kwargs.pop("revision", None)
        return original(name, *args, **kwargs)

    cls._modly_original_from_pretrained = original
    cls.from_pretrained = from_pretrained
    cls._modly_birefnet = str(local_dir)


def _alias_dinov3_rope() -> None:
    """Upstream calls DINOv3ViTModel.rope_embeddings; transformers 5.x renamed it rotary_emb."""
    from transformers import DINOv3ViTModel

    if not isinstance(getattr(DINOv3ViTModel, "rope_embeddings", None), property):
        # Older transformers keep it as a submodule in _modules; newer ones only have rotary_emb.
        DINOv3ViTModel.rope_embeddings = property(
            lambda self: self._modules["rope_embeddings"] if "rope_embeddings" in self._modules else self.rotary_emb)


def _stream_vecshape_dit() -> None:
    """VecShape reads its 15 GB fp32 DiT and casts Linear layers to fp16 afterwards; the fp32
    tensors it keeps (norms) pin the whole mapped file, ~13 GB of RAM for the run. Cast while
    reading and copy what stays fp32: same weights, only the 7 GB fp16 model stays resident."""
    import torch
    import vecshape.pipeline as vp
    from safetensors import safe_open

    if getattr(vp.load_model, "_modly_stream", False):
        return
    upstream = vp.load_model

    def load_model(model_type, config, path):
        if model_type is not vp.VecSetDiT:
            return upstream(model_type, config, path)
        with torch.device("meta"):
            model = model_type(**config)
        half = {f"{n}.{k}" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
                for k, _ in m.named_parameters(recurse=False)}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            state = {k: f.get_tensor(k).half() if k in half else f.get_tensor(k).clone() for k in f.keys()}
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    load_model._modly_stream = True
    vp.load_model = load_model


def _free_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _num(params: dict, key: str, default, cast=int):
    try:
        return cast(float(params.get(key, default)))
    except (TypeError, ValueError):
        return default


def _choice(params: dict, key: str, default: int, allowed) -> int:
    v = _num(params, key, default)
    return v if v in allowed else default


def input_mesh_path(params: dict) -> Path:
    """The upstream node's mesh: Modly sends it relative to its workspace folder."""
    rel = params.get("mesh_path")
    if not rel:
        raise ValueError("This node needs a mesh: connect a mesh output (e.g. TRELLIS.2) to its mesh input.")
    path = Path(rel)
    if not path.is_absolute():
        path = Path(os.environ.get("WORKSPACE_DIR", Path.home() / ".modly" / "workspace")) / rel
    if not path.exists():
        raise FileNotFoundError(f"Input mesh not found: {rel}")
    return path


def load_mesh(path: Path):
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"{path.name} contains no triangles.")
    return mesh


class D3DUltraTexGenerator(BaseGenerator):
    MODEL_ID = "d3d-ultratex"
    DISPLAY_NAME = "Direct3D-V3 + UltraTex"
    VRAM_GB = 16

    @property
    def node(self) -> str:
        return self.model_dir.name

    def group_dir(self, group_id: str) -> Path:
        """A shared weight group's folder: Modly passes it in; standalone runs derive it."""
        return Path(self.shared_model_dirs.get(group_id) or self.model_dir.parent / "_shared" / group_id)

    def _sources(self) -> list:
        """(folder, checks) for every weight source this node reads: its own and its groups'."""
        node = next(n for n in MANIFEST["nodes"] if n["id"] == self.node)
        groups = {g["id"]: g for g in MANIFEST.get("weight_groups", [])}
        out = [(self.model_dir / s["destination"], s["checks"]) for s in node.get("model_sources", [])]
        for gid in node.get("weight_groups", []):
            out += [(self.group_dir(gid) / s["destination"], s["checks"]) for s in groups[gid]["model_sources"]]
        return out

    def _missing(self) -> list:
        return [str(d / c) for d, checks in self._sources() for c in checks if not (d / c).is_file()]

    def is_downloaded(self) -> bool:
        return not self._missing()

    def load(self) -> None:
        # Models load per run and are freed afterwards (see generate).
        for pkg in ("direct3d", "vecshape", "ultratex"):
            if not (EXT_DIR / "vendor" / pkg / "__init__.py").exists():
                raise RuntimeError(f"vendor/{pkg} missing. Reinstall the extension so setup.py fetches it.")
        self._model = True

    def unload(self) -> None:
        super().unload()
        # gc + empty_cache leave GBs of RAM and VRAM with the allocator and the ROCm runtime;
        # exiting returns all of it. The timer lets the runner send "unloaded" first, and Modly
        # starts a fresh worker on the next load (ExtensionProcess._ensure_started).
        threading.Timer(1.0, os._exit, args=(0,)).start()

    def generate(
        self,
        image_bytes: bytes,
        params: dict,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("This node needs a GPU visible to PyTorch (ROCm or CUDA).")
        missing = self._missing()
        if missing:
            raise RuntimeError(
                "This node's weights are incomplete. Download them from Modly's Extensions -> model "
                "view first. Missing:\n" + "\n".join(missing))
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        try:
            run = {"generate": self._generate, "refine": self._refine, "texture": self._texture}[self.node]
            return run(image_bytes, params, progress_cb, cancel_event)
        finally:
            _free_vram()

    # ---- Direct3D-V3 (shared by Generate and Refine) -------------------------------------
    def _direct3d(self, image, coarse, params, progress_cb, cancel_event, lo: int):
        """Direct3D-V3 cascade on a coarse mesh; reports progress from lo to 94."""
        weights = self.group_dir("direct3d")
        _alias_dinov3_rope()
        resolution = _choice(params, "resolution", 1024, STAGES)
        stages = tuple(r for r in STAGES if r <= resolution)
        seed = _num(params, "seed", 2026)
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)
        target_faces = _num(params, "target_faces", 4_000_000)
        target_faces = max(10_000, target_faces) if target_faces > 0 else None

        self._report(progress_cb, lo, "Loading Direct3D-V3…")
        from direct3d import Direct3DV3Pipeline

        pipe = Direct3DV3Pipeline(
            # torch_dtype=None: the model index picks it (bfloat16 for 1.1).
            weights / "direct3d-1.1", image_encoder=str(weights / "dinov3"), torch_dtype=None,
            revision=None, local_files_only=True, stages=stages,
        ).to("cuda")

        def on_step(stage, done, total):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            k = stages.index(stage)
            self._report(progress_cb, lo + 2 + int((92 - lo) * (k + done / max(1, total)) / len(stages)),
                         f"Direct3D-V3 {stage}³: step {done}/{total}")

        try:
            return pipe(
                image, coarse, resolution=resolution, seed=seed,
                num_inference_steps=_num(params, "steps", 15),
                guidance_scale=_num(params, "guidance", 4.0, float),
                max_tokens=_num(params, "max_tokens", 180_000),
                target_faces=target_faces,
                on_sampling_step=on_step,
            )
        finally:
            del pipe

    def _export(self, mesh, progress_cb, suffix: str) -> Path:
        self._report(progress_cb, 96, "Exporting GLB…")
        path = self.outputs_dir / f"{int(time.time())}_{uuid.uuid4().hex[:8]}{suffix}.glb"
        mesh.export(path)
        self._report(progress_cb, 100, "Done")
        return path

    def _open_image(self, image_bytes: bytes):
        from PIL import Image

        _redirect_birefnet(self.group_dir("birefnet"))
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        return image

    # ---- Generate Mesh (VecShape -> Direct3D-V3) -----------------------------------------
    def _generate(self, image_bytes, params, progress_cb, cancel_event) -> Path:
        import trimesh

        image = self._open_image(image_bytes)
        seed = _num(params, "seed", 2026)
        if seed < 0:  # one seed for both stages, as in the original extension
            params = dict(params, seed=random.randint(0, 2**31 - 1))
            seed = params["seed"]

        self._report(progress_cb, 3, "Loading VecShape…")
        from vecshape import VecShapePipeline

        _stream_vecshape_dit()
        vecshape = VecShapePipeline.from_pretrained(self.model_dir / "vecshape", local_files_only=True).to("cuda")
        vecshape.vision["model"] = str(self.model_dir / "dinov2")
        vecshape.vision.pop("revision", None)
        self._check_cancelled(cancel_event)
        stop = threading.Event()
        if progress_cb:
            threading.Thread(target=smooth_progress, daemon=True,
                             args=(progress_cb, 8, 30, "VecShape: coarse mesh…", stop)).start()
        try:
            shape = vecshape(image, seed=seed, num_inference_steps=_num(params, "vecshape_steps", 50))
        finally:
            stop.set()
        coarse = trimesh.Trimesh(shape.vertices, shape.faces, process=False)
        del vecshape, shape
        _free_vram()
        self._check_cancelled(cancel_event)
        return self._export(self._direct3d(image, coarse, params, progress_cb, cancel_event, 31), progress_cb, "")

    # ---- Refine Mesh (Direct3D-V3 on an input mesh) --------------------------------------
    def _refine(self, image_bytes, params, progress_cb, cancel_event) -> Path:
        self._report(progress_cb, 3, "Loading input mesh…")
        coarse = load_mesh(input_mesh_path(params))
        image = self._open_image(image_bytes)
        return self._export(self._direct3d(image, coarse, params, progress_cb, cancel_event, 8),
                            progress_cb, "_refined")

    # ---- Texture Mesh (UltraTex) ---------------------------------------------------------
    def _texture(self, image_bytes, params, progress_cb, cancel_event) -> Path:
        import numpy as np
        import torch
        import trimesh
        from PIL import Image
        from safetensors.torch import load_file

        import texturing as tx
        import ultratex_model as um

        res = _choice(params, "view_resolution", 1024, (768, 1024, 1536))
        tex_size = _choice(params, "texture_size", 2048, (1024, 2048, 4096))
        steps = max(1, min(50, _num(params, "steps", 4)))
        max_faces = max(0, _num(params, "max_faces", 100_000))
        seed = _num(params, "seed", 1)
        color_match = max(0.0, min(1.0, _num(params, "color_match", 1.0, float)))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)
        log = lambda msg: print(f"[{self.MODEL_ID}] {msg}", file=sys.stderr, flush=True)
        check = lambda: self._check_cancelled(cancel_event)
        stem = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"

        self._report(progress_cb, 2, "Preparing mesh and UVs…")
        mesh = load_mesh(input_mesh_path(params))
        verts, faces, normals, uvs = tx.prepare_uvs(mesh, max_faces, tex_size, log)
        check()

        self._report(progress_cb, 12, "Rendering normal views…")
        rast = tx.Rasterizer(tx.normalize_mesh(verts), faces, normals, uvs)
        try:
            renders = [rast.render_view(i, res) for i in range(6)]
            normal_views = [tx.encode_normals(n, m) for n, m, _ in renders]

            self._report(progress_cb, 15, "Preparing reference image…")
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            rgba = image.convert("RGBA")
            if image.mode not in ("RGBA", "LA", "PA") or np.asarray(rgba)[..., 3].min() == 255:
                _redirect_birefnet(self.group_dir("birefnet"))
                from direct3d.utils.image import BackgroundRemover

                remover = BackgroundRemover(local_files_only=True)
                rgba = remover(image, "cuda")
                del remover
                _free_vram()
            ref_rgb, ref_mask = tx.fit_reference(np.asarray(rgba.convert("RGBA")), renders[0][1])
            check()

            self._report(progress_cb, 20, "Loading UltraTex (FLUX.2 Klein 9B, int8)…")
            stop = threading.Event()
            if progress_cb:
                threading.Thread(target=smooth_progress, daemon=True,
                                 args=(progress_cb, 20, 40, "Loading UltraTex…", stop)).start()
            try:
                ae = um.load_ae(str(self.model_dir / UTX_FILES["vae"]))
                ctx = load_file(str(self.model_dir / UTX_FILES["ctx"]))["conditioning"]
                dit = um.load_dit(str(self.model_dir / UTX_FILES["dit"]),
                                  [(str(self.model_dir / UTX_FILES[k]), s) for k, s in LORA_STRENGTHS.items()],
                                  log=log)
            finally:
                stop.set()
            _free_vram()  # drop the LoRA merge's fp32 scratch blocks before sampling
            check()

            def on_step(done, total):
                check()
                self._report(progress_cb, 40 + int(40 * done / total), f"UltraTex: step {done}/{total}")

            self._report(progress_cb, 40, f"UltraTex: step 0/{steps}")
            lat = um.sample_views(dit, ae, ctx, normal_views, [m for _, m, _ in renders], ref_rgb, ref_mask,
                                  steps=steps, seed=seed, on_step=on_step)
            del dit
            _free_vram()
            self._report(progress_cb, 82, "Decoding views…")
            colors = um.decode_views(ae, lat)
            colors = tx.match_reference_colors(colors, [m for _, m, _ in renders], ref_rgb, ref_mask, color_match)
            del ae, lat
            _free_vram()
            self._save_views(colors, normal_views, ref_rgb, self.outputs_dir / f"{stem}_views.png")
            check()

            self._report(progress_cb, 88, "Baking texture…")
            texture = tx.bake(rast, [(c, m, d) for c, (_, m, d) in zip(colors, renders)], tex_size, log=log)
        finally:
            rast.release()

        self._report(progress_cb, 96, "Exporting GLB…")
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(texture), metallicFactor=0.0, roughnessFactor=1.0,
            doubleSided=True)  # generated meshes mix face winding
        out = trimesh.Trimesh(verts, faces, process=False,
                              visual=trimesh.visual.TextureVisuals(uv=uvs, material=material))
        path = self.outputs_dir / f"{stem}_textured.glb"
        out.export(path)
        self._report(progress_cb, 100, "Done")
        return path

    @staticmethod
    def _save_views(colors, normal_views, reference, path: Path) -> None:
        """Debug sheet: reference + normals on top, generated albedo views below."""
        import numpy as np
        from PIL import Image

        top = np.concatenate([reference] + list(normal_views), 1)
        blank = np.full_like(reference, 255)
        bottom = np.concatenate([blank] + [(np.clip(c, 0, 1) * 255).astype(np.uint8) for c in colors], 1)
        sheet = Image.fromarray(np.concatenate([top, bottom], 0))
        sheet.thumbnail((3584, 1024))
        sheet.save(path)
