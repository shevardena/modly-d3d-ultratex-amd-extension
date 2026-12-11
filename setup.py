"""
Direct3D-V3 + UltraTex for Modly: setup.

Modly calls this at install time:  python setup.py '<json_args>'
It creates:
  venv/     torch for this GPU (ROCm 7.14 on Windows AMD, CUDA otherwise), plus runtime deps
  vendor/   upstream code fetched from pinned commits and left unmodified:
            Direct3D-V3's direct3d/ and VecShape's vecshape/ packages, and UltraTex's FLUX.2
            model and autoencoder
The pure-PyTorch shims/ for Direct3D-V3's CUDA-only extensions ship with the extension,
so nothing is compiled.
Weights:
  all downloaded by Modly's model-download step. Generate and Refine share the Direct3D-V3 1.1 +
  DINOv3 weight group (~21 GB); Generate adds VecShape + DINOv2 (~19 GB); Texture adds
  Comfy-Org/UltraTex (int8 FLUX.2 Klein 9B + LoRAs + VAE, ~12 GB). BiRefNet is shared by all.
"""
import json
import os
import platform
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROCM_WINDOWS_INDEX = "https://repo.amd.com/rocm/whl-multi-arch/"
SOURCES = {
    # repo: (pinned commit, files). A file without a folder is a licence.
    "DreamTechAI/Direct3D-V3": ("9429fd8d11ceaea421c8d80f233a675115764431", [
        "direct3d/__init__.py", "direct3d/pipeline.py",
        "direct3d/models/__init__.py", "direct3d/models/checkpoint.py", "direct3d/models/decoder.py",
        "direct3d/models/image_encoder.py", "direct3d/models/sparse_atten.py", "direct3d/models/sparse_dit.py",
        "direct3d/schedulers/__init__.py", "direct3d/schedulers/x0_prediction_sampler.py",
        "direct3d/utils/__init__.py", "direct3d/utils/fill_holes.py", "direct3d/utils/image.py",
        "direct3d/utils/inputs.py", "direct3d/utils/mesh.py", "direct3d/utils/sparse_mc.py",
        "direct3d/utils/voxelization.py", "LICENSE",
    ]),
    "DreamTechAI/VecShape": ("d92b1cb522ff1b5979ffd671cdbc343807f21bc4", [
        "vecshape/__init__.py", "vecshape/pipeline.py",
        "vecshape/models/__init__.py", "vecshape/models/checkpoint.py", "vecshape/models/decoder.py",
        "vecshape/models/image_encoder.py", "vecshape/models/vecset_dit.py",
        "vecshape/schedulers/__init__.py", "vecshape/schedulers/velocity_prediction_sampler.py",
        "vecshape/utils/__init__.py", "vecshape/utils/image.py", "vecshape/utils/mesh.py",
        "LICENSE", "NOTICE",
    ]),
    "yiboz2001/UltraTex": ("a726678f3f3631fe2c5e3d1fb4597114784c7a8b", [
        "ultratex/__init__.py", "ultratex/backbones/__init__.py", "ultratex/backbones/flux2/__init__.py",
        "ultratex/backbones/flux2/model.py", "ultratex/backbones/flux2/autoencoder.py", "LICENSE",
    ]),
}
RUNTIME_DEPS = [
    "numpy", "Pillow", "trimesh>=4.5", "pyfqmr", "transformers>=4.57,<6", "accelerate",
    "huggingface-hub>=0.34", "safetensors>=0.4", "scikit-image>=0.22,<0.27", "scipy", "tqdm",
    "timm>=1.0", "kornia>=0.7", "einops>=0.8", "opencv-python-headless>=4.8",
    # Texture node: OpenGL rasterizer (works on any GPU driver) and UV unwrapping.
    "moderngl>=5.10", "xatlas>=0.0.9",
]


def pip(venv: Path, *args: str) -> None:
    constraints = venv / "modly-torch-constraints.txt"
    extra = ["--constraint", str(constraints)] if args[0] == "install" and constraints.exists() else []
    subprocess.run([str(venv / "Scripts" / "python.exe"), "-m", "pip", *args, *extra], check=True)


def torch_specs(torch_flavor: str, gfx_target: str, gpu_sm: int, torch_index_url: str):
    if torch_flavor == "rocm":
        specs = json.loads(os.environ.get("MODLY_TORCH_SPECS") or "[]")
        if not specs and gfx_target:
            specs = [f"torch[device-{gfx_target}]==2.11.0+rocm7.14.0",
                     f"torchvision[device-{gfx_target}]==0.26.0+rocm7.14.0"]
        if not specs:
            raise RuntimeError("ROCm on Windows needs Modly's AMD GPU target (gfx_target); update Modly.")
        return os.environ.get("MODLY_TORCH_INDEX_URL") or torch_index_url or ROCM_WINDOWS_INDEX, specs
    if gpu_sm >= 75:
        return "https://download.pytorch.org/whl/cu128", ["torch==2.7.0", "torchvision==0.22.0"]
    if gpu_sm > 0:
        return "https://download.pytorch.org/whl/cu124", ["torch==2.6.0", "torchvision==0.21.0"]
    raise RuntimeError("This extension needs an AMD (ROCm) or NVIDIA (CUDA) GPU.")


def fetch_sources(ext_dir: Path) -> None:
    for repo, (commit, files) in SOURCES.items():
        name = repo.split("/")[1]
        for rel in files:
            dest = ext_dir / "vendor" / (rel if "/" in rel else f"licenses/{name}-{rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{repo}/{commit}/{rel}", timeout=60
            ) as r:
                dest.write_bytes(r.read())
        print(f"[setup] {repo} @ {commit[:10]}: {len(files)} files -> vendor/", flush=True)


def setup(python_exe: str, ext_dir: Path, gpu_sm: int = 0, torch_flavor: str = "",
          gfx_target: str = "", torch_index_url: str = "", **_extra) -> None:
    ext_dir = Path(ext_dir)
    if platform.system() != "Windows":
        raise RuntimeError("This extension is set up for Windows (Modly's embedded Python) only.")
    venv = ext_dir / "venv"
    if not (venv / "Scripts" / "python.exe").exists():
        print(f"[setup] Creating venv at {venv} …", flush=True)
        subprocess.run([python_exe, "-m", "venv", str(venv)], check=True)

    index, specs = torch_specs(torch_flavor, gfx_target, gpu_sm, torch_index_url)
    # Pin torch for every later install so no dependency swaps it for a CPU/CUDA build.
    (venv / "modly-torch-constraints.txt").write_text(
        "\n".join(re.sub(r"\[[^\]]*\]", "", s) for s in specs) + "\n", encoding="utf-8")
    print(f"[setup] Installing torch from {index}: {specs}", flush=True)
    pip(venv, "install", *specs, "--index-url", index, "--extra-index-url", "https://pypi.org/simple")
    print("[setup] Installing runtime deps …", flush=True)
    pip(venv, "install", *RUNTIME_DEPS)
    fetch_sources(ext_dir)
    print("[setup] Done. Download each node's weights from Modly's Extensions -> model view.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].startswith("{"):
        sys.exit("usage: python setup.py '<json_args>'")
    a = json.loads(sys.argv[1])
    setup(
        python_exe=a["python_exe"],
        ext_dir=Path(a["ext_dir"]),
        gpu_sm=int(a.get("gpu_sm", 0) or 0),
        torch_flavor=a.get("torch_flavor", ""),
        gfx_target=a.get("gfx_target", ""),
        torch_index_url=a.get("torch_index_url", ""),
    )
