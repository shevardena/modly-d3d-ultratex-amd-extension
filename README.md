# Direct3D-V3 + UltraTex for Modly

Direct3D-V3 geometry and UltraTex texturing in one Modly extension, running on AMD ROCm
(and NVIDIA CUDA). Three nodes, each returning a GLB:

```
Image ──> Generate Mesh ───────────────────────────────> Texture Mesh ──> textured GLB
Image ──> TRELLIS.2 (texture off) ──> Refine Mesh ──────> Texture Mesh ──> textured GLB
          (the same image also goes into Refine and Texture)
```

| Node | Inputs | What it does | Weights |
|---|---|---|---|
| **Generate Mesh (Direct3D-V3)** | image | VecShape coarse mesh → Direct3D-V3 cascade (512 → 1024 → 1536 voxels) → high-detail geometry. | shared Direct3D-V3 group + VecShape and DINOv2 (~19 GB) |
| **Refine Mesh (Direct3D-V3)** | image + mesh | Re-generates any coarse mesh (TRELLIS.2, Hunyuan, your own) as high-detail geometry. | shared Direct3D-V3 group only |
| **Texture Mesh (UltraTex)** | image + mesh | Six normal views → FLUX.2 Klein 9B (int8) + UltraTex albedo LoRA paints six albedo views → baked onto UVs → PBR GLB. | `Comfy-Org/UltraTex` (~12.2 GB) |

Weights are downloaded from each node's model view in Modly. Generate and Refine share one
**weight group** (Direct3D-V3 1.1 stages + DINOv3, ~21 GB, in `models/d3d-ultratex/_shared/direct3d`),
and all three share BiRefNet (`_shared/birefnet`), so nothing downloads twice. This extension
replaces the separate direct3d-v3 extension.

## Notes

- **Direct3D-V3 1.1:** 22-block stages run in bfloat16 (from the model index), defaults 180K tokens and 4M faces as
  upstream. Its weights download to `_shared/direct3d/direct3d-1.1`; the 1.0 folder `_shared/direct3d/direct3d`
  is no longer read and can be deleted (~14 GB).
- **AMD:** int8 weights are de-quantized on the fly (convrot Hadamard rotation in PyTorch) and attention runs through
  PyTorch SDPA, so no CUDA kernels, Triton or Qwen text encoder are needed (the empty prompt is precomputed).
- **Sampling:** ComfyUI's UltraTex recipe — 4 steps, Euler, Flux2 shift 2.02, distill LoRA 0.5 + albedo LoRA 1.0, seed 1.
- **UVs:** meshes that already have UVs keep them (if under *Max Faces*); otherwise they are simplified to *Max Faces*
  and unwrapped with xatlas. xatlas is the slow step: about 1.5 min for 140K faces on a Ryzen CPU.
- **Normals:** generated meshes mix face winding, so normals are computed winding-free and turned to the camera;
  the output material is double-sided.
- Each run writes a `*_views.png` debug sheet (reference, normal views, generated views) next to the GLB.

## Test

```
venv\Scripts\python selftest.py [mesh.glb] [out_dir]
venv\Scripts\python test_shims.py
```

Checks the int8 convrot layer, the sampling schedule, and a render → bake round trip (exact on a sphere;
the given mesh's baked normal texture is saved to inspect). `test_shims.py` checks the pure-PyTorch
replacements for Direct3D-V3's CUDA-only kernels against references. Neither needs weights.

## Licences

Direct3D-V3 and VecShape (DreamTechAI) and UltraTex (yiboz2001) code is fetched unmodified by `setup.py` from pinned commits;
their licences are in `vendor/licenses/`. The weights carry their own licences (FLUX.2 Klein: see its model card).
