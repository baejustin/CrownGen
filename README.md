# CrownGen: Patient-customized Crown Generation via Point Diffusion Model

> **Abstract.** Digital crown design remains a labor-intensive bottleneck in restorative dentistry. We present CrownGen, a generative framework that uses a denoising diffusion model on a novel tooth-level point cloud representation to generate patient-specific supragingival anatomy as an initialization for crown design in downstream CAD software. The system employs two core components: a boundary prediction module to establish spatial priors and a diffusion-based generative module to synthesize high-fidelity morphology for multiple teeth in a single inference pass. We validated CrownGen through a quantitative benchmark on 496 external scans and a clinical study of 26 restoration cases. Results demonstrate that CrownGen surpasses state-of-the-art models in geometric fidelity and that the CrownGen-assisted workflow had a significantly shorter mean elapsed design time than the manual workflow. Clinical assessments by trained dentists confirmed that finalized designs from the CrownGen-assisted workflow were non-inferior to expert technicians’ fully manual CAD designs on four supragingival quality criteria — occlusion, proximal contact, alignment with the arch form, and crown form & contour — and on their composite score. This AI-assisted approach could offer a scalable way to lower costs, shorten turnaround times, and enhance patient access to high-quality dental care.

<a id="inference"></a>

## Preparation and inference

Start in the project root with your Python environment active. The supplied [DATA0007 dentition](data/dentition/DATA0007) is ready for inference. The commands below withhold its upper left first molar (FDI 26), predict its cylinder from the other 27 teeth, and reconstruct the generated crown as an OBJ. You can use the same commands with your own prepared dentition.

### 1. Set up inference

The reference environment used Linux, Python 3.11.18 and CUDA-enabled PyTorch 2.5.1. Use a CUDA-capable NVIDIA GPU. The point-cloud operators compile on first import, which requires a compatible CUDA toolkit with `nvcc`, a C++17 compiler, and Ninja on `PATH`. The extension selects `/usr/bin/gcc` as the CUDA host compiler. Install the Python packages below in the active environment, using PyTorch3D, Torch Scatter and torchvision builds compatible with your PyTorch and CUDA versions.

```text
imageio==2.38.2
ipdb==0.13.13
matplotlib==3.8.3
ninja==1.11.1.3
numpy==1.26.4
omegaconf==2.3.0
open3d==0.19.0
opencv-python==4.11.0.86
pillow==13.0.0
plyfile==1.1.3
pytorch-lightning==2.5.6
pytorch3d==0.7.8
PyYAML==6.0.4
scikit-image==0.26.0
scipy==1.12.0
torch==2.5.1+cu121
torch-scatter==2.1.2
torchvision==0.20.1+cu121
tqdm==4.70.1
trimesh==4.6.2
```

Set `CUDA_HOME` to your toolkit installation (the reference run used CUDA 12.2). Select one visible GPU and check the active environment from the project root.

```bash
export CUDA_HOME=/usr/local/cuda-12.2
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
nvcc --version
ninja --version
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
mkdir -p checkpoints
```

Place the three trained weights at the paths below. [Download model checkpoints (placeholder)](https://example.invalid/CrownGen-checkpoints.zip)

| Model | File under the project root |
|---|---|
| Boundary predictor | `checkpoints/boundary_pred_module.ckpt` |
| Final Stage 2 generator | `checkpoints/generation_module.pth` |
| Tooth reconstruction | `checkpoints/tooth_dpsr.pt` |

### 2. Align both jaws and label each tooth

To test using the supplied sample case, skip to [step 4](#4-define-the-case-and-missing-teeth). To test using your own case, start with an upper and lower intraoral scan (IOS) registered in the recorded bite. Segment the tooth surfaces, assign each its FDI number, and inspect and correct their boundaries. Keep both jaws selected together in your mesh editor while positioning the dentition in millimetres.

1. Rotate both jaws together until the sagittal plane aligns with YZ, the occlusal plane aligns with XY and the facial direction points toward −Y.
2. Translate both jaws together to put the center of the four maxillary incisors (FDIs 12, 11, 21 and 22) at the origin.
3. Export each corrected tooth surface as a separate OBJ with this same transform applied. Preserve its position and scale on export. Extract vertices and fit cylinders **after** this alignment.

Create a new case directory such as `data/dentition/MYCASE/` and place the OBJs in its `objs/` subdirectory. Use `upper_FDI<number>.obj` for quadrants 1 and 2 and `lower_FDI<number>.obj` for quadrants 3 and 4. The loader handles 28 permanent tooth positions, excluding third molars. Sample cases are available at `data/dentition/DATA{0001,0007}` for reference.

### 3. Convert the surfaces to arrays and cylinders

Suppose your scan lacks OBJs for both FDI 26 and FDI 37, and you want a crown only at 26. Run the block below from the project root, replacing `MYCASE` with your case ID. Passing `26 37` creates a placeholder array and cylinder for each missing tooth. Include both FDIs in the inference scenario in step 4, since neither tooth supplies observed geometry. For another scan, list the FDIs that lack an OBJ. Omit the numbers if every tooth has an OBJ.

In the supplied `DATA0007` case, FDI 26 has an OBJ and is deliberately withheld during inference. It needs no preparation placeholder. Continue with step 4 for that case.

```bash
python - data/dentition/MYCASE 26 37 <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from cg_boundary_prediction_module.dataset.cylinder_util import bounding_cylinder_z_axis

case = Path(sys.argv[1])
absent = {int(arg) for arg in sys.argv[2:]}
(case / "verts").mkdir(exist_ok=True)
(case / "boundary").mkdir(exist_ok=True)

for quadrant in (1, 2, 3, 4):
    jaw = "upper" if quadrant <= 2 else "lower"
    for position in range(1, 8):
        fdi = 10 * quadrant + position
        stem = f"{jaw}_FDI{fdi}"
        obj = case / "objs" / f"{stem}.obj"
        if fdi in absent:
            if obj.exists():
                raise ValueError(f"Tooth {fdi} is marked absent but has an OBJ")
            xyz = np.zeros((1, 3), dtype=np.float64)
        else:
            mesh = trimesh.load(obj)
            mesh.merge_vertices()
            xyz = np.asarray(mesh.vertices)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError(f"Expected finite, nonempty N x 3 vertices in {obj}")

        np.save(case / "verts" / f"{stem}.npy", xyz)
        values = bounding_cylinder_z_axis(xyz)
        cylinder = dict(zip(("cx", "cy", "cz", "h", "r"), values))
        path = case / "boundary" / f"{stem}_boundary.json"
        path.write_text(json.dumps({"cylinder": cylinder}, allow_nan=False) + "\n")
PY
```

For a tooth with an OBJ, such as FDI 26 in `DATA0007`, `objs/upper_FDI26.obj` supplies `verts/upper_FDI26.npy` and `boundary/upper_FDI26_boundary.json` in the same case directory. The NPY contains the merged vertices in physical XYZ coordinates. The minimum enclosing circle of their XY projection gives `cx`, `cy` and radius `r`. The midpoint of the minimum and maximum Z gives `cz`, and their difference gives full height `h`. All five JSON fields are in millimetres. [Cylinder construction](cg_boundary_prediction_module/dataset/cylinder_util.py)

### 4. Define the case and missing teeth

The two models use the same 28 tensor rows, interleaving upper and lower teeth in this zig-zag order.

```text
17 47 16 46 15 45 14 44 13 43 12 42 11 41 21 31 22 32 23 33 24 34 25 35 26 36 27 37
```

Use one scenario per run. Step 6 writes the same scenario to **both** `splits_boundpred.json` and `splits_gen.json` in the run’s data directory. The key is the case directory name. The inner list contains the FDIs of all missing or withheld teeth. Only teeth outside this list supply observed geometry. For the supplied case, withhold FDI 26 as follows.

```json
{"test":{"DATA0007":[[26]]}}
```

For the scan from step 3, use `{"test":{"MYCASE":[[26,37]]}}` in both splits. CrownGen produces an output for each listed FDI. Keep the meshes for your requested crowns. In this example, keep `gen_tooth_26.obj` and discard `gen_tooth_37.obj`.

### 5. Apply fixed normalization once

Save the arrays and cylinder JSONs in physical millimetres. Each loader applies the following transform when it reads its inputs. The boundary loader uses fixed normalization by default. Select `dataset.norm_mode: fixed` and `dataset.boundary_size_scale: 1.0` in the generator config.

| Quantity | Loader transform | Inverse to millimetres |
|---|---|---|
| XYZ point or cylinder center | `q = (p − (0,20,0)) / 10.5` | `p = 10.5 q + (0,20,0)` |
| Cylinder height or radius | `s = length / 10.5` | `length = 10.5 s` |

The boundary predictor exports its cylinders in millimetres. Copy each predicted JSON directly into the staged data directory so the generator loader can apply its own input transform once. Both loaders pack the cylinder fields in the order `(cx, cy, cz, h, r)`. [Boundary loader](cg_boundary_prediction_module/dataset/dentition_data.py) · [Generator loader](cg_generation_module/datasets/dentition_data.py)

### 6. Predict boundaries, generate teeth and reconstruct the mesh

From the project root, run this Bash block with the environment from step 1. The defaults run the supplied case. For the two-tooth example from step 3, set `CASE=MYCASE` and `MISSING_FDIS=(26 37)`. For another case, use its directory name and list the FDIs of all missing or withheld teeth. Choose a fresh `RUN` directory for each scenario so each generator reads that scenario’s predictions. Use a project path and case ID without the lowercase string `verts`, which the native loaders replace when locating cylinders.

```bash
bash <<'RUN_CASE'
set -eu
ROOT=$PWD
CASE=DATA0007
MISSING_FDIS=(26)
RUN="$ROOT/runs/$CASE-run1"

mkdir -p "$ROOT/runs"
mkdir "$RUN"
WORK_CASE="$RUN/data/dentition/$CASE"
mkdir -p "$WORK_CASE"
cp -R "$ROOT/data/dentition/$CASE/verts" "$ROOT/data/dentition/$CASE/boundary" "$WORK_CASE/"

python - "$RUN" "$CASE" "${MISSING_FDIS[@]}" <<'PY'
import json
import sys
from pathlib import Path
from omegaconf import OmegaConf

run = Path(sys.argv[1])
case = sys.argv[2]
missing_fdis = [int(arg) for arg in sys.argv[3:]]
if not missing_fdis or len(set(missing_fdis)) != len(missing_fdis) or any(
    fdi // 10 not in (1, 2, 3, 4) or not 1 <= fdi % 10 <= 7 for fdi in missing_fdis
):
    raise ValueError("Supply distinct FDIs from the 28 supported positions")
split = {"test": {case: [missing_fdis]}}
for name in ("splits_boundpred.json", "splits_gen.json"):
    (run / "data" / name).write_text(json.dumps(split) + "\n")

for name, module in (("boundpred", "cg_boundary_prediction_module"),
                     ("generation", "cg_generation_module")):
    module = Path(module).resolve()
    cfg = OmegaConf.load(module / "configs" / f"{name}_cfg.yaml")
    cfg.inference.datapath = str(run / "data")
    cfg.inference.save_dir = str(run / name)
    cfg.inference.model_ckpt = str((module / cfg.inference.model_ckpt).resolve())
    if name == "generation":
        cfg.dataset.norm_mode = "fixed"
        cfg.dataset.boundary_size_scale = 1.0
        recon = cfg.inference.mesh_recon
        recon.proceed_mesh_recon = True
        for key in ("sap_model_ckpt", "sap_default_cfg", "sap_tooth_cfg"):
            recon[key] = str((module / recon[key]).resolve())
    OmegaConf.save(cfg, run / f"{name}.yaml")
PY

(cd "$ROOT/cg_boundary_prediction_module" && python boundpred_inference.py --config "$RUN/boundpred.yaml")

# The isolated split creates one scenario directory. Copy every prediction before generator startup.
for fdi in "${MISSING_FDIS[@]}"; do
    jaw=upper
    if (( fdi >= 30 )); then jaw=lower; fi
    cp "$RUN/boundpred/$CASE"/scenario_*/"${CASE}_[$fdi]_gen_predbound.json" "$WORK_CASE/boundary/${jaw}_FDI${fdi}_boundary.json"
done

(cd "$ROOT/cg_generation_module" && python gen_inference.py --config "$RUN/generation.yaml")
RUN_CASE
```

For the supplied case, the copy installs `boundpred/DATA0007/scenario_[26]/DATA0007_[26]_gen_predbound.json` as `data/dentition/DATA0007/boundary/upper_FDI26_boundary.json` under the run directory. The other 27 cylinders still describe the observed teeth. For the two-tooth case, the loop installs both predicted cylinders as `upper_FDI26_boundary.json` and `lower_FDI37_boundary.json` before the generator starts and loads them.

Generation writes the physical cloud to `gen.npy`. With `inference.mesh_recon.proceed_mesh_recon: true`, the same process sends each selected generated tooth row directly from memory to reconstruction. It returns the row to millimetres, recenters and scales the augmented cloud for the tooth model, reconstructs a surface from predicted points and normals, and applies the inverse tooth-local transform to the mesh vertices. [Generator and mesh loop](cg_generation_module/tools/runner.py) · [Reconstruction and OBJ export](cg_generation_module/mesh_recon/src/utils.py)

Open **`runs/DATA0007-run1/generation/DATA0007/scenario_[26]/gen_tooth_26.obj`** alongside the aligned source teeth. The mesh is in the same dentition frame and millimetres.

## Training

To train the boundary prediction module, run the following command in the `cg_boundary_prediction_module` directory:

```bash
$ python boundpred_train.py
```

Similarly, to train the crown generation module, run the following command in the `cg_generation_module` directory:

```bash
$ python gen_train.py
```

Training outputs go under `runs/`. Both example split files also list training and validation cases DATA0002 through DATA0006. Supply your own training and validation splits when using a different dataset.

## Acknowledgements

This codebase is inspired by the following repositories. We greatly appreciate the authors for their contributions.
* https://github.com/autonomousvision/shape_as_points ([MIT license](https://github.com/autonomousvision/shape_as_points/blob/main/LICENSE))
* https://github.com/alexzhou907/PVD ([MIT license](https://github.com/alexzhou907/PVD/blob/main/LICENSE))
* https://github.com/plai-group/flexible-video-diffusion-modeling ([MIT license](https://github.com/plai-group/flexible-video-diffusion-modeling/blob/main/LICENSE))
