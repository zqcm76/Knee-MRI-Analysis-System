# Knee MRI Analysis System — Segmentation, Registration & 20-ROI Cartilage Morphometrics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

**English** | [简体中文](README_zh.md)

An end-to-end **Python / CUDA** research pipeline for 3D-DESS knee MRI analysis, covering **nnU-Net v2 tissue segmentation** (`2d`, `3d_fullres`, `3d_cascade_fullres`, and probability ensembling), **bone-driven uniGradICON healthy-template registration**, and **GPU-accelerated CartiMorph-style 20-subregion cartilage morphometrics**.

> **Disclaimer:** For research use only. This software is not a medical device and is not intended for clinical diagnosis, treatment planning, or patient management.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Subject 3D-DESS MRI"] --> B["1. Segmentation<br/>nnU-Net v2 (-f all)<br/>2D / 3D / 3D Cascade + Ensemble"]
    B --> C["6-Class Knee Mask<br/>(Femur, FC, Tibia, MTC, LTC)"]
    T["Healthy KL=0 Template<br/>build_kl0_template.py"] --> D["2. Bone-Driven Registration<br/>register_unigradicon.py<br/>(Femur + Tibia ROI only)"]
    A --> D
    C --> D
    D --> E["Warped Template Seg<br/>+ Bone Registration QC"]
    C --> F["3. GPU 20-ROI Morphometrics<br/>morphology_gpu.py"]
    E --> F
    F --> G["MorphQuant.csv (20 ROIs × 4)<br/>MorphQuant_Compartments.csv<br/>FCL_Areas.csv"]
```

### Key Features

- **End-to-end automated workflow**: Runs directly from raw 3D-DESS NIfTI volumes to 20-subregion quantitative osteoarthritis (OA) biomarkers without MATLAB dependencies.
- **Flexible nnU-Net v2 CLI segmentation (`segment_nnunet.py`)**: Supports direct `nnUNetv2_predict` inference for **`2d`**, **`3d_fullres`**, and **`3d_cascade_fullres`** (default `-f all`), plus disk-safe per-case probability ensembling via `nnUNetv2_ensemble`.
- **Bone-driven deformable registration (`build_kl0_template.py`, `register_unigradicon.py`)**: Builds side-specific `KL=0` healthy templates and warps them to subjects using **only femur and tibia bone masks** (dilated in physical mm). Cartilage never drives deformation, preventing pathological thinning or denudation from being deformed away.
- **GPU-accelerated 20-ROI morphometrics (`morphology_gpu.py`, `batch_morphology.py`)**: Computes full-thickness cartilage loss (**FCL**), mean cartilage thickness, cartilage-covered subchondral bone area (**cAB**), and physical cartilage volume on CUDA, along with direct union-domain compartment outputs (`MTC`, `cMFC`, `LTC`, `cLFC`).
- **Multi-rater validated**: Achieves a **0.908** 3-rater mean pseudo-hit rate (pHR @ 10% tolerance) and **0.819** quadratic weighted kappa (QWK) across 79 OAIZIB-CM knees.

---

## Repository Structure

```text
.
├── segment_nnunet.py                # nnU-Net v2 CLI inference (2d / 3d_fullres / 3d_cascade_fullres) & ensemble
├── build_kl0_template.py            # Iterative KL=0 healthy template builder (bone-driven uniGradICON)
├── register_unigradicon.py          # Bone-driven uniGradICON template-to-subject registration & QC
├── morphology_gpu.py                # GPU-accelerated 20-ROI cartilage morphometrics & FCL engine
├── batch_morphology.py              # Batch registration + morphometrics runner
├── test_morphology_gpu.py           # Synthetic and unit regression test suite
├── requirements.txt                 # Python dependencies
├── validation/
│   ├── compare_chondrometrics.py    # External comparison against Chondrometrics/POMA tables
│   └── compare_fcl_paper_phr.py     # Paper-style multi-rater FCL pHR evaluation
├── docs/
│   └── VALIDATION.md                # Quantitative validation summary
├── LICENSE                          # CC BY-NC 4.0 license
└── README_zh.md                     # Chinese documentation
```

---

## Installation

### Requirements

- Python **3.10+**
- NVIDIA CUDA-capable GPU (6 GB+ VRAM recommended)
- PyTorch with CUDA support
- `nnunetv2` (`nnUNetv2_predict`, `nnUNetv2_ensemble`)
- `unigradicon` (`unigradicon-register`, `unigradicon-warp`)

### Setup

```bash
git clone https://github.com/zqcm76/Knee-MRI-Analysis-System.git
cd Knee-MRI-Analysis-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If the default PyTorch wheel does not match your CUDA runtime, install the matching CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first.

Verify CLI tools are available:

```bash
nnUNetv2_predict --help
unigradicon-register --help
unigradicon-warp --help
```

---

## Input Specification & Label Convention

Both nnU-Net v2 predictions and healthy template segmentations follow the standard 6-class OAIZIB-CM label scheme:

| Label | Anatomical Structure |
|---:|---|
| `0` | Background |
| `1` | Femoral bone (Femur) |
| `2` | Femoral cartilage (FC) |
| `3` | Tibial bone (Tibia) |
| `4` | Medial tibial cartilage (MTC) |
| `5` | Lateral tibial cartilage (LTC) |

Custom label indices can be overridden via CLI flags in `morphology_gpu.py` (`--femur-label`, `--fc-label`, `--tibia-label`, `--mtc-label`, `--ltc-label`). Subject MRI volumes and segmentation masks must share identical 3D shape and affine metadata.

### 20 Cartilage Subregions (ROIs)

Outputs follow the CartiMorph 20-ROI ordering:

| Compartment | Subregions (in output order) |
|---|---|
| **Medial Femoral Cartilage (MFC)** | `aMFC`, `ecMFC`, `ccMFC`, `icMFC`, `pMFC` |
| **Lateral Femoral Cartilage (LFC)** | `aLFC`, `ecLFC`, `ccLFC`, `icLFC`, `pLFC` |
| **Medial Tibial Cartilage (MTC)** | `aMTC`, `eMTC`, `pMTC`, `iMTC`, `cMTC` |
| **Lateral Tibial Cartilage (LTC)** | `aLTC`, `eLTC`, `pLTC`, `iLTC`, `cLTC` |

---

## Usage

### Stage 1 — Knee MRI Segmentation (nnU-Net v2)

Set the standard nnU-Net v2 environment variables (`nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results`) and place single-channel 3D-DESS inputs named `<case_id>_0000.nii.gz` in `/path/to/images`.

#### Option A: Direct `nnUNetv2_predict` CLI (`-f all`)

```bash
# 2D U-Net
nnUNetv2_predict -i /path/to/images -o /path/to/pred_2d -d 1 -c 2d -f all

# 3D Full-Resolution U-Net
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d -d 1 -c 3d_fullres -f all

# 3D Cascade Full-Resolution U-Net (requires 3d_lowres first-stage predictions)
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d_lowres -d 1 -c 3d_lowres -f all
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d_cascade -d 1 -c 3d_cascade_fullres -f all \
  -prev_stage_predictions /path/to/pred_3d_lowres
```

To ensemble probabilities across configurations, add `--save_probabilities` to each prediction command and run:

```bash
nnUNetv2_ensemble -i /path/to/pred_2d /path/to/pred_3d -o /path/to/pred_ensemble -np 1
```

#### Option B: Convenience Wrapper (`segment_nnunet.py`)

`segment_nnunet.py` wraps `nnUNetv2_predict` and `nnUNetv2_ensemble` with per-case temporary probability cleanup (avoiding large `.npz` disk buildup) and automatic `3d_lowres` staging for `3d_cascade_fullres`:

```bash
# Single configuration (e.g. 2d, 3d_fullres, or 3d_cascade_fullres)
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_3d \
  -d 1 -c 3d_fullres -f all

# Per-case probability ensemble (e.g. 2D + 3D fullres + 3D cascade)
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_ensemble \
  -d 1 -c 2d 3d_fullres 3d_cascade_fullres -f all \
  --ensemble --keep-individual
```

Add `--dry-run` to preview the exact nnU-Net CLI commands without executing them.

---

### Stage 2 — Healthy Template Construction & Bone-Driven Registration

#### Build a Healthy (`KL=0`) Template (Optional, One-Time)

Prepare a CSV manifest (`id,image,seg,kl,knee_side`) and build separate templates for right and left knees:

```bash
python build_kl0_template.py \
  --manifest manifests/train.csv \
  --knee-side right \
  --out-dir templates/KL0_R \
  --iterations 2 \
  --bone-dilation-mm 4.0
```

This outputs `KL0_template_dess.nii.gz`, `KL0_template_seg.nii.gz`, and per-iteration registration QC tables.

#### Register Template to Subject (Single Case)

```bash
python register_unigradicon.py \
  --fixed-image /path/to/subject_dess.nii.gz \
  --fixed-seg /path/to/subject_seg.nii.gz \
  --template-image templates/KL0_R/KL0_template_dess.nii.gz \
  --template-seg templates/KL0_R/KL0_template_seg.nii.gz \
  --out-dir /path/to/case_out \
  --bone-dilation-mm 4.0 \
  --io-iterations None
```

This writes `warped_template_seg.nii.gz`, `template_to_subject.hdf5`, and `registration_qc.json` (femur/tibia Dice, ASSD, HD95). Append `--run-morphology --knee-side right` to run morphometrics immediately afterward.

---

### Stage 3 — GPU 20-ROI Cartilage Morphometrics

#### Single Case

```bash
python morphology_gpu.py \
  --seg /path/to/subject_seg.nii.gz \
  --registration /path/to/case_out/warped_template_seg.nii.gz \
  --knee-side right \
  --output /path/to/case_out/MorphQuant.csv \
  --save-meta-json /path/to/case_out/MorphQuant_meta.json
```

> CUDA is required by default. `--allow-cpu-fallback` is provided for testing and debugging only.

#### Batch Registration + Morphometrics

Prepare a manifest CSV with columns `id,image,seg,knee_side`:

```csv
id,image,seg,knee_side
case001,/data/case001_dess.nii.gz,/data/case001_seg.nii.gz,right
case002,/data/case002_dess.nii.gz,/data/case002_seg.nii.gz,left
```

Expected template directory structure:

```text
templates/
├── KL0_R/
│   ├── KL0_template_dess.nii.gz
│   └── KL0_template_seg.nii.gz
└── KL0_L/
    ├── KL0_template_dess.nii.gz
    └── KL0_template_seg.nii.gz
```

Run batch registration and morphometrics (automatically reuses existing `warped_template_seg.nii.gz` unless `--force-registration` is passed):

```bash
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --template-root templates \
  --output-root registrations
```

Re-run morphometrics only on already-registered cases:

```bash
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --output-root registrations \
  --only-morphology
```

---

## Output Metrics & Files

For each of the 20 ROIs, four primary metrics are reported:

| Metric | Unit | Definition |
|---|---|---|
| **FCL** | `%` | Full-thickness cartilage loss: `100 × dAB / tAB`, where `tAB` is reconstructed total subchondral bone area and `dAB = tAB - cAB` is denuded area. |
| **Mean Thickness** | `mm` | Mean cartilage thickness over the full reconstructed `tAB` domain, with denuded/uncovered `tAB` vertices assigned `0 mm`. |
| **Surface Area** | `mm²` | Cartilage-covered subchondral bone area (`cAB`). |
| **Volume** | `mm³` | Physical cartilage volume: `voxel_count × sx × sy × sz`. |

Per-case output files:

- `MorphQuant.csv` — Primary `4 metrics × 20 ROIs` table.
- `MorphQuant_Compartments.csv` — Direct union-domain metrics for `MTC`, `cMFC`, `LTC`, and `cLFC` (computed on merged compartment surfaces rather than summing overlapping ROIs).
- `FCL_Areas.csv` — Per-ROI `tAB`, `cAB`, `dAB`, and `FCL` audit table.
- `MorphQuant_meta.json` — Run metadata (voxel spacing, knee side, device, metric definitions) when `--save-meta-json` is passed.
- `registration_qc.json` — Femur/tibia registration Dice, ASSD (mm), HD95 (mm), and operational QC status.

---

## Testing & Validation

### Syntax Check & Unit Tests

```bash
python -m py_compile \
  segment_nnunet.py \
  build_kl0_template.py \
  register_unigradicon.py \
  morphology_gpu.py \
  batch_morphology.py \
  test_morphology_gpu.py \
  validation/compare_chondrometrics.py \
  validation/compare_fcl_paper_phr.py

python test_morphology_gpu.py
```

### Quantitative Validation (79 OAIZIB-CM Knees)

Evaluated against three independent human FCL raters (`0–10` grading scale, 20 ROIs) and compared externally with Chondrometrics/POMA. Full details are recorded in [docs/VALIDATION.md](docs/VALIDATION.md).

| Human FCL Validation (ALL20, Median Rater) | Result |
|---|---:|
| Exact grade agreement | **76.3%** |
| Within ±1 grade | **94.4%** |
| Within ±2 grades | **98.4%** |
| Mean Absolute Error (MAE) | **0.32 grades** |
| Quadratic Weighted Kappa (QWK) | **0.819** |

**Paper-style pseudo-hit rate (pHR @ 10% tolerance, 3 independent raters):**

| Rater | COMMON16 Paired (This Pipeline) | COMMON16 Paired (Chondrometrics) | ALL20 (This Pipeline) |
|---|---:|---:|---:|
| Rater 1 | 0.9011 | 0.7136 | 0.8987 |
| Rater 2 | 0.9074 | 0.6994 | 0.9234 |
| Rater 3 | 0.8900 | 0.7057 | 0.9032 |
| **3-Rater Mean** | **0.8995** | **0.7062** | **0.9084** |

*(The original CartiMorph publication reports ~0.85 pHR at 10% tolerance.)*

**External comparison vs. Chondrometrics/POMA (4 aggregate compartments, `n = 316`, uncalibrated):**

| Metric | Pearson *r* | Spearman *ρ* | CCC |
|---|---:|---:|---:|
| **Volume (mm³)** | 0.858 | 0.811 | 0.830 |
| **Mean Thickness (mm)** | 0.792 | 0.787 | 0.264 |
| **Surface Area cAB (mm²)** | 0.646 | 0.651 | 0.445 |
| **FCL (%)** | 0.573 | 0.347 | 0.291 |

#### Running Validation Scripts

```bash
python validation/compare_chondrometrics.py \
  --root registrations \
  --chondrometrics /path/to/Chondrometrics_AllMetrics_with_CMT-ID.csv \
  --out validation_out/chondrometrics

python validation/compare_fcl_paper_phr.py \
  --root registrations \
  --mapping /path/to/Chondrometrics_AllMetrics_with_CMT-ID.csv \
  --rater1 /path/to/FCLgrading_rater1.xlsx \
  --rater2 /path/to/FCLgrading_rater2.xlsx \
  --rater3 /path/to/FCLgrading_rater3.xlsx \
  --out validation_out/paper_phr
```

---

## Known Limitations

- **Severe-lesion FCL compression**: While overall specificity and multi-rater pHR are strong, predicted FCL values in some severe OA lesions can be compressed toward lower percentages compared with visual grading. More aggressive denuded-surface expansion degrades specificity on healthy (`0%` FCL) regions, so the current pipeline preserves balanced specificity and overall pHR.
- **Template laterality**: Separate right-knee (`KL0_R`) and left-knee (`KL0_L`) healthy templates should be built and used rather than mixing sides into a single template.

---

## Data & Model Availability

Subject-level MRI scans, segmentation masks, trained nnU-Net weights, human-rater spreadsheets, and Chondrometrics/POMA tables are not redistributed in this repository due to data-use agreements:

- **OAI / OAI-ZIB / OAIZIB-CM datasets**: Obtain from the [Osteoarthritis Initiative (OAI)](https://nda.nih.gov/oai/) and [CartiMorph](https://github.com/YongchengYAO/CartiMorph) release pages under their respective data-use terms.
- **uniGradICON weights**: Downloaded automatically by the `unigradicon` package on first run.

---

## Citation & Acknowledgements

This system builds upon **nnU-Net**, **uniGradICON**, and **CartiMorph**. If you use this repository in your research, please cite:

```bibtex
@article{isensee2021nnu,
  title   = {nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation},
  author  = {Fabian Isensee and Paul F. Jaeger and Simon A. A. Kohl and Jens Petersen and Klaus H. Maier-Hein},
  journal = {Nature Methods},
  volume  = {18},
  number  = {2},
  pages   = {203--211},
  year    = {2021},
  doi     = {10.1038/s41592-020-01008-z}
}
```

```bibtex
@inproceedings{tian2024unigradicon,
  title     = {uniGradICON: A Foundation Model for Medical Image Registration},
  author    = {Lin Tian and Hastings Greer and Roland Kwitt and Fran{\c{c}}ois-Xavier Vialard and Ra{\'u}l San Jos{\'e} Est{\'e}par and Sylvain Bouix and Richard Rushmore and Marc Niethammer},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2024}
}
```

```bibtex
@article{YAO2024103035,
  title   = {CartiMorph: A framework for automated knee articular cartilage morphometrics},
  journal = {Medical Image Analysis},
  author  = {Yongcheng Yao and Junru Zhong and Liping Zhang and Sheheryar Khan and Weitian Chen},
  volume  = {91},
  pages   = {103035},
  year    = {2024},
  doi     = {10.1016/j.media.2023.103035}
}
```

Upstream projects:
- [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet)
- [uniGradICON](https://github.com/uncbiag/uniGradICON)
- [CartiMorph](https://github.com/YongchengYAO/CartiMorph) & [CartiMorph-Toolbox](https://github.com/YongchengYAO/CartiMorph-Toolbox)

---

## License

This project is released under the **Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](LICENSE))** license, consistent with the upstream CartiMorph license. Third-party dependencies (`nnunetv2`, `unigradicon`, `PyTorch`, etc.) remain subject to their respective licenses.

This is an independent academic implementation and is not officially affiliated with or endorsed by the original nnU-Net, uniGradICON, or CartiMorph authors.
