# Knee MRI Quantitative Analysis System: Multi-View nnU-Net v2 Segmentation, Bone-Driven uniGradICON Registration, and GPU 20-Subregion Cartilage Morphometrics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![Validation: 103+79 Knees](https://img.shields.io/badge/Validated-103%20Unseen%20%2B%2079%20Multi--Rater-0f766e.svg)](#4-experimental-results)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

**English** | [简体中文](README_zh.md)

> **Research Technical Report & Open-Source Implementation** — An end-to-end **Python / CUDA** framework for automated 3D-DESS knee MRI tissue segmentation, anatomically decoupled bone-driven registration, and GPU-accelerated 20-subregion articular cartilage morphometrics for osteoarthritis (OA) quantification.
>
> *Disclaimer: For research use only. This software is not a medical device and is not intended for clinical diagnosis, treatment planning, or patient management.*

---

## Abstract

Quantitative measurement of articular cartilage thickness, volume, subchondral bone coverage, and full-thickness cartilage loss (FCL) across standardized anatomical subregions is foundational to osteoarthritis (OA) natural-history studies and disease-modifying clinical trials. However, widespread deployment remains hindered by three bottlenecks: (1) legacy MATLAB dependencies and semi-manual segmentation/parcellation workflows, (2) single-view segmentation boundary fragility—particularly distant 3D bone islands that destabilize downstream registration—and (3) intensity- or cartilage-driven deformable registration that inadvertently warps away pathological cartilage thinning and focal denudation.

To address these challenges, we present a fully automated, MATLAB-free **Python / CUDA** pipeline coupling **(i) multi-view `nnU-Net v2` probability ensembling (`2D + 3D Full-Res`)**, **(ii) zero-shot bone-driven `uniGradICON` registration** against an unbiased healthy (`KL=0`) population template where cartilage never participates in deformation, and **(iii) a GPU-accelerated analytical 20-subregion morphometrics engine**. Across **103 unseen OAIZIB-CM test knees** and **79 multi-rater external benchmark knees**:
- **Segmentation & Boundary Precision (`n = 103`)**: `2D+3D Ensemble` sweeps **30/30** per-class volumetric and surface metrics (`All-5 Mean DSC = 0.9241`, sub-voxel `ASSD = 0.223 mm`, `HD95 = 0.918 mm`, `NSD@1.0mm = 96.90%`), completely rescuing **4 catastrophic standalone `3D Full-Res` bone boundary failures (`61.5–80.4 mm → 0.73–1.01 mm` HD95)** and maintaining sub-voxel cartilage boundary accuracy (`ASSD = 0.238 mm`, `NSD@1mm = 96.23%`) even in end-stage `KL 3–4` OA.
- **Registration Reliability (`n = 103`)**: **103/103 (100.0%)** operational QC pass rate with `Femur Dice = 0.9808 ± 0.0032`, `Tibia Dice = 0.9753 ± 0.0050`, and `Bone Union ASSD = 0.337 ± 0.054 mm`.
- **Morphometric & Multi-Rater Fidelity**: Sweeps **4/4** 20-ROI morphometric metrics across `2,060` unseen regional pairs (`Thickness CCC = 0.921`, `Volume CCC = 0.994`, `cAB Area CCC = 0.997`, `FCL CCC = 0.788`), reaching **92% of the 3-radiologist inter-rater pHR ceiling** (`pHR@10% = 0.896` fully automated / `0.900` manual GT vs. `0.973` human–human and `0.706` Chondrometrics; **+19.0% absolute gain** over Chondrometrics).
- **Independent Clinical Generalization (`n = 98` balanced `KL 0–4`)**: Automated central-to-peripheral spatial thickness gradients (`grad_cMTC_vs_periMTC ρ = −0.613, q = 2.1×10⁻⁹`; `grad_ccMFC_vs_periMFC ρ = −0.593, q = 6.9×10⁻⁹`) and anterior-lateral femoral remodeling (`rel_aLFC_Th ρ = +0.565`) track monotonically across `KL 0 → 4`, yielding **`AUC = 0.958 ± 0.036`** (`KL ≥ 3`) in nested 5-fold cross-validation.

![Knee MRI Analysis System Pipeline Overview](assets/pipeline_overview.png)

---

## Table of Contents

- [1. Introduction & Design Principles](#1-introduction--design-principles)
- [2. Methodology & Mathematical Formulation](#2-methodology--mathematical-formulation)
- [3. Cohorts & Three-Tier Decoupled Validation Protocol](#3-cohorts--three-tier-decoupled-validation-protocol)
- [4. Experimental Results](#4-experimental-results)
  - [4.1 Stage 1: Segmentation & Boundary Precision Benchmark (n = 103)](#41-stage-1-segmentation--boundary-precision-benchmark-n--103)
  - [4.2 Stage 2: Three-Tier Bone-Driven Registration QC (n = 82 / 79 / 103)](#42-stage-2-three-tier-bone-driven-registration-qc-n--82--79--103)
  - [4.3 Stage 3: End-to-End 20-ROI Morphometrics Consistency (n = 103, 2,060 ROIs)](#43-stage-3-end-to-end-20-roi-morphometrics-consistency-n--103-2060-rois)
  - [4.4 Stage 4: Multi-Rater Human Ceiling & Stratified Sensitivity (n = 79)](#44-stage-4-multi-rater-human-ceiling--stratified-sensitivity-n--79)
  - [4.5 Stage 5: OA (KL 0–4) Spatial Biomarkers & Automated Clinical Reporting](#45-stage-5-oa-kl-04-spatial-biomarkers--automated-clinical-reporting)
- [5. Implementation, Runtime & Reproducibility](#5-implementation-runtime--reproducibility)
- [6. Discussion, Failure-Mode Analysis & Limitations](#6-discussion-failure-mode-analysis--limitations)
- [7. Data Availability, Citation & License](#7-data-availability-citation--license)

---

## 1. Introduction & Design Principles

Knee osteoarthritis progresses heterogeneously across distinct weight-bearing and non-weight-bearing femoral and tibial subregions. Whole-joint average thickness frequently obscures focal medial excavation paired with peripheral sparing or lateral remodeling. Designing a trustworthy fully automated 20-subregion system requires solving three tightly coupled geometric problems:

1. **Boundary-Safe Tissue Segmentation**: Sub-millimeter cartilage thickness (~1.5–3.0 mm) and bone-driven registration are disproportionately sensitive to surface boundary errors and isolated false-positive bone islands, even when volumetric Dice appears high. Combining `2D` in-plane sagittal precision (`0.365 mm` spacing) with `3D Full-Res` cross-slice continuity (`0.70 mm` slice thickness) resolves both thin-cartilage fragmentation and 3D bone tail outliers.
2. **Pathology-Preserving Bone-Driven Registration**: To quantify full-thickness cartilage loss (FCL), the expected healthy total subchondral bone surface (`tAB`) must be transferred from an anatomical atlas without distorting the subject's diseased cartilage. Restricting deformable optimization strictly to physically dilated **femoral and tibial bone masks** ensures that focal denudation and osteoarthritic thinning are preserved rather than warped away.
3. **Parameter-Free Analytical 20-ROI Morphometrics**: Computing surface reconstruction, normal-projected thickness, `tAB`/`cAB`/`dAB` areas, and physical volumes via closed-form GPU geometry—with zero empirical rescaling or regression calibration against external software—ensures interpretability and cross-cohort reproducibility.

---

## 2. Methodology & Mathematical Formulation

<details>
<summary>Mermaid System Dataflow</summary>

```mermaid
flowchart LR
    A["Subject 3D-DESS MRI"] --> B["Stage 1: Multi-View Segmentation<br/>nnU-Net v2 (-f all)<br/>2D / 3D Full-Res / 3D Cascade + Ensemble"]
    B --> C["6-Class Knee Mask<br/>(Femur, FC, Tibia, MTC, LTC)"]
    T["Frozen Healthy KL=0 Template<br/>build_kl0_template.py (n=82 KL=0)"] --> D["Stage 2: Bone-Driven Registration<br/>register_unigradicon.py<br/>(Femur + Tibia +4 mm ROI only)"]
    A --> D
    C --> D
    D --> E["Warped Template Seg<br/>+ Bone Registration QC"]
    C --> F["Stage 3: GPU 20-ROI Morphometrics<br/>morphology_gpu.py"]
    E --> F
    F --> G["MorphQuant.csv (20 ROIs × 4)<br/>MorphQuant_Compartments.csv<br/>FCL_Areas.csv"]
```

</details>

### Stage 1 — Multi-View nnU-Net v2 Segmentation (`segment_nnunet.py`)
Single-channel sagittal 3D-DESS MRI volumes (`0.365 × 0.365 × 0.70 mm³`, `160 × 384 × 384`) are segmented into 6 anatomical labels (`0: Background`, `1: Femur`, `2: Femoral Cartilage [FC]`, `3: Tibia`, `4: Medial Tibial Cartilage [MTC]`, `5: Lateral Tibial Cartilage [LTC]`) using `nnUNetv2_predict` (`-f all`) across `2d`, `3d_fullres`, and optional `3d_cascade_fullres`, followed by per-case voxelwise probability ensembling (`nnUNetv2_ensemble`) with automatic temporary `.npz` cleanup.

### Stage 2 — Unbiased Healthy (`KL=0`) Template & Bone-Driven `uniGradICON` Registration
- **Healthy Template Construction (`build_kl0_template.py`)**: Side-specific population templates (`KL0_R` / `KL0_L`) are built strictly from healthy `KL=0` knees in the development pool via 2-iteration groupwise bone-driven registration (`82` healthy right knees; iteration `1 → 2` converges to `Bone Union Dice = 0.9935`, `ASSD = 0.102 mm`) and permanently frozen prior to evaluation.
- **Bone-Driven Subject Registration (`register_unigradicon.py`)**: Using zero-shot pretrained `uniGradICON` (zero fine-tuning), subject and template intensities are masked strictly to the union of femoral and tibial bones dilated by `4.0 mm` in physical space. Cartilage labels are excluded from deformation optimization. The resulting diffeomorphic field warps the healthy template label map into subject space via nearest-neighbor interpolation, providing both the expected healthy subchondral bone domain (`tAB`) and consistent anatomical axes for 20-ROI parcellation.

### Stage 3 — GPU 20-Subregion Cartilage Morphometrics (`morphology_gpu.py`)
Subject masks and warped healthy template segmentations are parcellated into the standard CartiMorph 20 subregions:
- **Medial Femoral (MFC)**: `aMFC`, `ecMFC`, `ccMFC`, `icMFC`, `pMFC`
- **Lateral Femoral (LFC)**: `aLFC`, `ecLFC`, `ccLFC`, `icLFC`, `pLFC`
- **Medial Tibial (MTC)**: `aMTC`, `eMTC`, `pMTC`, `iMTC`, `cMTC`
- **Lateral Tibial (LTC)**: `aLTC`, `eLTC`, `pLTC`, `iLTC`, `cLTC`

For each subregion $r \in \{1, \dots, 20\}$ (and directly over merged union-domain compartments `MTC`, `cMFC`, `LTC`, `cLFC`), four physical biomarkers are computed on CUDA:

$$\text{Volume}_r = N_r \cdot s_x s_y s_z \quad (\text{mm}^3), \qquad \text{cAB}_r = \sum_{v \in \mathcal{S}^{\text{cov}}_r} A(v) \quad (\text{mm}^2)$$

$$\text{FCL}_r = 100 \times \frac{\text{dAB}_r}{\text{tAB}_r} = 100 \times \frac{\text{tAB}_r - \text{cAB}_r}{\text{tAB}_r} \quad (\%), \qquad \overline{T}_r = \frac{1}{|\mathcal{S}^{\text{tAB}}_r|} \sum_{v \in \mathcal{S}^{\text{tAB}}_r} T(v) \quad (\text{mm})$$

where $\text{tAB}_r$ is the reconstructed total subchondral bone surface area independent of observed cartilage loss, $\text{dAB}_r$ is denuded bone area, and denuded vertices $v \notin \mathcal{S}^{\text{cov}}_r$ contribute $T(v) = 0\text{ mm}$ to $\overline{T}_r$.

### Stage 4 — Derived Spatial OA Biomarkers
To capture focal weight-bearing excavation and compensatory remodeling independent of individual joint size, we define interpretable intra-knee spatial contrasts:
- **Central-to-Peripheral Thickness Gradients**: $\text{grad\_cMTC\_vs\_periMTC} = \overline{T}_{\text{cMTC}} - \frac{1}{4}(\overline{T}_{\text{aMTC}} + \overline{T}_{\text{eMTC}} + \overline{T}_{\text{pMTC}} + \overline{T}_{\text{iMTC}})$ and $\text{grad\_ccMFC\_vs\_periMFC} = \overline{T}_{\text{ccMFC}} - \frac{1}{4}(\overline{T}_{\text{aMFC}} + \overline{T}_{\text{ecMFC}} + \overline{T}_{\text{icMFC}} + \overline{T}_{\text{pMFC}})$.
- **Normalized Subregional Ratios**: $\text{rel\_aLFC\_Th} = \overline{T}_{\text{aLFC}} / \overline{T}_{\text{FC}}$ and $\text{rel\_ccMFC\_Th} = \overline{T}_{\text{ccMFC}} / \overline{T}_{\text{FC}}$.
- **Femoral Spatial Dispersion**: $\text{thick\_cv\_FC} = \text{SD}(\overline{T}_{1..10}) / \text{Mean}(\overline{T}_{1..10})$ across the 10 femoral ROIs.

---

## 3. Cohorts & Three-Tier Decoupled Validation Protocol

Evaluations use the **OAIZIB-CM** dataset (`507` 3D-DESS knees: `404` official development pool + `103` official held-out test set) under a **three-tier decoupled validation design** that isolates each module's validity:

| Cohort / Split | $n$ | Reference Standards Available | Overlap with `KL0_R` Template ($n=82$) | Validation Role |
|---|---:|---|---:|---|
| **Template Build Pool (`KL=0`)** | 82 | Manual 6-class masks | 82 / 82 | Iterative construction & freezing of unbiased healthy template (`iter 1→2` Dice `0.9935`) |
| **Multi-Rater External Benchmark Cohort** | 79 | 3 independent radiologist FCL gradings (`0–10`, 20 ROIs) + Chondrometrics/POMA + KL | 2 / 79 (2.5%, both `KL=0`; 0 `KL 1–4`) | **Tier 1**: Zero-training validation of registration + analytical geometry engine against human inter-rater ceiling & commercial software (plus stratified sensitivity on the 14 unseen test cases) |
| **Independent Held-Out Test Cohort** | 103 | Manual 3D 6-class masks (`labelsTs`, `2,060` ROIs) + independent X-ray KL `0–4` (`n=98`) | **0 / 103 (0.0%)** | **Tier 2**: End-to-end unseen segmentation boundary precision, registration QC, & 20-ROI morphometric fidelity<br>**Tier 3**: Cross-modality independent clinical endpoint (`KL 0–4`) staging |

Because `uniGradICON` is used **zero-shot (no fine-tuning)** and `morphology_gpu.py` is **100% parameter-free analytical geometry**, the three tiers form a closed validation chain:
1. **Tier 1** establishes that the registration + geometric engine closely matches the 3-radiologist ceiling (`pHR@10% = 0.900–0.908`, verified identically on the 14 unseen cases within the 79-case benchmark).
2. **Tier 2** proves on **103 completely unseen knees (`2,060` ROIs)** that automated `2D+3D Ensemble` masks reproduce the expert-mask morphometric outputs with sub-voxel surface accuracy and `100%` registration QC pass.
3. **Tier 3** confirms clinical validity against an **independent imaging modality (radiographic X-ray KL `0–4`, `n = 98` balanced unseen knees)** that no component of the MRI pipeline ever observed.

---

## 4. Experimental Results

### 4.1 Stage 1: Segmentation & Boundary Precision Benchmark (`n = 103`)

Following the **Metrics Reloaded** (*Nature Methods*, 2024) evaluation protocol, all `103` unseen test knees (`oaizib_405`–`oaizib_507`) were evaluated across all 5 anatomical classes using volumetric overlap (**DSC**, **IoU**), physical-space boundary errors (**ASSD**, symmetric **HD95** = $\max(P_{95}(P \to G), P_{95}(G \to P))$), and surface agreement tolerances (**NSD @ 1.0 mm**, **NSD @ 0.5 mm**).

![103-Case Independent Segmentation and Boundary Precision Benchmark](assets/seg_boundary_benchmark.png)

**Table 1. Full 103-Case Unseen Test Set Segmentation & Boundary Metrics (Mean ± SD):**

| Structure | Model | DSC ↑ | IoU ↑ | ASSD (mm) ↓ | HD95 (mm) ↓ | NSD@1.0mm (%) ↑ | NSD@0.5mm (%) ↑ | RVD (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Femur** | 2D U-Net | 0.9855 ± 0.0028 | 0.9714 | 0.237 ± 0.054 | 0.800 ± 0.142 | 97.52 | 80.61 | −0.48 |
| | 3D Full-Res | 0.9827 ± 0.0175 | 0.9666 | 0.725 ± 2.788 | 2.879 ± 12.263 | 96.74 | 80.36 | +0.08 |
| | **2D+3D Ensemble** | **0.9863 ± 0.0026** | **0.9729** | **0.223 ± 0.050** | **0.759 ± 0.079** | **98.03** | **81.88** | −0.51 |
| **Tibia** | 2D U-Net | 0.9870 ± 0.0031 | 0.9744 | 0.208 ± 0.058 | 0.776 ± 0.170 | 97.63 | 85.71 | +0.13 |
| | 3D Full-Res | 0.9869 ± 0.0060 | 0.9743 | 0.447 ± 1.453 | 1.362 ± 5.983 | 97.27 | 86.09 | +0.25 |
| | **2D+3D Ensemble** | **0.9879 ± 0.0030** | **0.9761** | **0.195 ± 0.058** | **0.736 ± 0.147** | **97.99** | **87.05** | +0.13 |
| **FC** | 2D U-Net | 0.9012 ± 0.0302 | 0.8215 | 0.241 ± 0.062 | 0.930 ± 0.280 | 96.47 | 85.80 | +0.61 |
| | 3D Full-Res | 0.8955 ± 0.0258 | 0.8117 | 0.256 ± 0.052 | 0.937 ± 0.298 | 96.56 | 85.33 | +0.96 |
| | **2D+3D Ensemble** | **0.9047 ± 0.0289** | **0.8272** | **0.232 ± 0.058** | **0.891 ± 0.267** | **96.84** | **86.69** | +0.59 |
| **MTC** | 2D U-Net | 0.8530 ± 0.0508 | 0.7470 | 0.243 ± 0.126 | 1.141 ± 0.887 | 95.66 | 87.21 | −0.74 |
| | 3D Full-Res | 0.8607 ± 0.0459 | 0.7582 | 0.230 ± 0.089 | 1.064 ± 0.755 | 96.13 | 88.13 | −0.88 |
| | **2D+3D Ensemble** | **0.8613 ± 0.0475** | **0.7593** | **0.228 ± 0.111** | **1.052 ± 0.819** | **96.23** | **88.21** | **−0.29** |
| **LTC** | 2D U-Net | 0.8767 ± 0.0398 | 0.7827 | 0.244 ± 0.065 | 1.222 ± 0.560 | 95.14 | 87.08 | +1.96 |
| | 3D Full-Res | 0.8753 ± 0.0412 | 0.7805 | 0.249 ± 0.072 | 1.221 ± 0.497 | 94.91 | 86.50 | +3.10 |
| | **2D+3D Ensemble** | **0.8805 ± 0.0396** | **0.7887** | **0.235 ± 0.065** | **1.154 ± 0.517** | **95.42** | **87.36** | +2.76 |
| **Cartilage Mean** | 2D U-Net | 0.8770 ± 0.0324 | 0.7837 | 0.243 ± 0.063 | 1.098 ± 0.418 | 95.76 | 86.69 | +0.61 |
| | 3D Full-Res | 0.8772 ± 0.0306 | 0.7835 | 0.245 ± 0.053 | 1.074 ± 0.370 | 95.87 | 86.65 | +1.06 |
| | **2D+3D Ensemble** | **0.8821 ± 0.0313** | **0.7917** | **0.232 ± 0.058** | **1.032 ± 0.389** | **96.17** | **87.42** | +1.02 |
| **All-5 Mean** | 2D U-Net | 0.9207 ± 0.0198 | 0.8594 | 0.235 ± 0.050 | 0.974 ± 0.274 | 96.49 | 85.28 | +0.30 |
| | 3D Full-Res | 0.9202 ± 0.0197 | 0.8583 | 0.381 ± 0.764 | 1.492 ± 3.291 | 96.32 | 85.28 | +0.70 |
| | **2D+3D Ensemble** | **0.9241 ± 0.0191** | **0.8648** | **0.223 ± 0.047** | **0.918 ± 0.247** | **96.90** | **86.24** | +0.54 |

Key boundary findings:
- **Complete 30/30 Sweep**: `2D+3D Ensemble` ranks **#1 across every single class and every volumetric/boundary metric**, beating standalone `2D` in `99/103` knees on All-5 ASSD (*p* = 2.4×10⁻¹⁸) and `92/103` on Cartilage DSC (*p* = 1.1×10⁻¹⁴), and beating standalone `3D Full-Res` in `95/103` knees on All-5 ASSD (*p* = 4.1×10⁻¹⁷) and `72/103` on Cartilage DSC (*p* = 1.7×10⁻⁶).
- **Rescue of Catastrophic 3D Bone Boundary Outliers**: Standalone `3D Full-Res` suffers from 4 severe distant bone boundary outliers (`oaizib_476` Femur `HD95 = 80.43 mm`, `oaizib_435` Femur `72.26 mm` & Tibia `61.47 mm`, `oaizib_418` Femur `66.64 mm`), which would jeopardize bone-driven registration. `2D+3D Ensemble` **eliminates 100% of bone outliers** (`0.73–1.01 mm` HD95 on all 4 rescued structures), cutting Femur HD95 SD by **155×**.
- **2D vs. 3D Physical Complementarity**: `2D` excels on curved femoral cartilage (`FC DSC 0.9012` vs `3D 0.8955`) due to high in-plane sagittal resolution (`0.365 mm`), whereas `3D Full-Res` excels on thin medial tibial cartilage (`MTC DSC 0.8607` vs `2D 0.8530`) via cross-slice context; ensembling combines both advantages.
- **KL 0–4 Stratified Boundary Stability (`n = 98` with KL)**: Ensemble cartilage boundary precision remains virtually invariant from healthy/doubtful to severe OA (`KL 0–1`: `ASSD = 0.235 mm`, `NSD@1mm = 95.91%`; `KL 2`: `0.216 mm`, `96.44%`; `KL 3–4`: `0.238 mm`, `96.23%`; all below a single in-plane voxel of `0.365 mm`).

---

### 4.2 Stage 2: Three-Tier Bone-Driven Registration QC (`n = 82 / 79 / 103`)

**Table 2. Bone-Driven `uniGradICON` Registration Quality Control Across All Cohorts:**

| Registration Tier | $n$ | Operational QC Pass | Femur Dice | Tibia Dice | Bone Union ASSD (mm) | Bone Union HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| **Healthy Template Build (`KL0_R`)** | 82 | **82 / 82 (100.0%)** | `0.9833 ± 0.0013` | `0.9837 ± 0.0019` | `0.266 ± 0.020` | `0.771 ± 0.046` |
| **Multi-Rater Cohort** | 79 | **78 / 79 (98.7%)** *(1 borderline Tibia Dice `0.9375`)* | `0.9784 ± 0.0044` | `0.9729 ± 0.0070` | `0.375 ± 0.078` | `1.139 ± 0.309` |
| **Independent Held-Out Test Set** | **103** | **103 / 103 (100.0%)** | **`0.9808 ± 0.0032`** | **`0.9753 ± 0.0050`** | **`0.337 ± 0.054`** | **`0.987 ± 0.207`** |
| **All Unique Knees Combined** | **168** | **167 / 168 (99.4%)** | `0.9799 ± 0.0040` | `0.9744 ± 0.0061` | `0.351 ± 0.069` | `1.048 ± 0.271` |

Unseen test-set bone alignment (`Femur Dice = 0.9808`, `ASSD = 0.337 mm`, sub-voxel relative to `0.365 mm` in-plane spacing) matches the `KL0_R` template source cohort (`0.9833`), confirming strong anatomical generalization without template bias.

---

### 4.3 Stage 3: End-to-End 20-ROI Morphometrics Consistency (`n = 103`, `2,060` ROIs)

Evaluated across the complete **103 unseen test knees (`103 × 20 = 2,060` regional pairs)** comparing automated segmentation-to-morphology outputs against manual ground-truth masks under the same frozen template registration:

![103-Case Independent Test Cohort Validation and Balanced KL 0-4 Generalization](assets/test103_independent_benchmark.png)

**Table 3. 103-Case Unseen Test Set Segmentation-to-Morphometrics Consistency (`n = 2,060` ROIs):**

| Metric | Model | Bias | MAE ↓ | RMSE ↓ | Pearson *r* ↑ | CCC ↑ | Paired Wilcoxon vs. Ensemble |
|---|---|---:|---:|---:|---:|---:|---|
| **Mean Thickness (mm)** | 2D U-Net | +0.0001 | 0.171 | 0.244 | 0.9175 | 0.9168 | *p* = 0.017 (Ensemble wins) |
| | 3D Full-Res | +0.0081 | 0.183 | 0.262 | 0.9058 | 0.9052 | *p* = 0.00077 (Ensemble wins) |
| | **2D+3D Ensemble** | +0.0012 | **0.169** | **0.238** | **0.9217** | **0.9209** | **#1 Best** |
| **Volume (mm³)** | 2D U-Net | −0.36 | 78.31 | 127.83 | 0.9931 | 0.9931 | *p* = 0.0011 (Ensemble wins) |
| | 3D Full-Res | +3.96 | 80.96 | 132.84 | 0.9926 | 0.9925 | *p* = 6.7×10⁻⁵ (Ensemble wins) |
| | **2D+3D Ensemble** | +1.11 | **74.84** | **121.24** | **0.9938** | **0.9938** | **#1 Best** |
| **Surface Area cAB (mm²)** | 2D U-Net | +4.26 | 24.83 | 42.33 | 0.9965 | 0.9964 | *p* = 0.024 (Ensemble wins) |
| | 3D Full-Res | +0.42 | 24.84 | 43.68 | 0.9962 | 0.9962 | *p* = 0.094 (Ensemble leads) |
| | **2D+3D Ensemble** | +3.81 | **23.98** | **41.26** | **0.9966** | **0.9966** | **#1 Best** |
| **FCL (%)** | 2D U-Net | +0.29 | 1.302 | 3.299 | 0.7790 | 0.7772 | *p* = 0.032 (Ensemble wins) |
| | 3D Full-Res | +0.46 | 1.367 | 3.425 | 0.7738 | 0.7706 | *p* = 0.110 (Ensemble leads) |
| | **2D+3D Ensemble** | +0.30 | **1.276** | **3.216** | **0.7900** | **0.7881** | **#1 Best** |

**`2D+3D Ensemble`** sweeps **all 4 downstream morphometric metrics** (`MAE`, `RMSE`, Pearson *r*, and `CCC`), confirming that Stage 1 boundary accuracy directly translates into superior Stage 3 quantitative biomarkers.

---

### 4.4 Stage 4: Multi-Rater Human Ceiling & Stratified Sensitivity (`n = 79`)

Evaluated against three independent human FCL raters (`0–10` grading scale, mapped to `grade × 10%`) and commercial Chondrometrics/POMA software across `79` knees (`COMMON16_PAIRED`: `1,264` ROI pairs; `ALL20`: `1,580` ROI pairs). Full per-rater tables are provided in [docs/VALIDATION.md](docs/VALIDATION.md).

![Multi-Rater Validation and OA Spatial Biomarker Discovery](assets/validation_kl_discovery.png)

**Table 4. Human Inter-Rater Ceiling vs. Automated Pipeline (`COMMON16_PAIRED`, `n = 1,264`):**

| Evaluator | pHR @ 10% ↑ | ±1 Grade ↑ | MAE (grades) ↓ | QWK ↑ |
|---|---:|---:|---:|---:|
| **Human vs. Human (Inter-Rater Ceiling, 3 pairs)** | **0.973** | **97.3%** | **0.196** | **0.953** |
| **This Pipeline — Manual GT Seg (vs. 3 Raters)** | **0.900** *(vs. Median: 0.904)* | **93.1%** | **0.388** | **0.810** |
| **This Pipeline — Auto `2D+3D Ensemble` (vs. 3 Raters)** | **0.896** *(vs. Median: 0.901)* | **92.5%** | **0.456** | **0.747** |
| Chondrometrics / POMA (vs. 3 Raters) | 0.706 *(vs. Median: 0.710)* | 74.9% | 1.296 | 0.432 |

- **ALL20 Full-Subregion Agreement (`n = 1,580`)**: Manual GT reaches **`0.908`** 3-rater mean `pHR@10%` (`0.916` vs. Median Rater, `94.4%` within ±1 grade, `MAE = 0.32` grades, `QWK = 0.819`); fully automated `2D+3D Ensemble` reaches **`0.905`** (`0.914` vs. Median Rater, `93.9%` within ±1 grade, `QWK = 0.757`) — achieving **92% of the human inter-rater pHR ceiling**, **+19.0% absolute gain** over Chondrometrics (`0.706`), and surpassing the ~`0.85` reference reported in the original CartiMorph publication.
- **Stratified Unseen-Subset Sensitivity Check (`65` Dev-Split vs. `14` Unseen Test-Split Knees within the 79-Case Benchmark)**: On the `14` knees completely unseen by `nnU-Net` and the `KL0_R` template, fully automated `2D+3D Ensemble` achieves **`pHR@10% = 0.8973`** (`COMMON16`) and **`0.9071`** (`ALL20`), matching or slightly exceeding the `65`-case subset (`0.8952` / `0.9046`) and outperforming Chondrometrics (`0.6622` on those 14 knees) by **+23.5%**.
- **Uncalibrated External Agreement vs. Chondrometrics/POMA (`4` aggregate compartments, `n = 316`)**: Volume `r = 0.858, CCC = 0.830`; Mean Thickness `r = 0.792, ρ = 0.787`; Surface Area cAB `r = 0.646, ρ = 0.651`; FCL `r = 0.573`.

---

### 4.5 Stage 5: OA (`KL 0–4`) Spatial Biomarkers & Automated Clinical Reporting

![Real 3D Cartilage Degeneration Progression Across KL Grades 0 to 4](assets/kl_3d_progression.png)

Fully automated **`2D+3D Ensemble`** 20-ROI biomarkers were evaluated on the **balanced independent unseen test cohort (`n = 98` with X-ray KL labels: `KL0=21, KL1=12, KL2=22, KL3=28, KL4=15`)** and cross-checked against the 79-case multi-rater/Chondrometrics cohort.

**Table 5. Top Automated `2D+3D Ensemble` Biomarkers on the Independent Balanced `KL 0–4` Cohort (`n = 98`):**

| Feature | Type | Spearman *ρ* | BH-FDR *q* | Partial *ρ* (Age/BMI/Sex) | Median `KL0 → KL3 → KL4` | AUC (`KL ≥ 3`) | AUC (`KL ≥ 2`) |
|---|---|---:|---:|---:|---|---:|---:|
| **`grad_cMTC_vs_periMTC`** | Spatial Derived | **−0.613** | 2.1×10⁻⁹ | −0.563 | `+0.84 → +0.52 → +0.19 mm` | **0.893** | **0.778** |
| **`grad_ccMFC_vs_periMFC`** | Spatial Derived | **−0.593** | 6.9×10⁻⁹ | **−0.614** | `+0.19 → −0.41 → −0.83 mm` | 0.877 | 0.733 |
| **`rel_aLFC_Th`** | Spatial Derived | **+0.565** | 4.9×10⁻⁸ | +0.516 | `1.04 → 1.12 → 1.21` | 0.835 | 0.703 |
| **`rel_ccMFC_Th`** | Spatial Derived | **−0.537** | 3.1×10⁻⁷ | −0.564 | `1.10 → 0.93 → 0.75` | 0.846 | 0.716 |
| **`ccMFC_Th`** | Raw 20-ROI | **−0.505** | 2.5×10⁻⁶ | −0.556 | `3.28 → 2.85 → 2.15 mm` | 0.841 | 0.674 |
| **`cMTC_Th`** | Raw 20-ROI | **−0.461** | 3.3×10⁻⁵ | −0.440 | `3.01 → 2.75 → 2.55 mm` | 0.797 | 0.693 |
| **`ccMFC_FCL`** | Raw 20-ROI | **+0.400** | 4.7×10⁻⁴ | +0.347 | Right-tail progression | 0.605 | 0.569 |
| **`cMTC_FCL`** | Raw 20-ROI | **+0.392** | 6.4×10⁻⁴ | +0.360 | Right-tail progression | 0.593 | 0.562 |
| **`aLFC_Vol`** | Raw 20-ROI | **+0.354** | 0.0025 | +0.238 | `3213 → 3843 → 4063 mm³` | 0.707 | 0.665 |

**Table 6. Independent 98-Knee Nested 5-Fold Cross-Validation OA Staging (ROC-AUC):**

| Clinical Task | Demographics Baseline (Age/BMI/Sex) | Auto `2D+3D Ensemble` (Raw 80) | Auto `2D+3D Ensemble` (Derived Spatial) | Manual GT (All Features) |
|---|---:|---:|---:|---:|
| **Moderate–Severe OA (`KL ≥ 3 vs 0–2`, 43 vs 55)** | 0.715 ± 0.075 | 0.926 ± 0.043 | **0.958 ± 0.036** | 0.953 ± 0.039 |
| **Radiographic OA (`KL ≥ 2 vs 0–1`, 65 vs 33)** | 0.718 ± 0.122 | 0.785 ± 0.078 | **0.802 ± 0.101** | 0.818 ± 0.096 |

Key clinical discoveries:
- **Monotonic Central-to-Peripheral Gradient Inversion (`KL 0 → 4`)**: Healthy cartilage is thickest centrally (`+0.84 mm` in MTC, `+0.19 mm` in MFC); progressive medial weight-bearing wear steadily flattens and inverts both gradients (`+0.19 mm` and `−0.83 mm` at `KL 4`), outperforming any single raw subregion and driving automated **`AUC = 0.958`** for `KL ≥ 3`.
- **Medial Weight-Bearing Dominance & Anterior-Lateral Remodeling**: Medial weight-bearing subregions (`ccMFC`, `cMTC`) exhibit **7.6×** stronger thinning effect size than lateral weight-bearing subregions (`n = 79`), consistently paired with anterior-lateral femoral (`aLFC`) relative thickening/hypertrophy (`rel_aLFC_Th` `ρ = +0.565` in `n = 98` and `+0.547` in `n = 79`).
- **Cross-Software Replication & Confounder Independence**: Femoral spatial heterogeneity (`thick_cv_FC`: `ρ = +0.548` in `n = 79`, `ρ = +0.323` in `n = 98`) independently replicates on commercial Chondrometrics outputs (`ρ = +0.720`), and all leading spatial biomarkers remain robust after adjusting for age, BMI, and sex (`|partial ρ| = 0.516 – 0.614`).

<details>
<summary>Automated One-Page Quantitative Knee MRI Clinical Report Sample (KL-4 OA)</summary>

![Automated One-Page Clinical Quantitative Knee MRI Report](assets/clinical_report_sample_kl4.png)

</details>

---

## 5. Implementation, Runtime & Reproducibility

### Computational Profile (Single NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM)
- **Stage 1 (`nnU-Net v2` `2D + 3D Full-Res` Ensemble)**: ~25–40 s/knee (GPU sliding-window inference + on-the-fly probability merge).
- **Stage 2 (`uniGradICON` Bone-Driven Registration + QC)**: ~15–20 s/knee (zero-shot forward pass + warp + bone Dice/ASSD/HD95 QC).
- **Stage 3 (`morphology_gpu.py` 20-ROI + 4-Compartment CUDA Engine)**: ~1.5–2.5 s/knee.
- **End-to-end throughput**: **< 1 minute per 3D knee MRI** on consumer 6 GB CUDA hardware.

### Repository Structure

```text
.
├── segment_nnunet.py                # nnU-Net v2 CLI inference (2d / 3d_fullres / 3d_cascade_fullres) & ensemble
├── build_kl0_template.py            # Iterative KL=0 healthy template builder (bone-driven uniGradICON)
├── register_unigradicon.py          # Bone-driven uniGradICON template-to-subject registration & QC
├── morphology_gpu.py                # GPU-accelerated 20-ROI cartilage morphometrics & FCL engine
├── surface_export.py                # Metric bone coverage VTP exporter (NIfTI RAS / mm)
├── thickness_export.py              # Per-face thickness & regional FCL VTP exporter
├── clinical_report.py               # Generic one-page A4 PDF/PNG report & spatial biomarker engine
├── kl_predictor.py                  # Pure-NumPy KL 0-4 ordinal grade predictor + feature contributions
├── train_kl_predictor.py            # Trainer exporting frozen models/kl_ordinal_v1.json
├── models/
│   └── kl_ordinal_v1.json           # Frozen cumulative ordinal KL logistic weights (OOF AUC≥3=0.946)
├── batch_morphology.py              # Batch registration + morphometrics runner
├── test_morphology_gpu.py           # Synthetic and unit regression test suite
├── requirements.txt                 # Core pipeline Python dependencies
├── app/
│   ├── server/                      # FastAPI backend wrapping root scripts (no duplicated code)
│   └── client/                      # PyQt5 + VTK desktop workstation (Knee MRI Studio)
├── tests/                           # Unit & FastAPI TestClient suites (export, report, API, helpers)
├── validation/
│   ├── compare_chondrometrics.py    # External comparison against Chondrometrics/POMA tables
│   └── compare_fcl_paper_phr.py     # Paper-style multi-rater FCL pHR evaluation
├── docs/
│   ├── VALIDATION.md                # Full quantitative validation ledger
│   └── UI_GUIDE.md                  # Desktop GUI & FastAPI server setup, API & offline demo guide
├── assets/                          # Publication-grade pipeline & benchmark figures
├── LICENSE                          # CC BY-NC 4.0 license
└── README_zh.md                     # Chinese technical report & documentation
```

### Installation

```bash
git clone https://github.com/zqcm76/Knee-MRI-Analysis-System.git
cd Knee-MRI-Analysis-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Requirements: Python **3.10+**, NVIDIA CUDA GPU (6 GB+ VRAM recommended), PyTorch with CUDA, `nnunetv2`, and `unigradicon`. Verify CLI tools with `nnUNetv2_predict --help`, `unigradicon-register --help`, and `unigradicon-warp --help`.

### Quick-Start CLI Workflow

#### 1. Segmentation (`nnU-Net v2`, `-f all`)

```bash
# Direct nnU-Net v2 CLI (2D, 3D Full-Res, or 3D Cascade)
nnUNetv2_predict -i /path/to/images -o /path/to/pred_2d -d 1 -c 2d -f all --save_probabilities
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d -d 1 -c 3d_fullres -f all --save_probabilities
nnUNetv2_ensemble -i /path/to/pred_2d /path/to/pred_3d -o /path/to/pred_ensemble -np 1

# Or use the disk-safe wrapper (auto-cleans temporary .npz probability maps; supports 3d_cascade_fullres)
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_ensemble \
  -d 1 -c 2d 3d_fullres -f all \
  --ensemble --keep-individual
```

#### 2. Healthy Template Construction (Optional, One-Time) & Bone-Driven Registration

```bash
# Build side-specific KL=0 template from development pool
python build_kl0_template.py \
  --manifest manifests/train.csv \
  --knee-side right \
  --out-dir templates/KL0_R \
  --iterations 2 \
  --bone-dilation-mm 4.0

# Register frozen template to a subject (+ optional immediate morphometrics)
python register_unigradicon.py \
  --fixed-image /path/to/subject_dess.nii.gz \
  --fixed-seg /path/to/subject_seg.nii.gz \
  --template-image templates/KL0_R/KL0_template_dess.nii.gz \
  --template-seg templates/KL0_R/KL0_template_seg.nii.gz \
  --out-dir /path/to/case_out \
  --bone-dilation-mm 4.0 \
  --io-iterations None \
  --run-morphology --knee-side right
```

#### 3. GPU 20-ROI Cartilage Morphometrics (Single Case or Batch)

```bash
# Single case (add --export-coverage-surfaces to export VTP meshes for the desktop viewer)
python morphology_gpu.py \
  --seg /path/to/subject_seg.nii.gz \
  --registration /path/to/case_out/warped_template_seg.nii.gz \
  --knee-side right \
  --output /path/to/case_out/MorphQuant.csv \
  --save-meta-json /path/to/case_out/MorphQuant_meta.json \
  --export-coverage-surfaces

# Batch mode (manifest columns: id,image,seg,knee_side)
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --template-root templates \
  --output-root registrations
```

Outputs per case: `MorphQuant.csv` (`4 metrics × 20 ROIs`), `MorphQuant_Compartments.csv` (`MTC`, `cMFC`, `LTC`, `cLFC` union-domain metrics), `FCL_Areas.csv` (`tAB`, `cAB`, `dAB`, `FCL`), `MorphQuant_meta.json`, `registration_qc.json`, and (with `--export-coverage-surfaces`) `{femur,tibia,bone}_coverage.vtp`, `{femur,tibia}_thickness.vtp`, plus manifests. Use `clinical_report.py` to generate a one-page A4 PDF/PNG summary report for any case.

#### 4. Desktop Visualization Workstation & API Server (`app/`)

An integrated **FastAPI + PyQt5/VTK** desktop application (`app/`) wraps the canonical root scripts with zero duplicated algorithm code, featuring:
- **`2D + 3D Full-Res` ensemble mode selection** with persistent `ModelCache`, in-memory probability ensembling, and automatic `/health` capability discovery (GPU/CPU, weights, templates);
- **Simplified 3D cartilage coverage view** (green covered cartilage / gray remaining bone; full `dAB` & FCL data preserved in heatmaps and reports), live opacity preview, 2D mouse-wheel slice scrolling, multi-color cartilage labels, and patient vs. template bone-contour overlays;
- **Interactive thickness & regional FCL heatmaps** with `vtkCellPicker` hover/click readouts and PNG screenshot export;
- **3-tab quantitative report dialog** (AI-inferred **KL 0–4 ordinal grade probabilities & top drivers**, OA spatial biomarkers, `KL=0` radar chart, sortable 20-ROI table, compartment & `tAB/cAB/dAB` audit, CSV / A4 PDF / PNG export) and **structured registration QC**;
- **Disk-persisted history & offline local case loader** for instant demos without a running server or GPU.

```bash
# Terminal 1: FastAPI backend
uvicorn app.server.server_app:app --host 127.0.0.1 --port 8000

# Terminal 2: PyQt5 + VTK desktop client
python -m app.client.launcher
```

See [docs/UI_GUIDE.md](docs/UI_GUIDE.md) for installation, environment variables, REST API reference, and offline demo instructions.

#### 5. Verification & Validation Scripts

```bash
python -m py_compile segment_nnunet.py build_kl0_template.py register_unigradicon.py \
  morphology_gpu.py surface_export.py thickness_export.py clinical_report.py \
  batch_morphology.py test_morphology_gpu.py \
  validation/compare_chondrometrics.py validation/compare_fcl_paper_phr.py

python test_morphology_gpu.py
python -m unittest discover -s tests -v
```

---

## 6. Discussion, Failure-Mode Analysis & Limitations

1. **Fragmented End-Stage Cartilage Boundary Edge Cases**: While overall cartilage boundary precision stays sub-voxel even in `KL 3–4` (`ASSD = 0.238 mm`, `NSD@1mm = 96.23%`), focal worst-case HD95 spikes occur in severe `KL 4` medial tibial compartments where extensive denudation leaves small, disconnected cartilage remnants (e.g., worst test case `oaizib_491`, `KL 4`, `MTC HD95 = 7.87 mm`, `DSC = 0.717`).
2. **Severe-Lesion FCL Compression Trade-Off**: Predicted FCL in extensive denuded lesions can be slightly compressed toward lower percentages compared with visual grading. More aggressive denuded-surface dilation degrades specificity on healthy (`0%` FCL) subregions, so the default parameterization prioritizes high specificity and overall multi-rater pHR.
3. **Domain & Laterality Scope**: Current quantitative benchmarks are evaluated on OAI 3D-DESS MRI (`3T`, sagittal `0.365 × 0.365 × 0.70 mm³`); separate side-specific templates (`KL0_R` vs. `KL0_L`) should always be used rather than mixing laterality. Future work includes multi-vendor / multi-sequence (e.g., 3D-SPACE, IW-TSE) domain adaptation, patellar cartilage extension, and longitudinal 12–48 month sensitivity-to-change (SRM) evaluation.

---

## 7. Data Availability, Citation & License

### Data & Model Availability
Subject-level MRI scans, segmentation masks, trained nnU-Net weights, human-rater spreadsheets, and Chondrometrics/POMA tables are not redistributed due to data-use agreements:
- **OAI / OAI-ZIB / OAIZIB-CM**: Available via the [Osteoarthritis Initiative (OAI)](https://nda.nih.gov/oai/) and [CartiMorph](https://github.com/YongchengYAO/CartiMorph).
- **uniGradICON weights**: Automatically downloaded by the `unigradicon` package on first run.

### Citation & Acknowledgements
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

@inproceedings{tian2024unigradicon,
  title     = {uniGradICON: A Foundation Model for Medical Image Registration},
  author    = {Lin Tian and Hastings Greer and Roland Kwitt and Fran{\c{c}}ois-Xavier Vialard and Ra{\'u}l San Jos{\'e} Est{\'e}par and Sylvain Bouix and Richard Rushmore and Marc Niethammer},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2024}
}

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

### License
Released under **Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](LICENSE))**, consistent with upstream CartiMorph. Third-party dependencies (`nnunetv2`, `unigradicon`, `PyTorch`) remain subject to their respective licenses. This is an independent academic implementation and is not officially affiliated with or endorsed by the original nnU-Net, uniGradICON, or CartiMorph authors.
