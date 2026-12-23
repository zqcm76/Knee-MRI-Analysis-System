# Comprehensive Quantitative Validation Ledger

## Pipeline Configuration & Verification

- **Segmentation**: nnU-Net v2 (`2d`, `3d_fullres`, `3d_cascade_fullres`, `-f all`, with per-case probability ensembling)
- **Registration**: Zero-shot bone-driven `uniGradICON` (`femur + tibia` ROI dilated `4.0 mm` in physical space; cartilage excluded from deformation optimization; nearest-neighbor label transport; frozen `KL0_R` template built from 82 healthy `KL=0` knees with `0/103` test overlap and `2/79` healthy overlap)
- **Morphometrics**: Parameter-free GPU-accelerated 20-ROI cartilage morphometrics (`Volume`, `cAB`, `FCL %`, zero-padded `Mean Thickness` over reconstructed `tAB`, plus direct union-domain compartments `MTC`, `cMFC`, `LTC`, `cLFC`)
- **Code Verification**: `python -m py_compile` (**PASS**), `python test_morphology_gpu.py` (**PASS**)

---

## 1. Stage 1 — 103-Case Independent Segmentation & Boundary Precision (`oaizib_405`–`oaizib_507`)

Evaluated under the **Metrics Reloaded** (*Nature Methods*, 2024) protocol with symmetric `HD95 = max(p95(P→G), p95(G→P))` and exact physical-mm 3D surface distances.

### Per-Class Volumetric & Boundary Metrics (Mean ± SD, `n = 103`)

| Class | Model | DSC | IoU | ASSD (mm) | HD95 (mm) | NSD@1.0mm (%) | NSD@0.5mm (%) | RVD (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Femur** | 2D | 0.9855 ± 0.0028 | 0.9714 | 0.237 ± 0.054 | 0.800 ± 0.142 | 97.52 | 80.61 | −0.48 |
| | 3D | 0.9827 ± 0.0175 | 0.9666 | 0.725 ± 2.788 | 2.879 ± 12.263 | 96.74 | 80.36 | +0.08 |
| | **Ensemble** | **0.9863 ± 0.0026** | **0.9729** | **0.223 ± 0.050** | **0.759 ± 0.079** | **98.03** | **81.88** | −0.51 |
| **Tibia** | 2D | 0.9870 ± 0.0031 | 0.9744 | 0.208 ± 0.058 | 0.776 ± 0.170 | 97.63 | 85.71 | +0.13 |
| | 3D | 0.9869 ± 0.0060 | 0.9743 | 0.447 ± 1.453 | 1.362 ± 5.983 | 97.27 | 86.09 | +0.25 |
| | **Ensemble** | **0.9879 ± 0.0030** | **0.9761** | **0.195 ± 0.058** | **0.736 ± 0.147** | **97.99** | **87.05** | +0.13 |
| **FC** | 2D | 0.9012 ± 0.0302 | 0.8215 | 0.241 ± 0.062 | 0.930 ± 0.280 | 96.47 | 85.80 | +0.61 |
| | 3D | 0.8955 ± 0.0258 | 0.8117 | 0.256 ± 0.052 | 0.937 ± 0.298 | 96.56 | 85.33 | +0.96 |
| | **Ensemble** | **0.9047 ± 0.0289** | **0.8272** | **0.232 ± 0.058** | **0.891 ± 0.267** | **96.84** | **86.69** | +0.59 |
| **MTC** | 2D | 0.8530 ± 0.0508 | 0.7470 | 0.243 ± 0.126 | 1.141 ± 0.887 | 95.66 | 87.21 | −0.74 |
| | 3D | 0.8607 ± 0.0459 | 0.7582 | 0.230 ± 0.089 | 1.064 ± 0.755 | 96.13 | 88.13 | −0.88 |
| | **Ensemble** | **0.8613 ± 0.0475** | **0.7593** | **0.228 ± 0.111** | **1.052 ± 0.819** | **96.23** | **88.21** | −0.29 |
| **LTC** | 2D | 0.8767 ± 0.0398 | 0.7827 | 0.244 ± 0.065 | 1.222 ± 0.560 | 95.14 | 87.08 | +1.96 |
| | 3D | 0.8753 ± 0.0412 | 0.7805 | 0.249 ± 0.072 | 1.221 ± 0.497 | 94.91 | 86.50 | +3.10 |
| | **Ensemble** | **0.8805 ± 0.0396** | **0.7887** | **0.235 ± 0.065** | **1.154 ± 0.517** | **95.42** | **87.36** | +2.76 |
| **Cartilage Mean** | 2D | 0.8770 ± 0.0324 | 0.7837 | 0.243 ± 0.063 | 1.098 ± 0.418 | 95.76 | 86.69 | +0.61 |
| | 3D | 0.8772 ± 0.0306 | 0.7835 | 0.245 ± 0.053 | 1.074 ± 0.370 | 95.87 | 86.65 | +1.06 |
| | **Ensemble** | **0.8821 ± 0.0313** | **0.7917** | **0.232 ± 0.058** | **1.032 ± 0.389** | **96.17** | **87.42** | +1.02 |
| **All-5 Mean** | 2D | 0.9207 ± 0.0198 | 0.8594 | 0.235 ± 0.050 | 0.974 ± 0.274 | 96.49 | 85.28 | +0.30 |
| | 3D | 0.9202 ± 0.0197 | 0.8583 | 0.381 ± 0.764 | 1.492 ± 3.291 | 96.32 | 85.28 | +0.70 |
| | **Ensemble** | **0.9241 ± 0.0191** | **0.8648** | **0.223 ± 0.047** | **0.918 ± 0.247** | **96.90** | **86.24** | +0.54 |

### Rescued Standalone 3D Bone Boundary Outliers (`HD95 > 3 mm`)

| Case | Structure | KL | Standalone 3D HD95 (DSC) | Standalone 2D HD95 | **2D+3D Ensemble HD95 (DSC)** |
|---|---|---:|---:|---:|---:|
| `oaizib_476` | Femur | 3 | 80.43 mm (0.8407) | 0.73 mm | **0.73 mm (0.9867)** |
| `oaizib_435` | Femur | 1 | 72.26 mm (0.9180) | 0.73 mm | **0.73 mm (0.9880)** |
| `oaizib_418` | Femur | 0 | 66.64 mm (0.9090) | 0.73 mm | **0.73 mm (0.9892)** |
| `oaizib_435` | Tibia | 1 | 61.47 mm (0.9347) | 1.07 mm | **1.01 mm (0.9856)** |

### OA Severity Stratified Boundary Stability (`2D+3D Ensemble`, `n = 98` with KL)

| Group | Severity ($n$) | DSC | ASSD (mm) | HD95 (mm) | NSD@1.0mm (%) | NSD@0.5mm (%) |
|---|---|---:|---:|---:|---:|---:|
| **Bone Mean** | `KL 0–1` (33) | 0.9881 ± 0.0020 | 0.191 ± 0.041 | 0.732 ± 0.072 | 98.27 | 86.22 |
| | `KL 2` (22) | 0.9874 ± 0.0019 | 0.200 ± 0.039 | 0.727 ± 0.087 | 98.26 | 85.27 |
| | `KL 3–4` (43) | 0.9860 ± 0.0027 | 0.230 ± 0.051 | 0.774 ± 0.104 | 97.61 | 82.43 |
| **Cartilage Mean** | `KL 0–1` (33) | 0.8817 ± 0.0246 | 0.235 ± 0.045 | 1.079 ± 0.392 | 95.91 | 86.90 |
| | `KL 2` (22) | 0.8937 ± 0.0257 | 0.216 ± 0.048 | 0.895 ± 0.160 | 96.44 | 87.88 |
| | `KL 3–4` (43) | 0.8767 ± 0.0382 | 0.238 ± 0.072 | 1.067 ± 0.471 | 96.23 | 87.61 |

---

## 2. Stage 2 — Three-Tier Bone-Driven Registration QC

| Cohort | $n$ | Pass Rate | Femur Dice | Tibia Dice | Bone Union ASSD (mm) | Bone Union HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| `KL0_R` Template Build (Iter 1→2 Dice `0.9935`) | 82 | 82 / 82 (100.0%) | 0.9833 ± 0.0013 | 0.9837 ± 0.0019 | 0.266 ± 0.020 | 0.771 ± 0.046 |
| Multi-Rater Benchmark Cohort | 79 | 78 / 79 (98.7%) | 0.9784 ± 0.0044 | 0.9729 ± 0.0070 | 0.375 ± 0.078 | 1.139 ± 0.309 |
| **Independent Test Set (`oaizib_405`–`507`)** | **103** | **103 / 103 (100.0%)** | **0.9808 ± 0.0032** | **0.9753 ± 0.0050** | **0.337 ± 0.054** | **0.987 ± 0.207** |
| All Unique Knees | 168 | 167 / 168 (99.4%) | 0.9799 ± 0.0040 | 0.9744 ± 0.0061 | 0.351 ± 0.069 | 1.048 ± 0.271 |

---

## 3. Stage 3 — 103-Case Segmentation-to-Morphometrics Consistency (`n = 2,060` Unseen ROIs)

| Metric | Model | Bias | MAE | RMSE | Pearson *r* | CCC | Paired Wilcoxon (Ensemble vs. Model) |
|---|---|---:|---:|---:|---:|---:|---|
| **FCL (%)** | 2D | +0.293 | 1.302 | 3.299 | 0.7790 | 0.7772 | *p* = 0.0322 (59/103 wins) |
| | 3D | +0.457 | 1.367 | 3.425 | 0.7738 | 0.7706 | *p* = 0.1098 (59/103 wins) |
| | **Ensemble** | +0.303 | **1.276** | **3.216** | **0.7900** | **0.7881** | **#1 Best** |
| **Mean Thickness (mm)** | 2D | +0.0001 | 0.171 | 0.244 | 0.9175 | 0.9168 | *p* = 0.0168 (58/103 wins) |
| | 3D | +0.0081 | 0.183 | 0.262 | 0.9058 | 0.9052 | *p* = 0.00077 (63/103 wins) |
| | **Ensemble** | +0.0012 | **0.169** | **0.238** | **0.9217** | **0.9209** | **#1 Best** |
| **Surface Area cAB (mm²)** | 2D | +4.26 | 24.83 | 42.33 | 0.9965 | 0.9964 | *p* = 0.0238 (61/103 wins) |
| | 3D | +0.42 | 24.84 | 43.68 | 0.9962 | 0.9962 | *p* = 0.0940 (56/103 wins) |
| | **Ensemble** | +3.81 | **23.98** | **41.26** | **0.9966** | **0.9966** | **#1 Best** |
| **Volume (mm³)** | 2D | −0.36 | 78.31 | 127.83 | 0.9931 | 0.9931 | *p* = 0.00109 (68/103 wins) |
| | 3D | +3.96 | 80.96 | 132.84 | 0.9926 | 0.9925 | *p* = 6.68×10⁻⁵ (71/103 wins) |
| | **Ensemble** | +1.11 | **74.84** | **121.24** | **0.9938** | **0.9938** | **#1 Best** |

---

## 4. Stage 4 — 79-Case Multi-Rater Human Ceiling & Chondrometrics Validation

### Human Inter-Rater Ceiling vs. Pipeline (`COMMON16_PAIRED`, `n = 1,264`)

| Comparison | pHR @ 5% | pHR @ 10% | pHR @ 15% | pHR @ 20% | ±1 Grade | MAE (grades) | QWK |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Human vs. Human (3-Pair Ceiling)** | **0.8328** | **0.9734** | **0.9734** | **0.9982** | **97.3%** | **0.196** | **0.953** |
| **Ours — Manual GT (3-Rater Mean)** | 0.7231 | **0.8995** | 0.9312 | 0.9615 | **93.1%** | 0.388 | **0.810** |
| **Ours — Manual GT (vs. Median)** | 0.7397 | **0.9043** | 0.9343 | 0.9660 | **93.4%** | 0.362 | **0.825** |
| **Ours — Auto Ensemble (3-Rater Mean)** | 0.6899 | **0.8956** | 0.9251 | 0.9504 | **92.5%** | 0.456 | **0.747** |
| **Ours — Auto Ensemble (vs. Median)** | 0.7041 | **0.9011** | 0.9296 | 0.9525 | **93.0%** | 0.430 | **0.763** |
| Chondrometrics / POMA (3-Rater Mean) | 0.6234 | 0.7062 | 0.7487 | 0.7872 | 74.9% | 1.296 | 0.432 |

### Stratified Sensitivity Check (`65` Dev-Split vs. `14` Unseen Test-Split Knees within the 79-Case Cohort)

| Subset | Scope | Human Ceiling | Manual GT | **Auto `2D+3D Ensemble`** | Chondrometrics |
|---|---|---:|---:|---:|---:|
| `65` Dev-Split Knees | COMMON16 / ALL20 | 0.9702 / 0.9659 | 0.8942 / 0.9041 | **0.8952 / 0.9046** | 0.7157 / — |
| **`14` Unseen Test Knees** | **COMMON16 / ALL20** | **0.9881 / 0.9869** | **0.9241 / 0.9286** | **0.8973 / 0.9071** | **0.6622 / —** |

### External Comparison vs. Chondrometrics / POMA (`4` aggregate compartments, `n = 316`, uncalibrated)

| Metric | Pearson *r* | Spearman *ρ* | CCC |
|---|---:|---:|---:|
| Volume (mm³) | 0.858 | 0.811 | 0.830 |
| Mean Thickness (mm) | 0.792 | 0.787 | 0.264 |
| Surface Area cAB (mm²) | 0.646 | 0.651 | 0.445 |
| FCL (%) | 0.573 | 0.347 | 0.291 |

---

## 5. Stage 5 — Balanced Independent `KL 0–4` Clinical Validation (`n = 98` Unseen Knees)

KL distribution: `KL0 = 21`, `KL1 = 12`, `KL2 = 22`, `KL3 = 28`, `KL4 = 15`.

### Leading Fully Automated (`2D+3D Ensemble`) Biomarkers

| Feature | Type | Spearman *ρ* | BH-FDR *q* | Partial *ρ* (Age/BMI/Sex) | Median `KL0 → KL3 → KL4` | AUC (`KL ≥ 3`) | AUC (`KL ≥ 2`) |
|---|---|---:|---:|---:|---|---:|---:|
| `grad_cMTC_vs_periMTC` | Spatial | **−0.613** | 2.1×10⁻⁹ | −0.563 | `+0.84 → +0.52 → +0.19 mm` | **0.893** | **0.778** |
| `grad_ccMFC_vs_periMFC` | Spatial | **−0.593** | 6.9×10⁻⁹ | **−0.614** | `+0.19 → −0.41 → −0.83 mm` | 0.877 | 0.733 |
| `rel_aLFC_Th` | Spatial | **+0.565** | 4.9×10⁻⁸ | +0.516 | `1.04 → 1.12 → 1.21` | 0.835 | 0.703 |
| `rel_ccMFC_Th` | Spatial | **−0.537** | 3.1×10⁻⁷ | −0.564 | `1.10 → 0.93 → 0.75` | 0.846 | 0.716 |
| `ccMFC_Th` | Raw 20-ROI | **−0.505** | 2.5×10⁻⁶ | −0.556 | `3.28 → 2.85 → 2.15 mm` | 0.841 | 0.674 |
| `cMTC_Th` | Raw 20-ROI | **−0.461** | 3.3×10⁻⁵ | −0.440 | `3.01 → 2.75 → 2.55 mm` | 0.797 | 0.693 |
| `WB_medial_mean_Th` | Spatial | **−0.410** | 3.4×10⁻⁴ | −0.459 | `2.63 → 2.49 → 2.28 mm` | 0.781 | 0.625 |
| `ccMFC_FCL` | Raw 20-ROI | **+0.400** | 4.7×10⁻⁴ | +0.347 | Right-tail | 0.605 | 0.569 |
| `cMTC_FCL` | Raw 20-ROI | **+0.392** | 6.4×10⁻⁴ | +0.360 | Right-tail | 0.593 | 0.562 |
| `aLFC_Vol` | Raw 20-ROI | **+0.354** | 0.0025 | +0.238 | `3213 → 3843 → 4063 mm³` | 0.707 | 0.665 |

### Nested 5-Fold Cross-Validation Staging (`n = 98`)

| Task | Source | Feature Set | ROC-AUC (Mean ± SD) |
|---|---|---|---:|
| `KL ≥ 3 vs 0–2` (43 vs 55) | Demographics | Age + BMI + Sex | 0.715 ± 0.075 |
| | Auto `2D+3D Ensemble` | Raw 80 ROI | 0.926 ± 0.043 |
| | **Auto `2D+3D Ensemble`** | **Derived Spatial** | **0.958 ± 0.036** |
| | Auto `2D+3D Ensemble` | All Features | 0.932 ± 0.057 |
| | Manual GT | All Features | 0.953 ± 0.039 |
| `KL ≥ 2 vs 0–1` (65 vs 33) | Demographics | Age + BMI + Sex | 0.718 ± 0.122 |
| | Auto `2D+3D Ensemble` | Raw 80 ROI | 0.785 ± 0.078 |
| | **Auto `2D+3D Ensemble`** | **Derived Spatial** | **0.802 ± 0.101** |
| | Manual GT | All Features | 0.818 ± 0.096 |
