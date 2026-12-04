# Validation Summary

## Pipeline Configuration

- **Segmentation**: nnU-Net v2 (`2d`, `3d_fullres`, `3d_cascade_fullres`, `-f all`, with optional probability ensembling)
- **Registration**: Bone-driven `uniGradICON` (`femur + tibia` ROI dilated in physical mm; cartilage labels excluded from deformation loss/mask; nearest-neighbor label transport)
- **Morphometrics**: GPU-accelerated 20-ROI cartilage morphometrics with:
  - Physical voxel volume scaling (`sx * sy * sz`, mm³)
  - Full-thickness cartilage loss (FCL) in percentage scale (`0–100%`)
  - Reconstructed total subchondral bone area (`tAB`) independent of observed cartilage coverage
  - Zero-padded mean thickness over the full reconstructed `tAB` domain
  - Direct union-domain compartment reporting (`MTC`, `cMFC`, `LTC`, `cLFC`)

## Code Verification

- `python -m py_compile` across all pipeline and validation scripts: **PASS**
- `python test_morphology_gpu.py` synthetic & regression unit tests: **PASS**

## 79-Case Human FCL Validation (3 Independent Raters)

### Median-Human Grade Agreement (ALL20, 0–10 Scale)

| Metric | Result |
|---|---:|
| Exact grade agreement | 76.3% |
| Within ±1 grade | 94.4% |
| Within ±2 grades | 98.4% |
| Mean Absolute Error (MAE) | 0.3215 grades |
| Spearman *ρ* | 0.534 |
| Quadratic Weighted Kappa (QWK) | 0.819 |

### Paper-Style Pseudo Hit Rate (pHR @ 10% Tolerance)

Manual grades `0–10` are mapped to `grade × 10%`, and a prediction counts as a hit when `|predicted FCL - human FCL| ≤ 10%`.

| Rater | COMMON16 Paired (This Pipeline) | COMMON16 Paired (Chondrometrics) | ALL20 (This Pipeline) |
|---|---:|---:|---:|
| Rater 1 | 0.9011 | 0.7136 | 0.8987 |
| Rater 2 | 0.9074 | 0.6994 | 0.9234 |
| Rater 3 | 0.8900 | 0.7057 | 0.9032 |
| **3-Rater Mean** | **0.8995** | **0.7062** | **0.9084** |

*(Reference: the original CartiMorph publication reports ~0.85 pHR at 10% tolerance.)*

## External Method Comparison vs. Chondrometrics / POMA

Evaluated across 79 cases (`316` compartment pairs over `MTC`, `cMFC`, `LTC`, `cLFC`; Chondrometrics `cAB` converted from `cm²` to `mm²` via `×100`; no post-hoc rescaling applied):

| Metric | Pearson *r* | Spearman *ρ* | CCC |
|---|---:|---:|---:|
| Volume (mm³) | 0.858 | 0.811 | 0.830 |
| Mean Thickness (mm) | 0.792 | 0.787 | 0.264 |
| Surface Area cAB (mm²) | 0.646 | 0.651 | 0.445 |
| FCL (%) | 0.573 | 0.347 | 0.291 |

## Known Limitations

- In severe osteoarthritis lesions, predicted FCL can be compressed downward relative to visual grading despite strong overall specificity and multi-rater pHR. More aggressive denuded-surface expansion degrades specificity on healthy (`0%` FCL) subregions, so the pipeline retains balanced specificity and overall pHR.
