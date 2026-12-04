# 膝关节 MRI 全流程定量分析系统 — 分割、配准与 20 亚区软骨形态学

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

[English](README.md) | **简体中文**

本项目是一个面向 3D-DESS 膝关节 MRI 的端到端 **Python / CUDA** 科研定量分析系统，涵盖 **nnU-Net v2 自动分割**（支持 `2d`、`3d_fullres`、`3d_cascade_fullres` 及概率集成）、**骨骼驱动的 uniGradICON 健康模板配准**，以及 **GPU 加速的 CartiMorph 风格 20 亚区软骨形态学测量**。

> **免责声明：** 本软件仅限科研使用，并非医疗器械，不得直接用于临床诊断、治疗决策或患者管理。

---

## 全流程概览

```mermaid
flowchart LR
    A["受试者 3D-DESS MRI"] --> B["1. 自动分割<br/>nnU-Net v2 (-f all)<br/>2D / 3D / 3D Cascade + Ensemble"]
    B --> C["6 类膝关节掩膜<br/>（股骨/股骨软骨/胫骨/内外侧胫骨软骨）"]
    T["健康 KL=0 模板<br/>build_kl0_template.py"] --> D["2. 骨骼驱动配准<br/>register_unigradicon.py<br/>（仅股骨+胫骨 ROI）"]
    A --> D
    C --> D
    D --> E["配准模板分割<br/>+ 骨骼配准 QC"]
    C --> F["3. GPU 20 亚区形态学计算<br/>morphology_gpu.py"]
    E --> F
    F --> G["MorphQuant.csv (20 ROI × 4)<br/>MorphQuant_Compartments.csv<br/>FCL_Areas.csv"]
```

### 核心特性

- **全流程纯 Python / CUDA**：从原始 3D-DESS NIfTI 图像直达 20 亚区骨关节炎（OA）定量指标，彻底摆脱 MATLAB 环境依赖。
- **灵活的 nnU-Net v2 命令行分割（`segment_nnunet.py`）**：直接调用 `nnUNetv2_predict` 与 `nnUNetv2_ensemble`，支持 **`2d`**、**`3d_fullres`**、**`3d_cascade_fullres`**（默认 `-f all`），并在多模型集成时逐例清理临时概率 `.npz` 文件以节省磁盘空间。
- **纯骨骼驱动的非刚性配准（`build_kl0_template.py`、`register_unigradicon.py`）**：支持基于 `KL=0` 正常人群迭代构建左右侧健康模板；配准形变**仅由股骨（`1`）和胫骨（`3`）骨骼区域（按物理毫米膨胀）驱动**，软骨绝不参与形变优化，避免病灶处的软骨变薄或裸露缺损被“配平”。
- **GPU 加速 20 亚区形态学计算（`morphology_gpu.py`、`batch_morphology.py`）**：按解剖规则自动划分 20 个软骨亚区，在 CUDA 上计算全层软骨缺损（**FCL**）、平均厚度、覆盖面积（**cAB**）与物理体积，并直接输出 `MTC`、`cMFC`、`LTC`、`cLFC` 间室级汇总。
- **经三位人工评分者验证**：在 79 例 OAIZIB-CM 膝关节上，10% 容差下的论文式三评分者平均伪命中率（pHR）达 **0.908**，二次加权 Kappa（QWK）达 **0.819**。

---

## 仓库结构

```text
.
├── segment_nnunet.py                # nnU-Net v2 命令行推理（2d / 3d_fullres / 3d_cascade_fullres）与集成
├── build_kl0_template.py            # 基于骨骼驱动 uniGradICON 的 KL=0 健康模板构建脚本
├── register_unigradicon.py          # 骨骼驱动 uniGradICON 模板到受试者配准与自动 QC
├── morphology_gpu.py                # GPU 加速 20 亚区软骨形态学与 FCL 核心计算引擎
├── batch_morphology.py              # 批量配准 + 形态学计算入口
├── test_morphology_gpu.py           # 合成数据与核心几何回归测试
├── requirements.txt                 # Python 依赖列表
├── validation/
│   ├── compare_chondrometrics.py    # 与 Chondrometrics/POMA 外部指标对照脚本
│   └── compare_fcl_paper_phr.py     # 论文式多评分者 FCL pHR 验证脚本
├── docs/
│   └── VALIDATION.md                # 定量验证汇总报告
├── LICENSE                          # CC BY-NC 4.0 许可证
└── README.md                        # 英文文档
```

---

## 环境安装

### 运行要求

- Python **3.10+**
- NVIDIA CUDA GPU（建议 6 GB 及以上显存）
- 支持 CUDA 的 PyTorch
- `nnunetv2`（提供 `nnUNetv2_predict`、`nnUNetv2_ensemble`）
- `unigradicon`（提供 `unigradicon-register`、`unigradicon-warp`）

### 安装步骤

```bash
git clone https://github.com/zqcm76/Knee-MRI-Analysis-System.git
cd Knee-MRI-Analysis-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 如需匹配本机 CUDA 版本，请先从 [pytorch.org](https://pytorch.org/get-started/locally/) 安装对应 CUDA 版本的 PyTorch，再执行 `pip install -r requirements.txt`。

验证命令行工具可用：

```bash
nnUNetv2_predict --help
unigradicon-register --help
unigradicon-warp --help
```

---

## 输入规范与标签约定

nnU-Net v2 分割输出与健康模板分割默认采用以下 6 类 OAIZIB-CM 标签约定：

| 标签值 | 解剖结构 |
|---:|---|
| `0` | 背景（Background） |
| `1` | 股骨（Femur） |
| `2` | 股骨软骨（Femoral cartilage, FC） |
| `3` | 胫骨（Tibia） |
| `4` | 内侧胫骨软骨（Medial tibial cartilage, MTC） |
| `5` | 外侧胫骨软骨（Lateral tibial cartilage, LTC） |

如需使用自定义标签值，可通过 `morphology_gpu.py` 的命令行参数（`--femur-label`、`--fc-label`、`--tibia-label`、`--mtc-label`、`--ltc-label`）覆盖。要求受试者 MRI 与分割掩膜具有一致的体素尺寸和仿射矩阵（affine）。

### 20 个软骨亚区（ROI）

输出顺序遵循标准 CartiMorph 20 亚区定义：

| 间室 | 亚区名称（按输出顺序） |
|---|---|
| **内侧股骨软骨（MFC）** | `aMFC`, `ecMFC`, `ccMFC`, `icMFC`, `pMFC` |
| **外侧股骨软骨（LFC）** | `aLFC`, `ecLFC`, `ccLFC`, `icLFC`, `pLFC` |
| **内侧胫骨软骨（MTC）** | `aMTC`, `eMTC`, `pMTC`, `iMTC`, `cMTC` |
| **外侧胫骨软骨（LTC）** | `aLTC`, `eLTC`, `pLTC`, `iLTC`, `cLTC` |

---

## 使用方法

### 第一步：膝关节 MRI 分割（nnU-Net v2）

按 nnU-Net v2 标准配置环境变量（`nnUNet_raw`、`nnUNet_preprocessed`、`nnUNet_results`），并将单模态 3D-DESS 输入命名为 `<case_id>_0000.nii.gz` 放入 `/path/to/images`。

#### 方式 A：直接使用 `nnUNetv2_predict` 命令行推理（`-f all`）

```bash
# 2D 模型
nnUNetv2_predict -i /path/to/images -o /path/to/pred_2d -d 1 -c 2d -f all

# 3D Full-Resolution 模型
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d -d 1 -c 3d_fullres -f all

# 3D Cascade Full-Resolution 模型（需先运行第一阶段 3d_lowres）
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d_lowres -d 1 -c 3d_lowres -f all
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d_cascade -d 1 -c 3d_cascade_fullres -f all \
  -prev_stage_predictions /path/to/pred_3d_lowres
```

如需做多配置概率集成，在各 `nnUNetv2_predict` 命令后加上 `--save_probabilities`，再执行：

```bash
nnUNetv2_ensemble -i /path/to/pred_2d /path/to/pred_3d -o /path/to/pred_ensemble -np 1
```

#### 方式 B：使用封装脚本 `segment_nnunet.py`

`segment_nnunet.py` 直接调用上述 nnU-Net v2 官方命令，支持单配置推理与逐病例概率集成（集成完成后自动删除临时 `.npz` 概率图，避免磁盘爆满），并可为 `3d_cascade_fullres` 自动衔接 `3d_lowres`：

```bash
# 单配置推理（可选 2d / 3d_fullres / 3d_cascade_fullres）
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_3d \
  -d 1 -c 3d_fullres -f all

# 多配置逐例概率集成（例如 2D + 3D fullres + 3D cascade）
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_ensemble \
  -d 1 -c 2d 3d_fullres 3d_cascade_fullres -f all \
  --ensemble --keep-individual
```

传入 `--dry-run` 可仅打印实际执行的 nnU-Net 命令行而不运行推理。

---

### 第二步：健康模板构建与骨骼驱动配准

#### 构建健康（`KL=0`）模板（可选，一次性执行）

准备包含 `id,image,seg,kl,knee_side` 的 CSV 清单，分别构建右膝和左膝模板：

```bash
python build_kl0_template.py \
  --manifest manifests/train.csv \
  --knee-side right \
  --out-dir templates/KL0_R \
  --iterations 2 \
  --bone-dilation-mm 4.0
```

完成后输出 `KL0_template_dess.nii.gz`、`KL0_template_seg.nii.gz` 及每轮迭代的配准 QC 表。

#### 单病例模板到受试者配准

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

运行后输出 `warped_template_seg.nii.gz`、`template_to_subject.hdf5` 及骨骼配准质控文件 `registration_qc.json`。追加 `--run-morphology --knee-side right` 可在配准完成后直接执行形态学计算。

---

### 第三步：GPU 20 亚区软骨形态学计算

#### 单病例计算

```bash
python morphology_gpu.py \
  --seg /path/to/subject_seg.nii.gz \
  --registration /path/to/case_out/warped_template_seg.nii.gz \
  --knee-side right \
  --output /path/to/case_out/MorphQuant.csv \
  --save-meta-json /path/to/case_out/MorphQuant_meta.json
```

> 默认要求 CUDA 运行；`--allow-cpu-fallback` 仅用于无 GPU 环境的调试测试。

#### 批量配准 + 形态学计算

准备包含 `id,image,seg,knee_side` 四列的 manifest CSV：

```csv
id,image,seg,knee_side
case001,/data/case001_dess.nii.gz,/data/case001_seg.nii.gz,right
case002,/data/case002_dess.nii.gz,/data/case002_seg.nii.gz,left
```

模板目录结构：

```text
templates/
├── KL0_R/
│   ├── KL0_template_dess.nii.gz
│   └── KL0_template_seg.nii.gz
└── KL0_L/
    ├── KL0_template_dess.nii.gz
    └── KL0_template_seg.nii.gz
```

执行批量配准与形态学定量（若已有 `warped_template_seg.nii.gz` 将自动复用，加 `--force-registration` 可强制重新配准）：

```bash
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --template-root templates \
  --output-root registrations
```

若已完成配准、仅重算形态学指标：

```bash
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --output-root registrations \
  --only-morphology
```

---

## 输出指标与文件说明

每个亚区输出 4 项核心定量指标：

| 指标 | 单位 | 定义 |
|---|---|---|
| **FCL** | `%` | 全层软骨缺损比例：`100 × dAB / tAB`，其中 `tAB` 为重建的软骨下骨总面积，`dAB = tAB - cAB` 为裸露骨面积。 |
| **Mean Thickness** | `mm` | 在完整重建的 `tAB` 表面域上计算的平均软骨厚度；无软骨覆盖的裸露 `tAB` 顶点按 `0 mm` 计入。 |
| **Surface Area** | `mm²` | 被软骨覆盖的软骨下骨表面积（`cAB`）。 |
| **Volume** | `mm³` | 软骨物理体积：`体素数量 × sx × sy × sz`。 |

单病例输出文件：

- `MorphQuant.csv` — `4 项指标 × 20 亚区` 主结果表。
- `MorphQuant_Compartments.csv` — `MTC`、`cMFC`、`LTC`、`cLFC` 间室级定量结果（在合并后的间室表面域上直接计算，避免重叠亚区简单累加误差）。
- `FCL_Areas.csv` — 各亚区 `tAB`、`cAB`、`dAB`、`FCL` 面积审计明细。
- `MorphQuant_meta.json` — 运行元数据（体素间距、左右侧、计算设备、指标定义等，传入 `--save-meta-json` 时生成）。
- `registration_qc.json` — 股骨/胫骨配准 Dice、ASSD (mm)、HD95 (mm) 及质控状态。

---

## 测试与验证结果

### 语法检查与单元测试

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

### 定量验证（79 例 OAIZIB-CM 膝关节）

在 79 例数据上分别对照三位独立人工评分者（`0–10` 级评分，20 亚区）及独立软件 Chondrometrics/POMA 进行评估，完整记录见 [docs/VALIDATION.md](docs/VALIDATION.md)。

| 人工 FCL 验证（ALL20，中位评分） | 结果 |
|---|---:|
| 精确分级一致率 | **76.3%** |
| ±1 级以内一致率 | **94.4%** |
| ±2 级以内一致率 | **98.4%** |
| 平均绝对误差 MAE | **0.32 级** |
| 二次加权 Kappa（QWK） | **0.819** |

**10% 容差论文式伪命中率（pHR，三位评分者独立评估）：**

| 评分者 | COMMON16 配对（本系统） | COMMON16 配对（Chondrometrics） | ALL20（本系统） |
|---|---:|---:|---:|
| Rater 1 | 0.9011 | 0.7136 | 0.8987 |
| Rater 2 | 0.9074 | 0.6994 | 0.9234 |
| Rater 3 | 0.8900 | 0.7057 | 0.9032 |
| **三评分者均值** | **0.8995** | **0.7062** | **0.9084** |

*（CartiMorph 原论文报告的 10% 容差 pHR 约为 0.85。）*

**与 Chondrometrics/POMA 外部对照（4 个聚合间室，`n = 316`，无经验缩放）：**

| 指标 | Pearson *r* | Spearman *ρ* | CCC |
|---|---:|---:|---:|
| **软骨体积 Volume (mm³)** | 0.858 | 0.811 | 0.830 |
| **平均厚度 Mean Thickness (mm)** | 0.792 | 0.787 | 0.264 |
| **覆盖面积 cAB (mm²)** | 0.646 | 0.651 | 0.445 |
| **全层缺损 FCL (%)** | 0.573 | 0.347 | 0.291 |

#### 复现验证脚本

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

## 已知局限

- **重度病灶 FCL 偏低压缩**：本系统在整体特异度与多评分者 pHR 上表现稳健，但在部分重度 OA 病灶中，定量得到的 FCL 比例相较视觉分级存在向低值压缩的现象。更激进的裸露表面扩张策略会明显损害正常区域（`0%` FCL）的特异度，因此当前实现优先保持特异度与整体 pHR 的平衡。
- **左右膝模板区分**：实际使用时应分别构建并使用右膝（`KL0_R`）与左膝（`KL0_L`）健康模板，避免左右侧混用。

---

## 数据与模型获取

受数据使用协议限制，本仓库不直接分发受试者 MRI、分割掩膜、训练好的 nnU-Net 权重、人工评分表及 Chondrometrics/POMA 原始数据：

- **OAI / OAI-ZIB / OAIZIB-CM 数据集**：请按官方使用协议从 [Osteoarthritis Initiative (OAI)](https://nda.nih.gov/oai/) 与 [CartiMorph](https://github.com/YongchengYAO/CartiMorph) 获取。
- **uniGradICON 预训练权重**：首次运行 `unigradicon` 时由官方包自动下载。

---

## 引用与致谢

本系统基于 **nnU-Net**、**uniGradICON** 与 **CartiMorph** 的方法学构建。如本仓库对你的研究有所帮助，请引用以下文献：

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

上游项目：
- [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet)
- [uniGradICON](https://github.com/uncbiag/uniGradICON)
- [CartiMorph](https://github.com/YongchengYAO/CartiMorph) & [CartiMorph-Toolbox](https://github.com/YongchengYAO/CartiMorph-Toolbox)

---

## 许可证

本项目采用与上游 CartiMorph 一致的 **Creative Commons Attribution-NonCommercial 4.0 International（[CC BY-NC 4.0](LICENSE)）** 许可协议。`nnunetv2`、`unigradicon`、`PyTorch` 等第三方依赖分别遵循其各自许可证。

本项目为独立学术研究实现，并非 nnU-Net、uniGradICON 或 CartiMorph 官方发布版本，亦未获得原作者机构背书。
