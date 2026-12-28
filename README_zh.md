# 膝关节 MRI 全流程定量分析系统：多视角 nnU-Net v2 分割、骨骼驱动 uniGradICON 配准与 GPU 20 亚区软骨形态学研究报告

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![验证规模: 103+79 例](https://img.shields.io/badge/验证规模-103%20独立测试%20%2B%2079%20多医师基准-0f766e.svg)](#4-实验结果与定量验证)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

[English](README.md) | **简体中文**

> **科研技术报告与开源实现** —— 面向 3D-DESS 膝关节 MRI 的端到端纯 **Python / CUDA** 定量分析系统，集成多视角组织分割、解剖解耦的骨骼驱动配准与 GPU 加速 20 亚区软骨形态学建模，用于骨关节炎（OA）精细化定量评估。
>
> *免责声明：本软件仅限科研使用，并非医疗器械，不得直接用于临床诊断、治疗决策或患者管理。*

---

## 摘要（Abstract）

在标准化解剖亚区上精确定量关节软骨厚度、体积、软骨下骨覆盖面积（cAB）及全层软骨缺损（FCL），是骨关节炎（OA）自然病程研究与改善病情药物（DMOAD）临床试验的核心终点指标。然而，现有自动化系统仍面临三大关键瓶颈：（1）依赖 MATLAB 与半人工分割/分区流程，难以规模化部署；（2）单视角分割在复杂解剖边界上存在脆弱性——尤其是 3D 分割偶发的远端骨骼离群点会破坏下游配准；（3）基于全图灰度或软骨参与优化的非刚性配准容易将病灶处的软骨变薄与裸露缺损“配平”，造成 FCL 失真。

为此，本研究构建了一套无 MATLAB 依赖的端到端 **Python / CUDA** 定量分析体系，依次融合 **（i）多视角 `nnU-Net v2` 概率集成（`2D + 3D Full-Res`）**、**（ii）零样本纯骨骼驱动 `uniGradICON` 配准**（对标由健康 `KL=0` 膝构建的冻结模板，软骨全程零参与形变优化），以及 **（iii）无学习参数的 GPU 解析几何 20 亚区形态学计算引擎**。在 **103 例独立测试集** 与 **79 例三医师外部基准队列** 上的系统验证表明：
- **分割体积与边界精度（`n = 103`）**：`2D+3D Ensemble` 包揽全部 5 类 × 6 项指标 **30/30 项第 1**（全 5 类均值 `DSC = 0.9241`，亚体素级 `ASSD = 0.223 mm`，`HD95 = 0.918 mm`，`NSD@1.0mm = 96.90%`）；彻底消除了单 `3D Full-Res` 在骨骼上出现的 **4 例极端边界离群（`HD95: 61.5–80.4 mm → 0.73–1.01 mm`）**，且在中重度 OA（`KL 3–4`）中仍保持亚体素级软骨边界精度（`ASSD = 0.238 mm`, `NSD@1mm = 96.23%`）。
- **配准稳健性（`n = 103`）**：独立测试集配准质控通过率 **103 / 103（100.0%）**，股骨 Dice **`0.9808 ± 0.0032`**，胫骨 Dice **`0.9753 ± 0.0050`**，骨骼联合 `ASSD = 0.337 ± 0.054 mm`。
- **20 亚区形态学与多医师一致率上限**：在 `2,060` 组独立测试亚区对上，`2D+3D Ensemble` 包揽全部 4 项形态学指标第 1（`厚度 CCC = 0.921`、`体积 CCC = 0.994`、`面积 CCC = 0.997`、`FCL CCC = 0.788`）；在 79 例三医师基准上达到 **人类医师间 pHR 上限的 92%**（`pHR@10%`：全自动集成 `0.896` / 人工金标准 `0.900` vs 医师互评 `0.973`、Chondrometrics `0.706`，绝对领先商业软件 **+19.0%**）。
- **独立均衡 `KL 0–4` 临床终点验证（`n = 98`）**：全自动中央−边缘厚度梯度（`grad_cMTC_vs_periMTC ρ = −0.613, q = 2.1×10⁻⁹`；`grad_ccMFC_vs_periMFC ρ = −0.593, q = 6.9×10⁻⁹`）与前外侧股骨相对增厚（`rel_aLFC_Th ρ = +0.565`）在 `KL 0 → 4` 全周期单调演化，嵌套 5 折交叉验证判别中重度 OA（`KL ≥ 3`）达 **`AUC = 0.958 ± 0.036`**。

![膝关节 MRI 全流程定量分析系统框架图](assets/pipeline_overview_zh.png)

---

## 目录

- [1. 研究背景与核心设计原则](#1-研究背景与核心设计原则)
- [2. 方法学与数学建模](#2-方法学与数学建模)
- [3. 队列设计与三层解耦验证体系](#3-队列设计与三层解耦验证体系)
- [4. 实验结果与定量验证](#4-实验结果与定量验证)
  - [4.1 第一阶段：103 例分割体积与表面边界精度基准](#41-第一阶段103-例分割体积与表面边界精度基准)
  - [4.2 第二阶段：三层骨骼驱动配准质量控制（n = 82 / 79 / 103）](#42-第二阶段三层骨骼驱动配准质量控制n--82--79--103)
  - [4.3 第三阶段：103 例端到端 20 亚区形态学一致性（2,060 亚区）](#43-第三阶段103-例端到端-20-亚区形态学一致性2060-亚区)
  - [4.4 第四阶段：79 例三医师上限对标与分层敏感性检验](#44-第四阶段79-例三医师上限对标与分层敏感性检验)
  - [4.5 第五阶段：KL 0–4 空间生物标志物挖掘与一页式临床报告](#45-第五阶段kl-04-空间生物标志物挖掘与一页式临床报告)
- [5. 工程实现、计算耗时与命令行复现](#5-工程实现计算耗时与命令行复现)
- [6. 讨论、失效边界分析与局限性](#6-讨论失效边界分析与局限性)
- [7. 数据获取、引用与许可协议](#7-数据获取引用与许可协议)

---

## 1. 研究背景与核心设计原则

膝关节骨关节炎在股骨和胫骨的承重区与非承重区间呈现高度异质性的退变分布，单一全关节平均厚度往往掩盖了“内侧中央承重区局灶磨损 + 外周相对保留与前外侧代偿重塑”的真实病理轨迹。构建高可信度的端到端 20 亚区定量系统，关键在于解决三个强耦合的几何问题：

1. **边界安全的组织分割**：关节软骨物理厚度仅约 1.5–3.0 mm，且下游配准高度依赖骨骼轮廓完整度——即使体积 Dice 很高，单视角 3D 分割偶发的远端骨骼假阳性孤岛也会引发极端 HD95 误差。通过融合 `2D` 高平面内分辨率（`0.365 mm`）的锐利边界与 `3D Full-Res` 跨层三维连续性，可在提升薄层软骨精度的同时彻底根除 3D 骨骼离群点。
2. **保护病理缺损的纯骨骼驱动配准**：定量全层软骨缺损（FCL）的前提，是将健康人群预期的完整软骨下骨面（`tAB`）精准映射到患者空间而不扭曲病变软骨。将形变优化严格限定在物理膨胀后的**股骨+胫骨骨骼掩膜**内、令软骨零参与形变，从根源上防止重度 OA 的裸露缺损被非刚性配准“配平”。
3. **无参数解析几何形态学引擎**：曲面重建、法向测厚、`tAB`/`cAB`/`dAB` 面积与物理体积全部基于确定性 GPU 解析几何公式计算，不引入针对医师评分或商业软件的经验缩放与回归校准，保证可解释性与跨队列稳健性。

---

## 2. 方法学与数学建模

<details>
<summary>Mermaid 系统数据流图</summary>

```mermaid
flowchart LR
    A["受试者 3D-DESS MRI"] --> B["阶段 1：多视角自动分割<br/>nnU-Net v2 (-f all)<br/>2D / 3D Full-Res / 3D Cascade + 概率集成"]
    B --> C["6 类膝关节掩膜<br/>（股骨/股骨软骨/胫骨/内外侧胫骨软骨）"]
    T["冻结健康 KL=0 模板<br/>build_kl0_template.py (n=82 KL=0)"] --> D["阶段 2：骨骼驱动配准<br/>register_unigradicon.py<br/>（仅股骨+胫骨 +4 mm ROI）"]
    A --> D
    C --> D
    D --> E["配准模板分割<br/>+ 骨骼配准 QC"]
    C --> F["阶段 3：GPU 20 亚区形态学<br/>morphology_gpu.py"]
    E --> F
    F --> G["MorphQuant.csv (20 ROI × 4)<br/>MorphQuant_Compartments.csv<br/>FCL_Areas.csv"]
```

</details>

### 阶段 1：多视角 nnU-Net v2 自动分割（`segment_nnunet.py`）
输入单通道矢状位 3D-DESS MRI（`0.365 × 0.365 × 0.70 mm³`，`160 × 384 × 384`），通过 `nnUNetv2_predict`（`-f all`）输出标准 6 类解剖掩膜（`0: 背景`，`1: 股骨 Femur`，`2: 股骨软骨 FC`，`3: 胫骨 Tibia`，`4: 内侧胫骨软骨 MTC`，`5: 外侧胫骨软骨 LTC`），并基于 `nnUNetv2_ensemble` 执行逐病例 `2D + 3D Full-Res`（可选 `3D Cascade`）概率图融合，同时即时清理临时 `.npz` 概率缓存以节省磁盘空间。

### 阶段 2：无偏健康（`KL=0`）模板构建与骨骼驱动 `uniGradICON` 配准
- **健康模板构建（`build_kl0_template.py`）**：严格仅从开发池中筛选 `KL=0` 健康膝关节，按左右侧分别执行 2 轮群体平均配准构建无偏参考模板（右膝 `KL0_R` 由 **82 例** `KL=0` 正常膝构建，第 1→2 轮迭代收敛至骨骼联合 `Dice = 0.9935`、`ASSD = 0.102 mm`）并永久冻结。
- **纯骨骼驱动受试者配准（`register_unigradicon.py`）**：直接调用零样本预训练基础模型 `uniGradICON`（在本数据集上 **0 微调**），将受试者与模板图像严格掩膜在股骨+胫骨物理膨胀 `4.0 mm` 的骨骼 ROI 内完成配准，再通过最近邻插值将健康模板分割形变至受试者空间，提供预期健康软骨下骨域（`tAB`）与一致的解剖坐标轴。

### 阶段 3：GPU 20 亚区软骨形态学引擎（`morphology_gpu.py`）
按照 CartiMorph 标准解剖规则自动划分为 20 个软骨亚区：
- **内侧股骨（MFC）**：`aMFC`, `ecMFC`, `ccMFC`, `icMFC`, `pMFC`
- **外侧股骨（LFC）**：`aLFC`, `ecLFC`, `ccLFC`, `icLFC`, `pLFC`
- **内侧胫骨（MTC）**：`aMTC`, `eMTC`, `pMTC`, `iMTC`, `cMTC`
- **外侧胫骨（LTC）**：`aLTC`, `eLTC`, `pLTC`, `iLTC`, `cLTC`

在 CUDA 上对每个亚区 $r \in \{1, \dots, 20\}$（并直接在合并后的间室表面域上输出 `MTC`、`cMFC`、`LTC`、`cLFC`）计算四项核心物理指标：

$$\text{Volume}_r = N_r \cdot s_x s_y s_z \quad (\text{mm}^3), \qquad \text{cAB}_r = \sum_{v \in \mathcal{S}^{\text{cov}}_r} A(v) \quad (\text{mm}^2)$$

$$\text{FCL}_r = 100 \times \frac{\text{dAB}_r}{\text{tAB}_r} = 100 \times \frac{\text{tAB}_r - \text{cAB}_r}{\text{tAB}_r} \quad (\%), \qquad \overline{T}_r = \frac{1}{|\mathcal{S}^{\text{tAB}}_r|} \sum_{v \in \mathcal{S}^{\text{tAB}}_r} T(v) \quad (\text{mm})$$

其中 $\text{tAB}_r$ 为独立于软骨缺损重建的完整软骨下骨总面积，$\text{dAB}_r$ 为裸露骨面积；无软骨覆盖的裸露顶点按 $T(v) = 0\text{ mm}$ 计入平均厚度 $\overline{T}_r$。

### 阶段 4：空间派生 OA 生物标志物
为消除个体体型差异并直接刻画承重区局灶磨损与代偿重塑，定义三类可解释关节内空间对比特征：
- **中央−边缘厚度梯度**：$\text{grad\_cMTC\_vs\_periMTC} = \overline{T}_{\text{cMTC}} - \frac{1}{4}(\overline{T}_{\text{aMTC}} + \overline{T}_{\text{eMTC}} + \overline{T}_{\text{pMTC}} + \overline{T}_{\text{iMTC}})$ 与 $\text{grad\_ccMFC\_vs\_periMFC} = \overline{T}_{\text{ccMFC}} - \frac{1}{4}(\overline{T}_{\text{aMFC}} + \overline{T}_{\text{ecMFC}} + \overline{T}_{\text{icMFC}} + \overline{T}_{\text{pMFC}})$。
- **亚区相对归一化厚度比**：$\text{rel\_aLFC\_Th} = \overline{T}_{\text{aLFC}} / \overline{T}_{\text{FC}}$、$\text{rel\_ccMFC\_Th} = \overline{T}_{\text{ccMFC}} / \overline{T}_{\text{FC}}$。
- **股骨空间厚度离散度**：$\text{thick\_cv\_FC} = \text{SD}(\overline{T}_{1..10}) / \text{Mean}(\overline{T}_{1..10})$（股骨 10 亚区变异系数）。

---

## 3. 队列设计与三层解耦验证体系

本研究基于 **OAIZIB-CM** 数据集（共 `507` 例 3D-DESS 膝关节：官方划分 `404` 例开发池 + `103` 例独立测试集），构建了**三层解耦递进验证体系**，分别独立校验各核心模块的有效性：

| 队列划分 | 样本数 $n$ | 具备的参考金标准 | 与 `KL0_R` 模板（82 例）重叠 | 在验证链中的核心角色 |
|---|---:|---|---:|---|
| **健康模板构建池（`KL=0`）** | 82 | 人工 6 类分割掩膜 | 82 / 82 | 仅用健康膝构建并冻结群体平均模板（迭代收敛 Dice `0.9935`） |
| **多评分者外部基准队列** | 79 | 三位放射科医师 FCL 评分（`0–10` 级，20 亚区）+ Chondrometrics/POMA + KL | 2 / 79（2.5%，均为 `KL=0`；0 例 `KL 1–4`） | **第一层**：零训练校验“配准 + 解析几何引擎”对标人类医师上限与商业软件（含 14 例未见子集分层敏感性检验） |
| **独立测试队列** | 103 | 专家 3D 6 类分割金标准（`labelsTs`，`2,060` 亚区）+ 独立 X 线 KL `0–4`（98 例） | **0 / 103（0.0%）** | **第二层**：全量未见病例分割边界精度、配准 QC 与 20 亚区形态学保真度<br>**第三层**：跨模态独立 X 线临床终点（`KL 0–4`）分期泛化验证 |

由于 `uniGradICON` 采用零样本预训练模型（零微调）、`morphology_gpu.py` 为无参数纯解析几何计算，三层证据形成严密闭环：**（1）第一层**证实测量引擎本身达到人类三医师一致率上限的 92%；**（2）第二层**在 103 例完全未见病例（2,060 亚区）上证实全自动流程与专家掩膜高度一致且配准 100% 通过；**（3）第三层**在全流程从未见过的独立影像模态（X 线 KL 0–4）上实现 `AUC = 0.958` 的临床分期对齐。

---

## 4. 实验结果与定量验证

### 4.1 第一阶段：103 例分割体积与表面边界精度基准

遵循国际医学影像评估标准 **Metrics Reloaded**（*Nature Methods*, 2024），在全部 `103` 例独立测试集（`oaizib_405`–`oaizib_507`）上逐类评估体积指标（**DSC**、**IoU**）、物理空间表面距离误差（**ASSD**、对称 **HD95** = $\max(P_{95}(P \to G), P_{95}(G \to P))$）及归一化表面一致率（**NSD @ 1.0 mm**、**NSD @ 0.5 mm**）。

![103 例独立测试集全量分割体积与表面边界精度基准评估](assets/seg_boundary_benchmark_zh.png)

**表 1. 103 例独立测试集 5 类解剖结构体积与表面边界精度汇总（均值 ± 标准差）：**

| 解剖类别 | 分割模型 | DSC ↑ | IoU ↑ | ASSD (mm) ↓ | HD95 (mm) ↓ | NSD@1.0mm (%) ↑ | NSD@0.5mm (%) ↑ | RVD (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **股骨 Femur** | 2D U-Net | 0.9855 ± 0.0028 | 0.9714 | 0.237 ± 0.054 | 0.800 ± 0.142 | 97.52 | 80.61 | −0.48 |
| | 3D Full-Res | 0.9827 ± 0.0175 | 0.9666 | 0.725 ± 2.788 | 2.879 ± 12.263 | 96.74 | 80.36 | +0.08 |
| | **2D+3D 集成** | **0.9863 ± 0.0026** | **0.9729** | **0.223 ± 0.050** | **0.759 ± 0.079** | **98.03** | **81.88** | −0.51 |
| **胫骨 Tibia** | 2D U-Net | 0.9870 ± 0.0031 | 0.9744 | 0.208 ± 0.058 | 0.776 ± 0.170 | 97.63 | 85.71 | +0.13 |
| | 3D Full-Res | 0.9869 ± 0.0060 | 0.9743 | 0.447 ± 1.453 | 1.362 ± 5.983 | 97.27 | 86.09 | +0.25 |
| | **2D+3D 集成** | **0.9879 ± 0.0030** | **0.9761** | **0.195 ± 0.058** | **0.736 ± 0.147** | **97.99** | **87.05** | +0.13 |
| **股骨软骨 FC** | 2D U-Net | 0.9012 ± 0.0302 | 0.8215 | 0.241 ± 0.062 | 0.930 ± 0.280 | 96.47 | 85.80 | +0.61 |
| | 3D Full-Res | 0.8955 ± 0.0258 | 0.8117 | 0.256 ± 0.052 | 0.937 ± 0.298 | 96.56 | 85.33 | +0.96 |
| | **2D+3D 集成** | **0.9047 ± 0.0289** | **0.8272** | **0.232 ± 0.058** | **0.891 ± 0.267** | **96.84** | **86.69** | +0.59 |
| **内侧胫骨 MTC** | 2D U-Net | 0.8530 ± 0.0508 | 0.7470 | 0.243 ± 0.126 | 1.141 ± 0.887 | 95.66 | 87.21 | −0.74 |
| | 3D Full-Res | 0.8607 ± 0.0459 | 0.7582 | 0.230 ± 0.089 | 1.064 ± 0.755 | 96.13 | 88.13 | −0.88 |
| | **2D+3D 集成** | **0.8613 ± 0.0475** | **0.7593** | **0.228 ± 0.111** | **1.052 ± 0.819** | **96.23** | **88.21** | **−0.29** |
| **外侧胫骨 LTC** | 2D U-Net | 0.8767 ± 0.0398 | 0.7827 | 0.244 ± 0.065 | 1.222 ± 0.560 | 95.14 | 87.08 | +1.96 |
| | 3D Full-Res | 0.8753 ± 0.0412 | 0.7805 | 0.249 ± 0.072 | 1.221 ± 0.497 | 94.91 | 86.50 | +3.10 |
| | **2D+3D 集成** | **0.8805 ± 0.0396** | **0.7887** | **0.235 ± 0.065** | **1.154 ± 0.517** | **95.42** | **87.36** | +2.76 |
| **三类软骨均值** | 2D U-Net | 0.8770 ± 0.0324 | 0.7837 | 0.243 ± 0.063 | 1.098 ± 0.418 | 95.76 | 86.69 | +0.61 |
| | 3D Full-Res | 0.8772 ± 0.0306 | 0.7835 | 0.245 ± 0.053 | 1.074 ± 0.370 | 95.87 | 86.65 | +1.06 |
| | **2D+3D 集成** | **0.8821 ± 0.0313** | **0.7917** | **0.232 ± 0.058** | **1.032 ± 0.389** | **96.17** | **87.42** | +1.02 |
| **全 5 类均值** | 2D U-Net | 0.9207 ± 0.0198 | 0.8594 | 0.235 ± 0.050 | 0.974 ± 0.274 | 96.49 | 85.28 | +0.30 |
| | 3D Full-Res | 0.9202 ± 0.0197 | 0.8583 | 0.381 ± 0.764 | 1.492 ± 3.291 | 96.32 | 85.28 | +0.70 |
| | **2D+3D 集成** | **0.9241 ± 0.0191** | **0.8648** | **0.223 ± 0.047** | **0.918 ± 0.247** | **96.90** | **86.24** | +0.54 |

核心边界分析发现：
- **30/30 全项包揽第 1**：`2D+3D Ensemble` 在全部 5 类解剖结构的 6 项体积与表面边界指标上全部夺冠；按病例配对 Wilcoxon 检验，在全 5 类 ASSD 上击败 `2D` 达 `99/103` 例（*p* = 2.4×10⁻¹⁸）、击败 `3D` 达 `95/103` 例（*p* = 4.1×10⁻¹⁷），在三类软骨 DSC 上击败 `2D` 达 `92/103` 例（*p* = 1.1×10⁻¹⁴）、击败 `3D` 达 `72/103` 例（*p* = 1.7×10⁻⁶）。
- **彻底消除单 3D 骨骼极端离群点**：单 `3D Full-Res` 在 4 个骨骼结构上出现严重远端边界离群（`oaizib_476` 股骨 `HD95 = 80.43 mm`、`oaizib_435` 股骨 `72.26 mm` 与胫骨 `61.47 mm`、`oaizib_418` 股骨 `66.64 mm`），直接威胁下游纯骨骼配准；`2D+3D Ensemble` **100% 修正了全部 4 例离群点（降至 `0.73–1.01 mm`）**，将股骨 HD95 标准差压缩 **155 倍**。
- **2D 与 3D 的物理机制互补**：`2D` 凭借高平面内矢状分辨率（`0.365 mm`）在弧形股骨软骨上更优（`FC DSC 0.9012` vs `3D 0.8955`），而 `3D Full-Res` 凭借跨层三维上下文在薄层内侧胫骨软骨上占优（`MTC DSC 0.8607` vs `2D 0.8530`）；概率集成兼具两者优势。
- **KL 0–4 严重度分层边界稳健性（`n = 98`）**：从健康到中重度 OA，集成模型软骨边界精度几乎不衰减（`KL 0–1`: `ASSD = 0.235 mm`, `NSD@1mm = 95.91%`；`KL 2`: `0.216 mm`, `96.44%`；`KL 3–4`: `0.238 mm`, `96.23%`，全周期均优于单像素间距 `0.365 mm`）。

---

### 4.2 第二阶段：三层骨骼驱动配准质量控制（`n = 82 / 79 / 103`）

**表 2. 骨骼驱动 `uniGradICON` 三层配准定量质控汇总：**

| 配准质控层 | 样本数 $n$ | QC 通过率 | 股骨 Dice | 胫骨 Dice | 骨骼联合 ASSD (mm) | 骨骼联合 HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| **健康模板构建（`KL0_R`）** | 82 | **82 / 82（100.0%）** | `0.9833 ± 0.0013` | `0.9837 ± 0.0019` | `0.266 ± 0.020` | `0.771 ± 0.046` |
| **多评分者外部队列** | 79 | **78 / 79（98.7%）** *（唯 1 临界例胫骨 Dice `0.9375`）* | `0.9784 ± 0.0044` | `0.9729 ± 0.0070` | `0.375 ± 0.078` | `1.139 ± 0.309` |
| **独立测试队列** | **103** | **103 / 103（100.0%）** | **`0.9808 ± 0.0032`** | **`0.9753 ± 0.0050`** | **`0.337 ± 0.054`** | **`0.987 ± 0.207`** |
| **全量去重汇总** | **168** | **167 / 168（99.4%）** | `0.9799 ± 0.0040` | `0.9744 ± 0.0061` | `0.351 ± 0.069` | `1.048 ± 0.271` |

103 例独立测试集骨骼配准平均表面误差（`ASSD = 0.337 mm`）达亚体素级，且股骨 Dice（`0.9808`）与建模板源样本（`0.9833`）高度一致，证明冻结模板具有良好的跨个体解剖泛化性。

---

### 4.3 第三阶段：103 例端到端 20 亚区形态学一致性（`2,060` 亚区）

在完整 **103 例独立测试集（`103 × 20 = 2,060` 组亚区对）**上，固定同一份冻结模板配准结果，严格对比自动分割与专家手工金标准掩膜计算的 20 亚区形态学一致性：

![103 例独立测试集全量基准评估与均衡 KL 0-4 外部验证](assets/test103_independent_benchmark_zh.png)

**表 3. 103 例独立测试集自动分割→20 亚区形态学一致性对比（`n = 2,060` 亚区对）：**

| 指标 | 分割模型 | Bias | MAE ↓ | RMSE ↓ | Pearson *r* ↑ | CCC ↑ | 配对 Wilcoxon（对比集成） |
|---|---|---:|---:|---:|---:|---:|---|
| **平均厚度 (mm)** | 2D U-Net | +0.0001 | 0.171 | 0.244 | 0.9175 | 0.9168 | *p* = 0.017（集成更优） |
| | 3D Full-Res | +0.0081 | 0.183 | 0.262 | 0.9058 | 0.9052 | *p* = 0.00077（集成更优） |
| | **2D+3D 集成** | +0.0012 | **0.169** | **0.238** | **0.9217** | **0.9209** | **第 1（最优）** |
| **软骨体积 (mm³)** | 2D U-Net | −0.36 | 78.31 | 127.83 | 0.9931 | 0.9931 | *p* = 0.0011（集成更优） |
| | 3D Full-Res | +3.96 | 80.96 | 132.84 | 0.9926 | 0.9925 | *p* = 6.7×10⁻⁵（集成更优） |
| | **2D+3D 集成** | +1.11 | **74.84** | **121.24** | **0.9938** | **0.9938** | **第 1（最优）** |
| **覆盖面积 cAB (mm²)** | 2D U-Net | +4.26 | 24.83 | 42.33 | 0.9965 | 0.9964 | *p* = 0.024（集成更优） |
| | 3D Full-Res | +0.42 | 24.84 | 43.68 | 0.9962 | 0.9962 | *p* = 0.094（集成占优） |
| | **2D+3D 集成** | +3.81 | **23.98** | **41.26** | **0.9966** | **0.9966** | **第 1（最优）** |
| **全层缺损 FCL (%)** | 2D U-Net | +0.29 | 1.302 | 3.299 | 0.7790 | 0.7772 | *p* = 0.032（集成更优） |
| | 3D Full-Res | +0.46 | 1.367 | 3.425 | 0.7738 | 0.7706 | *p* = 0.110（集成占优） |
| | **2D+3D 集成** | +0.30 | **1.276** | **3.216** | **0.7900** | **0.7881** | **第 1（最优）** |

**`2D+3D Ensemble`** 包揽全部 4 项下游形态学指标第 1，证实阶段 1 的表面边界精度优势能够稳定传递至阶段 3 的 20 亚区定量指标。

---

### 4.4 第四阶段：79 例三医师上限对标与分层敏感性检验

在 79 例多评分者队列上分别对照三位独立放射科评分者（`0–10` 级映射至 `grade × 10%`）及商业软件 Chondrometrics/POMA（`COMMON16_PAIRED`: `1,264` 亚区对；`ALL20`: `1,580` 亚区对），完整明细见 [docs/VALIDATION.md](docs/VALIDATION.md)。

![多评分者验证与 OA 空间标志物发现](assets/validation_kl_discovery_zh.png)

**表 4. 人类医师间一致性上限 vs 本系统全自动流程（`COMMON16_PAIRED`, `n = 1,264`）：**

| 评估对象 | 10% 容差 pHR ↑ | ±1 级一致率 ↑ | MAE（级） ↓ | QWK ↑ |
|---|---:|---:|---:|---:|
| **医师 vs 医师（人工一致性上限，3 组两两互评）** | **0.973** | **97.3%** | **0.196** | **0.953** |
| **本系统 — 人工金标准掩膜（对比 3 位医师）** | **0.900** *（对比中位：0.904）* | **93.1%** | **0.388** | **0.810** |
| **本系统 — 全自动 `2D+3D 集成`（对比 3 位医师）** | **0.896** *（对比中位：0.901）* | **92.5%** | **0.456** | **0.747** |
| Chondrometrics / POMA（对比 3 位医师） | 0.706 *（对比中位：0.710）* | 74.9% | 1.296 | 0.432 |

- **ALL20 全部 20 亚区（`n = 1,580`）**：使用人工金标准掩膜的三医师平均 `pHR@10% = 0.908`（对比中位 **`0.916`**，±1 级 **`94.4%`**，`MAE = 0.32` 级，`QWK = 0.819`）；全自动 `2D+3D Ensemble` 仍达 **`0.905`**（对比中位 **`0.914`**，±1 级 **`93.9%`**，`QWK = 0.757`），达到 **人类医师上限的 92%**、领先 Chondrometrics **+19.0 个百分点**，并高于 CartiMorph 原论文约 `0.85` 的基准。
- **未见测试子集分层敏感性检验（79 例中 `65` 例开发池 vs `14` 例完全未见测试集）**：在分割模型与健康模板均 100% 未见过的 `14` 例测试子集上，全自动 `2D+3D Ensemble` 取得 **`pHR@10% = 0.8973`**（`COMMON16`）与 **`0.9071`**（`ALL20`），与 `65` 例开发池子集（`0.8952` / `0.9046`）完全持平且略高，并领先同子集 Chondrometrics（`0.6622`）达 **+23.5 个百分点**。
- **与 Chondrometrics/POMA 无校准外部对照（4 个聚合间室，`n = 316`）**：软骨体积 `r = 0.858, CCC = 0.830`；平均厚度 `r = 0.792, ρ = 0.787`；覆盖面积 cAB `r = 0.646, ρ = 0.651`；FCL `r = 0.573`。

---

### 4.5 第五阶段：KL 0–4 空间生物标志物挖掘与一页式临床报告

![真实病例 KL 0 至 KL 4 膝关节三维软骨退变演化图](assets/kl_3d_progression_zh.png)

基于全自动 **`2D+3D Ensemble`** 20 亚区定量输出，在 **98 例均衡独立外部测试集（`KL0=21, KL1=12, KL2=22, KL3=28, KL4=15`）** 上验证跨模态 X 线 KL 分级关联，并与 79 例多评分者队列交叉印证。

**表 5. 98 例均衡独立测试集全自动 `2D+3D Ensemble` 核心 KL 标志物排名：**

| 特征 | 类型 | Spearman *ρ* | BH-FDR *q* | 校正年龄/BMI/性别偏 *ρ* | 中位数 `KL0 → KL3 → KL4` | AUC (`KL ≥ 3`) | AUC (`KL ≥ 2`) |
|---|---|---:|---:|---:|---|---:|---:|
| **`grad_cMTC_vs_periMTC`** | 空间派生 | **−0.613** | 2.1×10⁻⁹ | −0.563 | `+0.84 → +0.52 → +0.19 mm` | **0.893** | **0.778** |
| **`grad_ccMFC_vs_periMFC`** | 空间派生 | **−0.593** | 6.9×10⁻⁹ | **−0.614** | `+0.19 → −0.41 → −0.83 mm` | 0.877 | 0.733 |
| **`rel_aLFC_Th`** | 空间派生 | **+0.565** | 4.9×10⁻⁸ | +0.516 | `1.04 → 1.12 → 1.21` | 0.835 | 0.703 |
| **`rel_ccMFC_Th`** | 空间派生 | **−0.537** | 3.1×10⁻⁷ | −0.564 | `1.10 → 0.93 → 0.75` | 0.846 | 0.716 |
| **`ccMFC_Th`** | 原始 20 亚区 | **−0.505** | 2.5×10⁻⁶ | −0.556 | `3.28 → 2.85 → 2.15 mm` | 0.841 | 0.674 |
| **`cMTC_Th`** | 原始 20 亚区 | **−0.461** | 3.3×10⁻⁵ | −0.440 | `3.01 → 2.75 → 2.55 mm` | 0.797 | 0.693 |
| **`ccMFC_FCL`** | 原始 20 亚区 | **+0.400** | 4.7×10⁻⁴ | +0.347 | 右尾递增 | 0.605 | 0.569 |
| **`cMTC_FCL`** | 原始 20 亚区 | **+0.392** | 6.4×10⁻⁴ | +0.360 | 右尾递增 | 0.593 | 0.562 |
| **`aLFC_Vol`** | 原始 20 亚区 | **+0.354** | 0.0025 | +0.238 | `3213 → 3843 → 4063 mm³` | 0.707 | 0.665 |

**表 6. 98 例均衡独立测试集嵌套 5 折交叉验证分期 AUC：**

| 临床判别任务 | 人口学基线（年龄/BMI/性别） | 全自动集成（原始 80 特征） | 全自动集成（空间派生特征） | 人工金标准（全特征） |
|---|---:|---:|---:|---:|
| **中重度 OA（`KL ≥ 3 vs 0–2`，43 vs 55）** | 0.715 ± 0.075 | 0.926 ± 0.043 | **0.958 ± 0.036** | 0.953 ± 0.039 |
| **放射学 OA（`KL ≥ 2 vs 0–1`，65 vs 33）** | 0.718 ± 0.122 | 0.785 ± 0.078 | **0.802 ± 0.101** | 0.818 ± 0.096 |

核心临床发现：
- **KL 0→4 中央−边缘厚度梯度单调反转**：正常膝关节中央承重软骨厚于周边边缘（`KL 0`：`+0.84 mm` / `+0.19 mm`）；随 OA 进展，内侧承重磨损令梯度单调变平直至反转（`KL 4`：`+0.19 mm` / `−0.83 mm`），驱动全自动 `KL ≥ 3` 分期达到 **`AUC = 0.958`**。
- **内侧承重主导与前外侧股骨重塑**：内侧承重亚区（`ccMFC`、`cMTC`）变薄效应量达外侧承重区的 **7.6 倍**（79 例队列），并稳定伴随前外侧股骨（`aLFC`）相对增厚重塑信号（`rel_aLFC_Th`：98 例 `ρ = +0.565`，79 例 `ρ = +0.547`）。
- **跨软件复现与混杂独立性**：股骨空间厚度离散度 `thick_cv_FC`（79 例 `ρ = +0.548`，98 例 `ρ = +0.323`）在独立商业软件 Chondrometrics 上以 `ρ = +0.720` 复现；所有核心空间特征校正年龄、BMI、性别后仍高度稳健（`|偏 ρ| = 0.516 – 0.614`）。

<details>
<summary>单病例全自动一页式膝关节 MRI 定量分析报告样例（KL-4 重度 OA）</summary>

![单病例全自动一页式膝关节 MRI 定量报告样例](assets/clinical_report_sample_kl4.png)

</details>

---

## 5. 工程实现、计算耗时与命令行复现

### 单卡计算开销（NVIDIA RTX 3060 Laptop GPU, 6 GB 显存）
- **阶段 1（`nnU-Net v2` `2D + 3D Full-Res` 概率集成）**：约 25–40 秒/例（GPU 滑动窗口推理 + 实时概率融合）。
- **阶段 2（`uniGradICON` 纯骨骼配准 + 质控）**：约 15–20 秒/例（零样本前向配准 + 标签形变 + 骨骼 Dice/ASSD/HD95 计算）。
- **阶段 3（`morphology_gpu.py` GPU 20 亚区 + 4 间室形态学）**：约 1.5–2.5 秒/例。
- **端到端总耗时**：普通消费级 6 GB 显卡上 **< 1 分钟/例**。

### 仓库结构

```text
.
├── segment_nnunet.py                # nnU-Net v2 命令行推理（2d / 3d_fullres / 3d_cascade_fullres）与集成
├── build_kl0_template.py            # 基于骨骼驱动 uniGradICON 的 KL=0 健康模板构建脚本
├── register_unigradicon.py          # 骨骼驱动 uniGradICON 模板到受试者配准与自动 QC
├── morphology_gpu.py                # GPU 加速 20 亚区软骨形态学与 FCL 核心计算引擎
├── surface_export.py                # 真实分析骨面覆盖 VTP 导出器（NIfTI RAS / mm）
├── thickness_export.py              # 面片厚度与分区 FCL VTP 导出器
├── clinical_report.py               # 通用一页式 A4 PDF/PNG 定量报告与空间标志物引擎
├── kl_predictor.py                  # 纯 NumPy KL 0–4 有序分级推断与驱动特征解释
├── train_kl_predictor.py            # 冻结 KL 权重训练脚本（输出 models/kl_ordinal_v1.json）
├── models/
│   └── kl_ordinal_v1.json           # 冻结有序 Logistic 模型系数（5 折 OOF AUC≥3=0.946）
├── batch_morphology.py              # 批量配准 + 形态学计算入口
├── test_morphology_gpu.py           # 合成数据与核心几何回归测试
├── requirements.txt                 # 核心算法 Python 依赖列表
├── app/
│   ├── server/                      # FastAPI 后端服务（直接调用根目录脚本，零代码副本）
│   └── client/                      # PyQt5 + VTK 桌面可视化工作站（Knee MRI Studio）
├── tests/                           # 导出、报告、API 与客户端辅助函数单元测试
├── validation/
│   ├── compare_chondrometrics.py    # 与 Chondrometrics/POMA 外部指标对照脚本
│   └── compare_fcl_paper_phr.py     # 论文式多评分者 FCL pHR 验证脚本
├── docs/
│   ├── VALIDATION.md                # 完整定量验证总账报告
│   └── UI_GUIDE.md                  # 桌面客户端与 API 服务安装、接口与离线演示指南
├── assets/                          # 论文级流程架构与五阶段验证主图
├── LICENSE                          # CC BY-NC 4.0 许可证
└── README.md                        # 英文技术报告与文档
```

### 环境安装

```bash
git clone https://github.com/zqcm76/Knee-MRI-Analysis-System.git
cd Knee-MRI-Analysis-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 运行要求：Python **3.10+**、NVIDIA CUDA GPU（建议 6 GB 及以上显存）、支持 CUDA 的 PyTorch、`nnunetv2` 与 `unigradicon`。可通过 `nnUNetv2_predict --help`、`unigradicon-register --help` 与 `unigradicon-warp --help` 检查命令行环境。

### 命令行快速复现

#### 1. 自动分割（`nnU-Net v2`, `-f all`）

```bash
# 直接调用 nnU-Net v2 命令行（支持 2d / 3d_fullres / 3d_cascade_fullres）
nnUNetv2_predict -i /path/to/images -o /path/to/pred_2d -d 1 -c 2d -f all --save_probabilities
nnUNetv2_predict -i /path/to/images -o /path/to/pred_3d -d 1 -c 3d_fullres -f all --save_probabilities
nnUNetv2_ensemble -i /path/to/pred_2d /path/to/pred_3d -o /path/to/pred_ensemble -np 1

# 或使用封装脚本（逐例自动清理 .npz 概率图，支持自动衔接 3d_lowres → 3d_cascade_fullres）
python segment_nnunet.py \
  -i /path/to/images \
  -o /path/to/pred_ensemble \
  -d 1 -c 2d 3d_fullres -f all \
  --ensemble --keep-individual
```

#### 2. 健康模板构建（可选，一次性执行）与骨骼驱动配准

```bash
# 从开发池健康膝构建左右侧 KL=0 模板
python build_kl0_template.py \
  --manifest manifests/train.csv \
  --knee-side right \
  --out-dir templates/KL0_R \
  --iterations 2 \
  --bone-dilation-mm 4.0

# 单病例配准（追加 --run-morphology 可直接衔接形态学计算）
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

#### 3. GPU 20 亚区形态学计算（单病例 / 批量）

```bash
# 单病例计算（追加 --export-coverage-surfaces 可同步导出桌面端所需 VTP 表面网格）
python morphology_gpu.py \
  --seg /path/to/subject_seg.nii.gz \
  --registration /path/to/case_out/warped_template_seg.nii.gz \
  --knee-side right \
  --output /path/to/case_out/MorphQuant.csv \
  --save-meta-json /path/to/case_out/MorphQuant_meta.json \
  --export-coverage-surfaces

# 批量运行（manifest 含 id,image,seg,knee_side 四列）
python batch_morphology.py \
  --manifest manifests/cases.csv \
  --template-root templates \
  --output-root registrations
```

单病例输出：`MorphQuant.csv`（`4 项指标 × 20 亚区`）、`MorphQuant_Compartments.csv`（`MTC`/`cMFC`/`LTC`/`cLFC` 合并间室域指标）、`FCL_Areas.csv`（`tAB`/`cAB`/`dAB`/`FCL` 审计表）、`MorphQuant_meta.json`、`registration_qc.json`，以及（启用 `--export-coverage-surfaces` 时）`{femur,tibia,bone}_coverage.vtp`、`{femur,tibia}_thickness.vtp` 与对应 manifest。可配合 `clinical_report.py` 生成一页式 A4 PDF/PNG 定量报告。

#### 4. 桌面可视化工作站与 API 服务（`app/`）

仓库集成了一套零算法副本的 **FastAPI + PyQt5/VTK** 桌面系统（`Knee MRI Studio`）：
- **支持 `2D + 3D Full-Res` 概率集成模式选择**（常驻 `ModelCache` 复用与内存概率融合），通过 `/health` 自动探测 GPU/CPU、可用模型与左右膝模板；
- **简洁绿/灰 3D 软骨覆盖可视化**（绿色覆盖、灰色其余骨面，完整 `dAB` 缺损与 FCL 数据保留于热力图及定量报告）、部件透明度实时预览、2D 滚轮切层、软骨三分色与患者/模板骨骼配准轮廓叠加；
- **厚度与分区 FCL 交互式热力图**（含 `vtkCellPicker` 鼠标悬停/点击读数与 PNG 截图导出）；
- **3 标签页定量报告**（AI 推断 **KL 0–4 有序分级概率分布与驱动特征**、OA 空间生物标志物、`KL=0` 雷达图、可排序 20 亚区色标表、间室与 `tAB/cAB/dAB` 审计、CSV / A4 PDF / PNG 导出）及**结构化配准质控弹窗**；
- **服务端状态持久化与脱机本地结果目录加载**（答辩可无 GPU 秒开典型病例演示）。

```bash
# 终端 1：启动 FastAPI 后端
uvicorn app.server.server_app:app --host 127.0.0.1 --port 8000

# 终端 2：启动 PyQt5 + VTK 桌面客户端
python -m app.client.launcher
```

完整安装、环境变量、REST API 说明与脱机演示步骤见 [docs/UI_GUIDE.md](docs/UI_GUIDE.md)。

#### 5. 代码检查与回归测试

```bash
python -m py_compile segment_nnunet.py build_kl0_template.py register_unigradicon.py \
  morphology_gpu.py surface_export.py thickness_export.py clinical_report.py \
  batch_morphology.py test_morphology_gpu.py \
  validation/compare_chondrometrics.py validation/compare_fcl_paper_phr.py

python test_morphology_gpu.py
python -m unittest discover -s tests -v
```

---

## 6. 讨论、失效边界分析与局限性

1. **终末期碎片化软骨的局部边界极值**：尽管 `KL 3–4` 重度 OA 的整体软骨表面精度仍保持亚体素级（`ASSD = 0.238 mm`, `NSD@1mm = 96.23%`），在少数内侧大面积裸露的 `KL 4` 病例中，残余孤立小软骨岛会导致局部 HD95 升高（全集最差单例为 `oaizib_491`，`KL 4`，`MTC HD95 = 7.87 mm`, `DSC = 0.717`）。
2. **重度病灶 FCL 偏低压缩权衡**：在部分重度 OA 病灶中，定量 FCL 百分比相较医师视觉分级略向低值压缩；若采用更激进的裸露面扩张策略则会明显降低健康区域（`0%` FCL）的特异度，因此默认参数优先维持特异度与整体多医师 pHR 的最佳平衡。
3. **序列域与左右侧范围**：当前定量基准基于 OAI 3T 矢状位 3D-DESS MRI（`0.365 × 0.365 × 0.70 mm³`）；应用时应严格区分右膝（`KL0_R`）与左膝（`KL0_L`）模板。未来工作将拓展至多厂商/多序列（3D-SPACE、IW-TSE）域泛化、髌骨软骨亚区扩展以及 12–48 个月纵向随访敏感性（SRM）验证。

---

## 7. 数据获取、引用与许可协议

### 数据与权重获取
受数据使用协议限制，本仓库不直接分发受试者 MRI、分割掩膜、训练好的 nnU-Net 权重、人工评分表及 Chondrometrics/POMA 原始数据：
- **OAI / OAI-ZIB / OAIZIB-CM 数据集**：请按官方协议从 [Osteoarthritis Initiative (OAI)](https://nda.nih.gov/oai/) 与 [CartiMorph](https://github.com/YongchengYAO/CartiMorph) 获取。
- **uniGradICON 预训练权重**：首次运行 `unigradicon` 时由官方包自动下载。

### 引用与致谢
本系统基于 **nnU-Net**、**uniGradICON** 与 **CartiMorph** 构建。如本仓库对你的研究有所帮助，请引用：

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

### 许可证
本项目采用与上游 CartiMorph 一致的 **Creative Commons Attribution-NonCommercial 4.0 International（[CC BY-NC 4.0](LICENSE)）** 许可协议。`nnunetv2`、`unigradicon`、`PyTorch` 等第三方依赖分别遵循其各自许可证。本项目为独立学术研究实现，并非 nnU-Net、uniGradICON 或 CartiMorph 官方发布版本。
