# BoneAnchor 桌面可视化工作站与 API 服务使用指南

> **仅限科研使用。** 本桌面客户端与后端服务并非医疗器械，不得直接用于临床诊断、治疗决策或患者管理。

---

## 1. 系统架构（单一真源设计）

桌面系统以 **前后端解耦** 架构直接集成在仓库根目录下的 `app/` 目录中，**不复制任何核心算法脚本**：

- **`app/server/`（FastAPI 后端）**：直接调度仓库根目录的 `segment_nnunet.py`、`register_unigradicon.py`、`morphology_gpu.py --export-coverage-surfaces` 以及 `clinical_report.py`；负责病例上传校验（`.nii` / `.nii.gz`）、`case.json` 状态持久化、异步任务队列、实时日志读取、OA 空间生物标志物汇总与按需生成 A4 PDF/PNG 报告。
- **`app/client/`（PyQt5 + VTK 桌面端）**：提供四视图（3D + Axial / Sagittal / Coronal）、简洁绿/灰 3D 软骨覆盖展示、骨骼配准轮廓叠加、股/胫骨厚度与分区 FCL 热力图（含 `vtkCellPicker` 悬停/点击读数）、3 标签页定量分析报告、结构化配准 QC 以及脱机历史病例回看。

```text
app/
├── server/
│   ├── server_app.py             # FastAPI 路由、持久化、/health、/summary、报告导出
│   ├── analysis_service.py       # 调度根目录核心脚本与能力自动探测
│   ├── segment_service.py        # 常驻 ModelCache、内存 Ensemble 融合与磁盘回退推理
│   ├── timing.py                 # 分阶段耗时上下文计时器
│   ├── seg_profile.py            # 可选 nnU-Net 内部函数级性能剖析
│   └── requirements-server.txt   # 服务端依赖
└── client/
    ├── launcher.py               # 带启动画面的桌面端入口（推荐）
    ├── app.py                    # 主窗口与渲染/任务编排
    ├── api_client.py             # REST API 封装
    ├── AnalysisWorker.py         # 异步任务/健康检查/日志/历史加载/报告下载线程
    ├── case_loader.py            # 纯 Python 离线病例目录扫描与读数格式化
    ├── vtk_loader.py             # NIfTI/VTP 加载、3D 软骨覆盖着色、骨骼轮廓与三分色软骨叠加
    ├── widgets/                  # AnalysisDialog / MetricsDialog / QcDialog / HistoryDialog / ThicknessViews 等
    ├── assets/                   # 应用图标
    └── requirements-client.txt   # 客户端依赖
```

---

## 2. 环境安装

建议将服务端（需要 CUDA、PyTorch、`nnunetv2`、`unigradicon`）与客户端（PyQt5、VTK）分别安装或按需安装到同一 Python 3.10+ 环境中。

### 服务端环境

先按本机 CUDA 版本安装支持 GPU 的 PyTorch，再安装服务端依赖：

```bash
pip install -r app/server/requirements-server.txt
pip install matplotlib
```

> `matplotlib` 用于 `clinical_report.py` 生成一页式 A4 PDF/PNG 定量报告；若仅调用 `/summary` 计算指标与空间标志物，无需 `matplotlib`。

### 客户端环境

```bash
pip install -r app/client/requirements-client.txt
```

---

## 3. 模型权重、健康模板与环境变量

### 目录规范

1. **nnU-Net v2 模型权重**（支持 `2d` 与 `3d_fullres`；两者同时存在时自动启用 `ensemble` 为默认模式）：
   ```text
   <nnUNet_results>/
   └── Dataset001_KneeSeg/
       ├── nnUNetTrainer__nnUNetPlans__2d/
       │   ├── dataset.json
       │   ├── plans.json
       │   └── fold_all/checkpoint_final.pth
       └── nnUNetTrainer__nnUNetPlans__3d_fullres/
           ├── dataset.json
           ├── plans.json
           └── fold_all/checkpoint_final.pth
   ```
2. **健康 `KL=0` 模板**（默认位于仓库 `templates/` 下）：
   ```text
   templates/
   ├── KL0_R/
   │   ├── KL0_template_dess.nii.gz
   │   └── KL0_template_seg.nii.gz
   └── KL0_L/  （可选，配置后自动开放左膝配准）
       ├── KL0_template_dess.nii.gz
       └── KL0_template_seg.nii.gz
   ```

### 环境变量

| 变量 | 作用 | 默认值 |
|---|---|---|
| `nnUNet_results` | nnU-Net v2 权重根目录 | 优先仓库 `nnUNet_results/`，其次上层 `../../nnUNet_results/` |
| `KNEE_DATASET_ID` | nnU-Net 数据集编号 | `1` |
| `KNEE_MODEL_DIR` | 指定单个自定义模型目录（覆盖自动探测） | 未设置 |
| `KNEE_TEMPLATE_DIR` | 健康模板根目录 | 仓库 `templates/` |
| `KNEE_DATA_DIR` | 服务端病例与任务输出目录 | `app/server/temp/cases` |
| `KNEE_PROJECT_ROOT` | 项目根目录覆盖 | 仓库根目录 |
| `KNEE_MEMORY_ENSEMBLE` | `ensemble` 模式使用内存概率融合（`0` 回退磁盘 `.npz` 融合） | `1` |
| `KNEE_KEEP_MODELS_LOADED` | 是否在任务结束后将模型常驻于 `ModelCache`（`0` 每次推理后卸载释放显存） | `1` |
| `KNEE_PROFILE_SEG` | 开启 nnU-Net 内部函数级耗时剖析 | `0` |
| `KNEE_PROFILE_MORPH` | 向 `morphology_gpu.py` 传入 `--profile` 输出 CUDA 分阶段耗时 | `0` |
| `KNEE_SERVER_URL` | 客户端连接的后端服务地址 | `http://127.0.0.1:8000` |

> 启动后服务端通过 `GET /health` 自动上报 GPU/CPU 设备信息、可用分割模式（`ensemble` / `2d` / `3d_fullres`）及已配置的左右膝模板，客户端据此动态更新界面与侧别默认项。

---

## 4. 快速启动

### 一键双击启动（Windows 推荐）

仓库根目录提供两个双击启动脚本，会自动启动后端 `uvicorn`、等待 `/health` 就绪后拉起 `knee_ui` 桌面客户端；关闭客户端窗口时自动回收本次启动的后端进程（若检测到 `8000` 端口已有后端在运行，则直接复用且不会在退出时关闭它）：

- **`Start_BoneAnchor.bat`**：双击运行，保留轻量启动日志窗口，适合首次验证或排障。
- **`Start_BoneAnchor_Silent.vbs`**：双击运行，无黑框静默启动（出错时会弹出系统提示框）。

可通过环境变量自定义解释器路径：`KNEE_SERVER_PYTHON`（默认自动查找 `myenv`）、`KNEE_CLIENT_PYTHON`（默认自动查找 `knee_ui`）。后端启动日志写入 `app/server/temp/launcher_server.log`。

> 也可通过命令行调试：`python app/start_studio.py --dry-run`（查看自动探测到的解释器路径）。

### 手动分别启动

在**仓库根目录**分别启动服务端和客户端：

```powershell
# 终端 1：启动 FastAPI 后端服务
uvicorn app.server.server_app:app --host 127.0.0.1 --port 8000

# 终端 2：启动 PyQt5 + VTK 桌面客户端（推荐带启动画面入口）
python -m app.client.launcher
# 或直接启动主窗口
python -m app.client.app
```

> 若服务端运行在远端 GPU 服务器，在启动客户端前设置 `KNEE_SERVER_URL=http://<server-ip>:8000` 即可。

---

## 5. 功能使用与离线演示指南

### 在线全流程分析

1. 启动客户端后，顶栏自动异步探测 `/health` 并显示连接状态、GPU 型号及可用模板。
2. 点击 **“打开文件”** 选择 `.nii` 或 `.nii.gz` 3D-DESS 膝关节 MRI，确认顶栏左右膝侧别。
3. 点击 **“分析”**，在弹窗中选择分割模式（推荐 **`2D + 3D 集成（推荐，高精度）`**，也可选快速 `2D U-Net` 或 `3D Full-Res`），然后点击 **“一键分析”** 或按步骤运行（分割 → 配准 → 计算指标）。
4. 任务执行期间，进度窗支持展开 **“显示运行日志”** 实时轮询后端日志；点击 **“停止等待”** 仅停止本地等待而不取消服务端计算，后续可通过 **“更多 → 继续等待”** 恢复查询。

### 四视图与 3D 可视化交互

- **3D 软骨覆盖区域可视化**：3D 骨面覆盖视图统一以绿色表示软骨覆盖、灰色表示其余骨面（简洁直观，不重置视角）；底层 `dAB` 缺损数据完整保留，可在 **FCL 分区热力图** 与 **指标报告** 中定量查看。
- **部件透明度实时预览**：在 **“显示设置 → 部件与透明度”** 中勾选或拖动滑块即时刷新 3D 显示。
- **2D 三视图交互**：标题已明确标注 `轴位 (Axial · Z)`、`矢状位 (Sagittal · X)`、`冠状位 (Coronal · Y)`；支持**鼠标滚轮切层**与右侧滑块/方向键逐层浏览。
- **Mimics 风格三视图十字线联动（默认开启，快捷键 `C` 切换）**：在任一 2D 切片上**左键点击或拖动**，其余两个正交切面与 3D 光标球实时同步跳至该位置，底部状态栏显示体素坐标、`RAS (mm)`、MRI 灰度与当前分割组织名称；**`Ctrl + 左键`** 点击 3D 表面可反查并同步三视图切面；**`Shift + 左键拖动`** 保留窗宽窗位（W/L）调节；按 **`C`** 键或通过 **“显示设置”** 可一键显示/隐藏十字线。
- **视窗放大与单图最大化**：2D 切片默认采用紧凑正交投影充满视窗；每个子视图右上角提供 **`＋` / `－` / `适应`** 缩放按钮（2D 也支持 **`Ctrl + 滚轮`** 无级缩放）与 **`⛶`** 单图最大化按钮（再次点击或按 **`Esc`** 恢复四视图）。
- **软骨三分色与骨骼配准轮廓**：患者软骨叠加按 `FC`（绿）/ `MTC`（黄）/ `LTC`（橙）区分；勾选 **“MRI 叠加骨骼配准轮廓”** 可同屏对比患者骨骼（琥珀色）与配准模板骨骼（青色）边界。
- **“更多 → 恢复默认”**：同时恢复切片位置、初始窗宽窗位（W/L）、全部相机视角与默认叠加开关。

### 厚度 / 分区 FCL 热力图窗

- 股骨与胫骨双窗口共享统一物理色标上限（mm），可一键切换 **软骨厚度** / **分区 FCL（0–100%）**。
- **实时拾取读数**：鼠标悬停或点击 3D 表面，底部状态栏通过 `vtkCellPicker` 实时显示所属 20 亚区 ROI、覆盖/缺损状态、局部厚度（mm）与亚区 FCL（%）。
- 点击 **“保存截图”** 可直接导出高清 PNG。

### 定量报告与配准质控

- **“指标报告”**（3 标签页）：
  1. *概览与 OA 空间标志物*：4 张 KPI 卡片（含 **AI 推断 KL 0–4 等级与期望值**）、**KL 0–4 概率分布条与 Top-4 驱动特征**（`P(KL≥2)` / `P(KL≥3)` / `P(KL≥4)`，基于 `models/kl_ordinal_v1.json`，5 折 OOF `AUC(≥3)=0.946`、`AUC(≥2)=0.830`、`±1级=86.5%`）、四间室厚度雷达图（对比 21 例 `KL=0` 健康参考）与 5 项空间生物标志物对照表；
  2. *20 亚区定量明细*：支持数值列排序与 FCL 严重度色标高亮（绿 `<5%` / 橙 `5–20%` / 红 `≥20%`）；
  3. *四间室汇总与面积审计*：`MTC / cMFC / LTC / cLFC` 合并域指标及 `tAB / cAB / dAB` 审计表；
  - 底部提供 **“导出 CSV”**（UTF-8 BOM，Excel 可直接打开中文）、**“导出 A4 报告 (PDF)”** 与 **“导出报告图 (PNG)”**。
- **“更多 → 配准质控”**：结构化表格展示股骨/胫骨/联合 `Dice`、`ASSD`、`HD95` 及 103 例基准参考与通过徽章，并可展开查看原始 JSON。

### 脱机离线演示（推荐答辩使用）

无需启动服务端或 GPU 即可秒开已有病例：

1. 点击 **“更多 → 历史/本地”**；
2. 切换到 **“本地离线结果目录”** 标签页；
3. 支持自动识别三种目录布局：
   - 服务端病例目录：`app/server/temp/cases/<case_id>/`
   - 客户端缓存目录：`app/client/cache/<case_id>/`
   - 科研输出目录：如 `registrations/oaizib_005/`（若目录内不含原始 MRI，点击右侧 **“指定 MRI”** 补充对应 `*_0000.nii.gz` 即可完整叠加显示）
4. 点击 **“离线加载”**，所有已存在的分割、配准、3D 覆盖/厚度热力图、质控与定量报告均会立即加载。

---

## 6. REST API 一览

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 返回设备（CUDA GPU 型号/显存或 CPU）、可用模板与分割模式 |
| `POST /cases` | 上传 `.nii` / `.nii.gz` 影像与 `knee_side`，校验失败自动回滚目录 |
| `GET /cases` | 列出所有磁盘持久化历史病例及完成阶段 |
| `GET /cases/{case_id}` | 获取单病例元数据与状态 |
| `DELETE /cases/{case_id}` | 删除非运行中病例及其缓存文件 |
| `POST /cases/{case_id}/tasks/{operation}?seg_mode=...` | 提交 `segmentation` / `registration` / `morphometry` / `analysis` 任务 |
| `GET /tasks/{task_id}` | 查询任务状态（`queued` / `running` / `completed` / `failed`） |
| `GET /tasks/{task_id}/log?tail=80` | 读取任务末尾日志行 |
| `GET /cases/{case_id}/metrics` | 获取 20 亚区定量 JSON |
| `GET /cases/{case_id}/summary` | 获取 20 亚区、4 间室、面积审计、OA 空间标志物与风险分级 |
| `GET /cases/{case_id}/files/{name}` | 下载产物：`input`、`segmentation`、`registration`、`qc`、`metrics`、`compartments`、`areas`、`metadata`、`bone_coverage`、`coverage_manifest`、`femur_thickness`、`tibia_thickness`、`thickness_manifest`、`report_pdf`、`report_png`（后两者支持按需自动生成） |

---

## 7. 测试与校验

```bash
# 语法检查
python -m py_compile morphology_gpu.py surface_export.py thickness_export.py clinical_report.py \
  app/server/server_app.py app/server/analysis_service.py app/server/segment_service.py \
  app/client/app.py app/client/launcher.py app/client/api_client.py app/client/AnalysisWorker.py \
  app/client/case_loader.py app/client/vtk_loader.py

# 形态学核心回归测试（需 CUDA 环境）
python test_morphology_gpu.py

# 表面/厚度导出、报告引擎、API 与客户端辅助函数单元测试
python -m unittest discover -s tests -v
```
