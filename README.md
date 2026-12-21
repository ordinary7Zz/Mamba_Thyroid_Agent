# Mamba_Thyroid_Agent

甲状腺超声 **Mamba 双任务分割/分类** 与 **多专家级联 Agent** 的研究仓库。

- **推理与级联**：[`MambaThyroid/`](MambaThyroid/)（配置、pipeline、权重加载）
- **训练**：[`MambaThyroidTrain/`](MambaThyroidTrain/)（Mamba 双任务 + Radiomics/AutoGluon）

细节分别见各目录 README。

---

## 环境

推理、级联和训练都使用本机 conda 环境 **`mamba_thyroid`**（Python 3.11，torch 2.6 + CUDA 11.8）。先激活，再执行后面的命令：

```bash
source ~/miniconda3/bin/activate
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid

# 确认
which python
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

该环境已包含 torch。`requirements.txt` 不会安装或覆盖 torch。若需补依赖：

```bash
cd MambaThyroidTrain
pip install -r requirements.txt
pip install -e ../MambaThyroid --no-deps
```

---

## 仓库布局

| 路径 | 角色 |
|------|------|
| **[`MambaThyroid/`](MambaThyroid/)** | **推理主工程**：双任务模型加载、级联 pipeline、配置与脚本 |
| **[`MambaThyroidTrain/`](MambaThyroidTrain/)** | **训练工程**：MambaNA 双任务 + `pyradiomics_autogluon/`（AutoGluon 分类 / SHAP） |
| [`data/`](data/README.md) | 数据与权重**占位**（配置中常用 `../data/...`，相对 `MambaThyroid/` 解析到本目录） |
| [`MambaNA/`](MambaNA/) | **参考用**上游 MambaNA / BasicSR 超分实现，不参与主流程构建 |
| [`ThyroidCascadeAgent/`](ThyroidCascadeAgent/) | **参考用**原级联 Agent 工程快照，不参与主流程构建 |

根目录下 `MambaNA/`、`ThyroidCascadeAgent/` 仅便于对照；**推理与级联改动在 `MambaThyroid/`**，**训练改动在 `MambaThyroidTrain/`**（`MambaThyroid` 内仍含 `mamba_sr/` 超分子树）。

---

## 快速开始

先激活 `mamba_thyroid`（见上一节），再运行：

```bash
cd MambaThyroid

# 双任务单图推理
python scripts/run_infer.py --image /path/to/us.png --checkpoint /path/to/mambana.pth

# 多专家级联（需准备 ../data/ 与可选 DASHSCOPE_API_KEY）
python run_pipeline.py --config config/config_test.yaml
```

**训练**（独立目录 `MambaThyroidTrain/`）：

```bash
cd MambaThyroidTrain
bash scripts/train_mambana_sample.sh
# 或
python train_multitask.py --output output/checkpoints

# AutoGluon 裁判 / 专家：见 MambaThyroidTrain/pyradiomics_autogluon/README.md
```

MambaNA 超分实验请使用主工程内嵌副本：

```bash
cd MambaThyroid/mamba_sr && pip install -e .
python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml
```

---

## 架构概要（方案 B）

在 `MambaThyroid/mambathyroid/` 中实现 **MambaNA 编码器 + 甲状腺多任务头**：

- **分割**：末层 Mamba 特征 → 合成金字塔 UNet 解码  
- **分类**：4 个 ASSB stage 特征融合 → 良恶性（及可选 TI-RADS）  

级联编排（Phase 1–5、radiomics 裁判、LLM 路由等）见 `MambaThyroid/pipeline/` 与 `run_pipeline.py`。

---

## 数据

将图像、mask、标签与 checkpoint 按 [`data/README.md`](data/README.md) 放到 `data/` 下，并核对 `MambaThyroid/config/` 中路径。本仓库默认不提交大权重与私有数据。