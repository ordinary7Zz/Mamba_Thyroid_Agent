# MambaNAThyroid

甲状腺超声整体系统：**MambaNAThyroid = MambaNASegCls + ThyroidCascadeAgent**。

主体框架是 **ThyroidCascadeAgent**；原主专家 `dinov3_unet` 已换成由超分框架 **MambaNA** 调整而来的 **MambaNASegCls**（分割 + 分类）。

| 名词 | 含义 |
|------|------|
| **MambaNAThyroid** | 整体系统 |
| **MambaNASegCls** | 甲状腺 Mamba 双任务模型（分割 + 良恶性分类） |
| **ThyroidCascadeAgent** | 多专家级联框架（Phase 1–5、radiomics 裁判、路由） |
| **MambaNA** | 上游超分模型框架；单独出现时不代表甲状腺双任务模型 |

目录对应关系：

| 名词 | 路径 |
|------|------|
| MambaNAThyroid 推理与级联 | [`MambaNAThyroid/`](MambaNAThyroid/) |
| MambaNASegCls / AutoGluon 训练 | [`MambaNAThyroidTrain/`](MambaNAThyroidTrain/) |
| 上游超分参考 | [`MambaNA/`](MambaNA/) |
| 原级联参考快照 | [`ThyroidCascadeAgent/`](ThyroidCascadeAgent/) |

- **推理与级联**：[`MambaNAThyroid/`](MambaNAThyroid/)
- **训练**：[`MambaNAThyroidTrain/`](MambaNAThyroidTrain/)（`MambaNASegCls/` 训练 MambaNASegCls；`pyradiomics_autogluon/` 训练 AutoGluon）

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
cd MambaNAThyroidTrain
pip install -r requirements.txt
pip install -e ../MambaNAThyroid --no-deps
```

---

## 仓库布局

| 路径 | 角色 |
|------|------|
| **[`MambaNAThyroid/`](MambaNAThyroid/)** | **MambaNAThyroid 推理主工程**：MambaNASegCls 加载、ThyroidCascadeAgent pipeline、配置与脚本 |
| **[`MambaNAThyroidTrain/`](MambaNAThyroidTrain/)** | **训练工程**：并列目录 `MambaNASegCls/`（MambaNASegCls）与 `pyradiomics_autogluon/` |
| [`data/`](data/README.md) | 数据与权重**占位**（配置中常用 `../data/...`，相对 `MambaNAThyroid/` 解析到本目录） |
| [`MambaNA/`](MambaNA/) | **参考用**上游 MambaNA / BasicSR 超分实现，不参与主流程构建 |
| [`ThyroidCascadeAgent/`](ThyroidCascadeAgent/) | **参考用**原级联 Agent 工程快照，不参与主流程构建 |

根目录下 `MambaNA/`、`ThyroidCascadeAgent/` 仅便于对照；**推理与级联改动在 `MambaNAThyroid/`**，**训练改动在 `MambaNAThyroidTrain/`**（`MambaNAThyroid` 内仍含 `mamba_sr/` 超分子树）。

---

## 快速开始

先激活 `mamba_thyroid`（见上一节），再运行：

```bash
cd MambaNAThyroid

# MambaNASegCls 单图推理（分割 + 分类，不走级联）
python scripts/run_infer.py --image /path/to/us.png --checkpoint /path/to/mambana.pth

# MambaNAThyroid 完整级联（需准备 ../data/ 与可选 DASHSCOPE_API_KEY）
python run_pipeline.py --config config/config_test.yaml
```

**训练**：

```bash
bash MambaNAThyroidTrain/MambaNASegCls/scripts/train_mambanasegcls_sample.sh
# 或
cd MambaNAThyroidTrain/MambaNASegCls
python train_multitask.py --output output/checkpoints

# AutoGluon 裁判 / 专家：见 MambaNAThyroidTrain/pyradiomics_autogluon/README.md
```

MambaNA 超分实验请使用主工程内嵌副本：

```bash
cd MambaNAThyroid/mamba_sr && pip install -e .
python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml
```

---

## 架构概要

**MambaNASegCls** 在 `MambaNAThyroid/mambanasegcls/` 中实现，由超分框架 MambaNA 调整为甲状腺双任务：

- **分割**：末层特征 → 合成金字塔 UNet 解码
- **分类**：4 个 ASSB stage 特征融合 → 良恶性（及可选 TI-RADS）

**ThyroidCascadeAgent** 级联编排（Phase 1–5、radiomics 裁判、LLM 路由等）见 `MambaNAThyroid/pipeline/` 与 `run_pipeline.py`。级联主专家类型为 `mambana_unet` / `mambana_unet_multitask`。

---

## 数据

将图像、mask、标签与 checkpoint 按 [`data/README.md`](data/README.md) 放到 `data/` 下，并核对 `MambaNAThyroid/config/` 中路径。本仓库默认不提交大权重与私有数据。
