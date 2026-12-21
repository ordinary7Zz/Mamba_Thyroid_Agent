# Mamba_Thyroid_Agent

甲状腺超声 **Mamba 双任务分割/分类** 与 **多专家级联 Agent** 的研究仓库。

**所有可运行代码与架构均位于 [`MambaThyroid/`](MambaThyroid/)**。开发与实验请只进入该目录；细节见 [`MambaThyroid/README.md`](MambaThyroid/README.md)。

---

## 仓库布局

| 路径 | 角色 |
|------|------|
| **[`MambaThyroid/`](MambaThyroid/)** | **主工程**：Mamba 甲状腺双任务（方案 B）、级联 pipeline、训练/推理、配置与脚本 |
| [`data/`](data/README.md) | 数据与权重**占位**（配置中常用 `../data/...`，相对 `MambaThyroid/` 解析到本目录） |
| [`MambaNA/`](MambaNA/) | **参考用**上游 MambaNA / BasicSR 超分实现，不参与主流程构建 |
| [`ThyroidCascadeAgent/`](ThyroidCascadeAgent/) | **参考用**原级联 Agent 工程快照，不参与主流程构建 |

根目录下 `MambaNA/`、`ThyroidCascadeAgent/` 仅便于对照设计来源与论文复现路径；**新增或修改功能一律在 `MambaThyroid/` 内完成**（其中已包含 `mamba_sr/` 与完整级联子树）。

---

## 快速开始

```bash
cd MambaThyroid
pip install -r requirements.txt
pip install -e .

# 双任务单图推理
python scripts/run_infer.py --image /path/to/us.png --checkpoint /path/to/mambana.pth

# 多专家级联（需准备 ../data/ 与可选 DASHSCOPE_API_KEY）
python run_pipeline.py --config config/config_test.yaml

# 双任务训练入口
python train/train_multitask.py --output output/checkpoints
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