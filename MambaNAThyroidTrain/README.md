# MambaNAThyroid 训练

与推理/级联主工程 [`MambaNAThyroid/`](../MambaNAThyroid/) 分离的 **训练入口集合**。包含两条并列、互不替代的管线：

| 部分 | 目录 | 任务 | 产出 |
|------|------|------|------|
| **A. MambaNASegCls** | [`MambaNASegCls/`](MambaNASegCls/) | 分割 + 图像级良恶性（deep） | `../data/MambaNAThyroid/weights/.../mambana_multitask.pth` |
| **B. Radiomics + AutoGluon** | [`pyradiomics_autogluon/`](pyradiomics_autogluon/) | **仅分类**（BM / 其他二分类任务） | AutoGluon `TabularPredictor` 目录 → ThyroidCascadeAgent 的 `radiomics_judge` / `autogluon_radiomics` |

整体关系：**MambaNAThyroid = MambaNASegCls + ThyroidCascadeAgent**。  
AutoGluon + SHAP 见 **[`pyradiomics_autogluon/`](pyradiomics_autogluon/)**（最小子集，见 `pyradiomics_autogluon/MANIFEST.md`）。

---

## A. MambaNASegCls

- **模型定义**：`pip install -e ../MambaNAThyroid` → `mambanasegcls`（与推理权重格式一致）。
- **代码与脚本**：[`MambaNASegCls/`](MambaNASegCls/)
- **产出**：`mambana_multitask.pth` → `run_pipeline.py` / `scripts/run_infer.py`。

## 安装

依赖按本机两套**已跑通参考**合成（见 [`requirements-ref/README.md`](requirements-ref/README.md)）：

| 参考 | 内容 |
|------|------|
| `workspace/envs/thyroid_infer` | 级联、AutoGluon、pyradiomics、torch **2.6+cu118** |
| `workspace/MambaIRv2/requirements.txt` | `mamba-ssm` / `causal-conv1d` / `einops` |

| 文件 | 用途 |
|------|------|
| **`requirements.txt`** | `-r thyroid-infer` + `-r mamba-runtime` + `tensorboardX`（**不含 torch**） |
| `requirements-thyroid-infer.txt` | 从 thyroid_infer 摘取的核心 pin |
| `requirements-mamba-runtime.txt` | 从 MambaIRv2 导出的 Mamba 栈 |
| `requirements-mamba-minimal.txt` | **已有 thyroid_infer** 时只补 MambaNASegCls 训练 |
| `requirements-ref/*` | 完整 freeze / conda 原文 |

本机训练 / 推理统一使用 conda 环境 **`mamba_thyroid`**：

```bash
source ~/miniconda3/bin/activate
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
```

该环境已含 torch 2.6+cu118。若需补依赖：

```bash
# requirements 不安装、不覆盖 torch
cd MambaNAThyroidTrain
pip install -r requirements.txt
pip install -e ../MambaNAThyroid --no-deps
```

已有 **thyroid_infer** 且 torch 已就绪时：`pip install -r requirements-mamba-minimal.txt` + 上一步 `--no-deps`。

`mamba-ssm` 需在 **torch 已装好** 后再装；版本与 CUDA 不匹配时查官方 wheel，勿为迁就 mamba 降级已有 torch/numpy。

## 数据布局

与级联 `pipeline.data` 一致（路径相对 `MambaNASegCls/` 或绝对路径）：

| 参数 | 说明 |
|------|------|
| `images/` | 超声图（`.png` / `.jpg` …） |
| `masks/` | GT mask，**与图像同名 stem** |
| `*_label.json` | 良恶性标签（dict 或 list，逻辑同 `pipeline/cascade.py`） |

示例（TN3K 训练集）：

```text
../data/ThyroidAgent/train_val_test/TN3K/train/images/
../data/ThyroidAgent/train_val_test/TN3K/train/masks/
../data/ThyroidAgent/train_val_test/TN3K/train/TN3K_train_label.json
```

## 训练

与 DINO `train_multitask_gamtl.py` 对齐：`structure_loss` + GLA-BM、Cosine LR、多 test 集验证（Dice/HD95/BM bootstrap CI）。

**推荐入口**（全路径在脚本内改）：

```bash
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
bash MambaNAThyroidTrain/MambaNASegCls/scripts/train_mambanasegcls_sample.sh
```

默认 **联合 seg+bm**；要 GA-MTL 在 shell 里取消注释 `--task_schedule seg,bm`。可选 `--pretrained_encoder /path/to/mamba_sr/net_g.pth`（加载超分框架 MambaNA 的 encoder）。

**短命令示例**：

```bash
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
cd MambaNAThyroidTrain/MambaNASegCls
python train_multitask.py \
  --train_image_path .../images/ --train_mask_path .../masks/ --train_label_path ...json \
  --test_dataset_names TN3K --test_image_paths ... --test_mask_paths ... --test_label_paths ... \
  --epoch 50
```

预处理：**Resize + ToTensor [0,1]** + train 翻转（与推理 `mamba_normalize: true` 一致）。

**MambaNASegCls 单图推理测试**：

```bash
bash MambaNAThyroidTrain/MambaNASegCls/scripts/infer_mambanasegcls_sample.sh
```

## 目录

```text
MambaNAThyroidTrain/
├── MambaNASegCls/                 # A: MambaNASegCls 训练 / 测试脚本
│   ├── train_multitask.py
│   ├── dataset.py / labels.py
│   ├── train_utils/
│   ├── configs/
│   └── scripts/
├── pyradiomics_autogluon/         # B: binary_class + shap_analyze（见 MANIFEST.md）
├── requirements.txt
├── requirements-thyroid-infer.txt
├── requirements-mamba-runtime.txt
├── requirements-mamba-minimal.txt
└── requirements-ref/
```

**MambaNA** 超分预训练仍在 `MambaNAThyroid/mamba_sr/`（BasicSR），可按需 load encoder 权重到 MambaNASegCls（`strict=False`，NAT/MSCA 开关需一致）。

## B. Radiomics + AutoGluon（仅分类）

见 [`pyradiomics_autogluon/README.md`](pyradiomics_autogluon/README.md)。训练特征逻辑与 `MambaNAThyroid/radiomics_judge` 同源；变更 `radiomics_2d.yaml` 时请与推理侧 YAML 同步。

单图推理测试：

```bash
bash MambaNAThyroidTrain/pyradiomics_autogluon/scripts/infer_autogluon_sample.sh
```
