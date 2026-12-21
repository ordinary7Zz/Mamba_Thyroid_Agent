# MambaThyroidTrain

与推理/级联主工程 [`MambaThyroid/`](../MambaThyroid/) 分离的 **训练入口集合**，包含两条互不替代的管线：

| 部分 | 任务 | 本目录现状 | 产出 |
|------|------|------------|------|
| **A. MambaNA 双任务** | 分割 + 图像级良恶性（deep） | 已实现：`train_multitask.py` 等 | `../data/MambaThyroid/weights/.../mambana_multitask.pth` |
| **B. Radiomics + AutoGluon** | **仅分类**（BM / 其他二分类任务） | 已迁入 `pyradiomics_autogluon/`（最小子集） | AutoGluon `TabularPredictor` 目录 → `radiomics_judge` / `autogluon_radiomics` |

AutoGluon + SHAP 已迁入 **[`pyradiomics_autogluon/`](pyradiomics_autogluon/)**（最小子集，见 `pyradiomics_autogluon/MANIFEST.md`）。完整历史实验仍可在 `ThyroidAgent/.../pyradiomics_train` 对照。

---

## A. MambaNA 双任务（本目录脚本）

- **模型定义**：`pip install -e ../MambaThyroid` → `mambathyroid`（与推理权重格式一致）。
- **产出**：`mambana_multitask.pth` → `run_pipeline.py` / `scripts/run_infer.py`。

## 安装

```bash
cd MambaThyroidTrain
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ../MambaThyroid
# 可选 NAT2D：pip install natten
```

## 数据布局

与级联 `pipeline.data` 一致（路径相对本目录或绝对路径）：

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
cd MambaThyroidTrain
bash scripts/new_train_multitask_mambana_dataset_1.sh
```

默认 **联合 seg+bm**；要 GA-MTL 在 shell 里取消注释 `--task_schedule seg,bm`。可选 `--pretrained_encoder /path/to/mamba_sr/net_g.pth`。

**短命令示例**：

```bash
python train_multitask.py \
  --train_image_path .../images/ --train_mask_path .../masks/ --train_label_path ...json \
  --test_dataset_names TN3K --test_image_paths ... --test_mask_paths ... --test_label_paths ... \
  --epoch 50 --export ../data/MambaThyroid/weights/all_datasets/mambana_multitask.pth
```

预处理：**Resize + ToTensor [0,1]** + train 翻转（与推理 `mamba_normalize: true` 一致）。

## 目录

```text
MambaThyroidTrain/
├── train_multitask.py       # A: MambaNA 双任务
├── dataset.py / labels.py
├── configs/
├── pyradiomics_autogluon/   # B: binary_class + shap_analyze（见 MANIFEST.md）
└── requirements.txt         # 仅 A；B 见 pyradiomics_autogluon/requirements.txt
```

MambaNA **超分**预训练仍在 `MambaThyroid/mamba_sr/`（BasicSR），可按需 load encoder 权重（`strict=False`，NAT/MSCA 开关需一致）。

## B. Radiomics + AutoGluon（仅分类）

见 [`pyradiomics_autogluon/README.md`](pyradiomics_autogluon/README.md)。训练特征逻辑与 `MambaThyroid/radiomics_judge` 同源；变更 `radiomics_2d.yaml` 时请与推理侧 YAML 同步。