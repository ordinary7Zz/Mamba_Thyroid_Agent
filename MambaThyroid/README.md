# MambaThyroid

**独立子项目**：甲状腺超声 **方案 B** 双任务网络（MambaNA 编码 + 金字塔分割解码 + 四 stage 分类融合）、训练与推理。

- `MambaNA/`：仅作依赖（ASSM 实现来源），不在此目录改结构  
- `ThyroidCascadeAgent/`：**不修改**；需要级联时通过本目录的 `scripts/run_cascade.py` 在运行时注册专家  

## 目录结构（完整架构在本仓）

```text
MambaThyroid/
├── mambathyroid/
│   ├── models/          # encoder、decoder、MambaNA_UNet_MULTITASK
│   ├── inference/       # 原生专家 Seg/Cls + SegPrediction/ClsPrediction
│   └── integration/     # 可选：接入 Thyroid 工厂（非架构代码）
├── train/               # 训练
├── scripts/
│   ├── run_infer.py     # 单图推理（不依赖 Thyroid）
│   └── run_cascade.py   # 级联入口（动态注册 + 调用 run_pipeline）
├── config/
└── tests/
```

## 方案 B

| 支路 | 实现 |
|------|------|
| 分割 | `MambaNAEncoder` 末层特征 → DINO 式合成金字塔 `Up` 解码 |
| 分类 | 每个 ASSB stage 的空间特征 → 层注意力 + BM / TI-RADS 头 |

## 安装

```bash
cd ../MambaNA && pip install -e .
cd ../MambaThyroid && pip install -e ".[train]"
```

## 单独使用 MambaThyroid（推荐先跑通）

```bash
python scripts/run_infer.py \
  --image /path/to/us.png \
  --checkpoint output/checkpoints/mambana_multitask_last.pth \
  --out-dir output/infer_one
```

或在代码中：

```python
from mambathyroid.inference import MambaThyroidSegmentationExpert, MambaThyroidClassificationExpert
```

## 接入 ThyroidCascadeAgent 级联

1. 合并 `config/integration_snippet.yaml` 中的 `segmentation.models` / `classification.models` 到 Thyroid 的 config（`type: mambana_unet` / `mambana_unet_multitask`）。  
2. **不要**在 Thyroid 仓库里加模型文件；用本仓入口：

```bash
cd MambaThyroid
python scripts/run_cascade.py --config config/integration_snippet.yaml
```

`run_cascade.py` 会 `register_thyroid_cascade_models()`，把本仓 `inference/*` 包装成 Thyroid 的 `BaseSegmentationModel` / `BaseClassificationModel`。

## 训练

```bash
python train/train_multitask.py --epochs 1 --output output/checkpoints
```

（数据管线待接 `../data/ThyroidAgent/train_val_test/`。）

## 测试

```bash
PYTHONPATH=".:../MambaNA" python tests/test_forward_shapes.py
```