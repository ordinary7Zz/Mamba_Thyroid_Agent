# 配置路径约定（提取版）

本目录下 YAML 为**相对 `MambaNAThyroid/` 目录**运行时的路径模板。

## 前缀含义

- `../data/ThyroidAgent/...` — 公开队列 train/val/test（图像、mask、标签）
- `../data/MambaNAThyroid/weights/<cohort>/mambana_multitask.pth` — **默认主专家**（分割 `mambana_unet` 与分类 `mambana_unet_multitask` 共用同一双任务权重）
- `../data/my_Thyroid_Infer/` — TransUNet、MedSAM 等辅助专家 checkpoint
- `../data/dino_unet_multitask/` — Radiomics judge `model_dir`
- `output/...` — 流水线输出（相对本仓库根，无需放在 `data/`）

数据目录说明见上级 [`../data/README.md`](../data/README.md)。

## 批量改写

若从旧环境再次导入配置，可运行：

```bash
python scripts/_rewrite_config_paths_template.py
```