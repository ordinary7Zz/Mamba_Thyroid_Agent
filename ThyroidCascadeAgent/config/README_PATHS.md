# 配置路径约定（提取版）

本目录下 YAML 已改为**相对 `ThyroidCascadeAgent` 仓库根**运行的模板路径，勿再使用 `/mnt/wangbd8/...` 绝对路径。

## 前缀含义

- `../data/ThyroidAgent/...` — 公开队列 train/val/test（图像、mask、标签）
- `../data/Segmentation_Agent/`、`../data/Classification_Agent/` — Agent 权重
- `../data/my_Thyroid_Infer/` — 多模型 infer 子项目 checkpoint
- `../data/dino_unet_multitask/` — Radiomics judge `model_dir`
- `output/...` — 流水线输出（相对本仓库根，无需放在 `data/`）

数据目录说明见上级 [`../data/README.md`](../data/README.md)。

## 批量改写

若从旧环境再次导入配置，可运行：

```bash
python scripts/_rewrite_config_paths_template.py
```