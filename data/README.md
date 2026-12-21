# 数据与权重目录（模板）

`ThyroidCascadeAgent` 的配置已改为**相对本仓库**的路径，默认从 `Mamba_Thyroid_Agent/ThyroidCascadeAgent/` 运行时解析。

| 相对路径 | 建议放置内容 |
|----------|----------------|
| `../data/ThyroidAgent/train_val_test/` | 各队列图像、mask、标签 JSON（原 `DataSets/ThyroidAgent/train_val_test`） |
| `../data/Segmentation_Agent/weights/` | 分割模型 checkpoint |
| `../data/Classification_Agent/weights/` | 分类与 AutoGluon radiomics 模型目录 |
| `../data/my_Thyroid_Infer/` | 多骨干推理权重（DINO-UNet、TransUNet 等，`config/config.yaml` 中 `model_path`） |
| `../data/dino_unet_multitask/` | Radiomics judge 训练产物（`radiomics_judge.model_dir`） |
| `../data/legacy_ThyroidAgent/` | 其他从旧 `ThyroidAgent/` 树迁移的私有或杂项数据 |
| `../envs/` | 可选：本地 Conda 环境路径占位（若配置中引用） |

将真实数据软链或复制到上述目录后，再运行 `run_pipeline.py` 或 `scripts/revision/*`。