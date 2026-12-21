# 数据与权重目录（模板）

默认在 **`MambaThyroid/`** 下运行级联；配置中 `../data/...` 指向本目录。

| 相对路径 | 建议放置内容 |
|----------|----------------|
| `ThyroidAgent/train_val_test/` | 各队列图像、mask、标签 JSON |
| **`MambaThyroid/weights/<队列名>/mambana_multitask.pth`** | **主专家** 双任务 checkpoint（`mambana_unet` / `mambana_unet_multitask` 共用） |
| `Segmentation_Agent/weights/` | 旧版多专家分割权重（revision 多队列配置已改为 Mamba 路径，可选保留作对照） |
| `Classification_Agent/weights/` | 旧版多专家分类权重 |
| `my_Thyroid_Infer/` | TransUNet、MedSAM 等**非 Mamba** 辅助专家权重 |
| `dino_unet_multitask/` | Radiomics judge（GT 训练）AutoGluon 目录 |
| `legacy_ThyroidAgent/` | 其他迁移数据 |

将数据与权重就位后，在 `MambaThyroid/` 执行 `python run_pipeline.py --config config/config_test.yaml`。