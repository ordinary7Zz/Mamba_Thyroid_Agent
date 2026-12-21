# 数据与权重目录（模板）

默认在 **`MambaThyroid/`** 下运行级联；配置中 `../data/...` 指向本目录。

| 相对路径 | 建议放置内容 |
|----------|----------------|
| `ThyroidAgent/train_val_test/` | 各队列图像、mask、标签 JSON |
| **`MambaThyroid/weights/<队列名>/mambana_multitask.pth`** | **主专家** 双任务 checkpoint（`mambana_unet` / `mambana_unet_multitask` 共用） |
| `Segmentation_Agent/weights/` | 旧版多专家分割权重（revision 多队列配置已改为 Mamba 路径，可选保留作对照） |
| `Classification_Agent/weights/` | 旧版多专家分类权重 |
| `my_Thyroid_Infer/` | TransUNet、MedSAM 等**非 Mamba** 辅助专家权重 |
| `dino_unet_multitask/pyradiomics_train/` | Radiomics + **AutoGluon 分类训练**产出（可与 ThyroidAgent 同源；见 `MambaThyroidTrain/pyradiomics_autogluon/`） |
| `legacy_ThyroidAgent/` | 其他迁移数据 |

将数据与权重就位后：

- **训练** Mamba 双任务：`MambaThyroidTrain/train_multitask.py`，可用 `--export` 写入 `MambaThyroid/weights/<队列>/mambana_multitask.pth`
- **训练** Radiomics 裁判：`MambaThyroidTrain/pyradiomics_autogluon/`（产出可放到本表 `dino_unet_multitask/pyradiomics_train/...` 或改 config 中 `radiomics_judge.model_dir`）
- **推理/级联**：在 `MambaThyroid/` 执行 `python run_pipeline.py --config config/config_test.yaml`