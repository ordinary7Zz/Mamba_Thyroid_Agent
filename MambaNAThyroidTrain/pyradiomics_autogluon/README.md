# Radiomics + AutoGluon（仅分类）

在 mask ROI 上提取 **pyradiomics** 特征，用 **AutoGluon Tabular** 训练良恶性（BM）等 **二分类** 模型。与 **MambaNAThyroid** 推理对接（当前目录 [`MambaNAThyroid`](../../MambaNAThyroid/)）：

| 产出 | 配置项 |
|------|--------|
| GT mask 裁判 | `radiomics_judge.model_dir` |
| 预测 mask 专家 | `classification.models[].type: autogluon_radiomics` |

在线特征与训练侧对齐：`MambaNAThyroid/radiomics_judge/feature_extractor.py` ↔ 本目录 `extract_radiomics_2d.py` / `binary_class/extract_base_radiomics.py`（YAML 以本目录 `radiomics_2d.yaml` 为准；推理包内有一份副本，变更时请同步）。

**迁入范围**见 [`MANIFEST.md`](MANIFEST.md)（源：`ThyroidAgent/dino_unet_multitask/pyradiomics_train`，仅 `binary_class` + `shap_analyze` 相关最小子集）。

## 安装

```bash
cd MambaNAThyroidTrain/pyradiomics_autogluon
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.   # 或始终在本目录下运行 python -m binary_class.*
```

## 主流程 A：GT 裁判（BM_dataset3_gt）

与 `config_test.yaml` 中默认 `model_dir` 一致的五阶段脚本（需按机器修改脚本内 `DATA_BASE`）：

```bash
cd MambaNAThyroidTrain/pyradiomics_autogluon
bash scripts/run_bm_dataset3_gtmask.sh
```

等价手工步骤：

1. `binary_class/extract_base_radiomics.py` → `train_base_features.csv` / `test_base_features.csv`
2. `binary_class/build_binary_task_csv.py`（`--task malignancy`）→ `train_BM.csv` / `test_BM.csv`
3. `python -m binary_class.train_binary_task_resampled` → `binary_class/BM/outputs/models/BM_dataset3_gt/BM`

单图推理（image + GT mask，不走级联）：

```bash
cd MambaNAThyroidTrain/pyradiomics_autogluon
bash scripts/infer_autogluon_sample.sh
```

复制到级联数据目录（可选）：

```text
../data/dino_unet_multitask/pyradiomics_train/binary_class/BM/outputs/models/BM_dataset3_gt/BM
```

## 主流程 B：Mamba 预测 mask → AutoGluon 专家

1. 用 `MambaNAThyroid` 对 train/test 导出 pred masks 到同一 stem 的目录。
2. `extract_radiomics_2d.py --mask_source pred --mask_dir <pred_masks> ...` → CSV。
3. `train_autogluon_tabular.py` 或 `binary_class/train_binary_task.py` 训练。

`extract_radiomics_2d.py` 另支持 `gt` / `gt_mild_perturb` / `gt_moderate_perturb`（详见源仓 README 长文档；未整体迁入）。

## SHAP

```bash
cd MambaNAThyroidTrain/pyradiomics_autogluon
# 示例：见 shap_analyze/README.md、shap_analyze_autogluon_fixed_Malignancy_Cls.sh
python shap_analyze/shap_analyze_autogluon_fixed.py --help
```

## 目录结构

```text
pyradiomics_autogluon/
├── radiomics_2d.yaml
├── extract_radiomics_2d.py
├── train_autogluon_tabular.py
├── binary_class/
├── shap_analyze/
├── plots/
├── scripts/run_bm_dataset3_gtmask.sh
├── scripts/infer_autogluon_sample.sh
├── requirements.txt
└── MANIFEST.md
```

扩展任务（LNM/FTC 患者级五折）见 `binary_class/new_code/README.md`（依赖 packed 数据路径，与 Mamba 主线可选）。