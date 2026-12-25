# 迁入清单（自 `ThyroidAgent/dino_unet_multitask/pyradiomics_train`）

## 已复制（服务 MambaNAThyroid 裁判 / AutoGluon 专家 / SHAP）

| 路径 | 作用 |
|------|------|
| `radiomics_2d*.yaml` | 与 `MambaNAThyroid/radiomics_judge/radiomics_2d.yaml` 同源配置 |
| `extract_radiomics_2d.py` | `gt` / `pred` / perturb mask → CSV（Mamba pred mask 重训专家） |
| `train_autogluon_tabular.py` | 精简版 Tabular 训练（单 CSV 或 train+test） |
| `binary_class/` | **主 BM 管线**：`extract_base_radiomics` → `build_binary_task_csv` → `train_binary_task(_resampled)` |
| `binary_class/new_code/` | 患者级 CV / packed 多根路径特征（LNM、FTC 等扩展任务） |
| `scripts/run_bm_dataset3_gtmask.sh` | GT mask **BM_dataset3_gt** 五阶段流水线 → `radiomics_judge.model_dir` |
| `scripts/infer_autogluon.py` / `infer_autogluon_sample.sh` | 单图 image+mask AutoGluon 推理（不走级联） |
| `shap_analyze/` | AutoGluon 模型 SHAP（含 `analyze_single_image/`） |
| `plots/plotting_utils.py` | SHAP 出图依赖 |

## 故意未复制

| 路径 | 原因 |
|------|------|
| `multiclass/` | TI-RADS 等多分类 tabular；级联默认可选，非 Mamba 主线 |
| `infer_autogluon/` | 独立推理 CLI；级联已用 `radiomics_judge` + `autogluon_radiomics` |
| `scripts/run_mask_source_*`, `scripts/gtmask/*`, `scripts/prediction/*` | 大规模 mask 来源消融；需要时可从 ThyroidAgent 原仓单独跑 |
| `cls_metrics.py`, `filter_copy_dataset.py`, `analyze_radiomics_csv.py` | 分析/工具脚本，非训练闭环 |
| `plots/plot_beeswarm_*`, `generate_shap_plots.py` | 批处理出图；`shap_analyze_autogluon_fixed.py` 已覆盖主流程 |
| `binary_class/shap_analysis_outputs/` | 历史产物 |
| `test_*.py`, `nature_shap_draft.py` | 单元/草稿 |

## 运行约定

在 **`pyradiomics_autogluon/`** 目录下执行 Python，保证 `binary_class` / `shap_analyze` / `plots` 包路径与参考仓一致：

```bash
cd MambaNAThyroidTrain/pyradiomics_autogluon
export PYTHONPATH=.
python -m binary_class.train_binary_task_resampled --help
```