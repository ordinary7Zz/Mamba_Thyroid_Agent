# Mamba_Thyroid_Agent

甲状腺相关研究的**双架构**工作区（路径与数据分离，便于版本管理）。

| 子项目 | 说明 |
|--------|------|
| [`MambaNA/`](MambaNA/) | 超声/MRI **超分辨率**（MambaNA + BasicSR） |
| [`ThyroidCascadeAgent/`](ThyroidCascadeAgent/) | **级联 Agent**：分割筛选 → 分类筛选，含 radiomics 裁判与返修 `pipeline/revision`、`scripts/revision` |
| [`data/`](data/README.md) | 数据集与权重**占位目录**（配置中 `../data/...` 指向此处） |
| [`MambaThyroid/`](MambaThyroid/) | **方案 B** 双任务（MambaNA 编码 + 级联接入）；见 `MambaThyroid/README.md` |

## 快速入口

```bash
# 超分训练
cd MambaNA && pip install -e . && python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml

# 级联 Agent（需准备 data/ 与 DASHSCOPE_API_KEY）
cd ThyroidCascadeAgent && python run_pipeline.py --config config/config_test.yaml
```

各子目录内有独立 `README.md` 与 `requirements.txt`。