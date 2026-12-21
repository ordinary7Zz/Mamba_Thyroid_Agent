# MambaThyroid

**推理与级联主工程**（训练见同级 [`MambaThyroidTrain/`](../MambaThyroidTrain/)）。仓库根下 `MambaNA/`、`ThyroidCascadeAgent/` 仅供参考。数据权重使用 `../data/`（见 [`data/README.md`](../data/README.md)）。

## 目录地图

```text
MambaThyroid/
├── mambathyroid/              # 甲状腺 Mamba 双任务（方案 B）
│   ├── backbone/              # 内嵌 MambaNA 主干（mambana_arch.py + ASSM）
│   ├── models/                # MambaNA_UNet_MULTITASK
│   └── inference/             # 单模型推理 API
├── mamba_sr/                  # 完整 MambaNA 超分代码副本（原 MambaNA/ 树）
├── segmentation/              # 级联分割专家 + Agent（自包含副本）
├── classification/            # 级联分类专家 + Agent
├── pipeline/                  # Phase 1–5 编排
├── radiomics_judge/           # GT radiomics 裁判
├── routing/                   # 路由策略
├── shared/                    # IO、LLM、DINO/Mamba 网络定义
├── config/                    # 队列与 revision 配置
├── scripts/                   # revision / 批量实验脚本
├── tests/
├── train/                     # 指向 ../MambaThyroidTrain（训练已迁出）
├── run_pipeline.py            # 级联入口
├── run_seg.py / run_cls.py
└── requirements.txt
```

## 方案 B（双任务）

| 支路 | 实现 |
|------|------|
| 分割 | 末层 Mamba 特征 + 合成金字塔 UNet 解码 |
| 分类 | 4×ASSB stage 特征融合 + BM / TI-RADS 头 |

级联中注册类型：`mambana_unet`、`mambana_unet_multitask`（见 `segmentation/mambana_unet_model.py`）。

## 安装与运行

先激活本机 conda 环境 `mamba_thyroid`：

```bash
source ~/miniconda3/bin/activate
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
cd MambaThyroid
```

该环境已可跑推理。若需按仓库重装本包（不覆盖 torch）：

```bash
pip install -e . --no-deps
```

**单图推理（仅 Mamba 双任务）**

```bash
python scripts/run_infer.py --image /path/to.png --checkpoint weights/mambana.pth
```

**完整级联（本目录内 pipeline，无需 ../ThyroidCascadeAgent）**

```bash
export DASHSCOPE_API_KEY=...   # 若 enable_agent: true
python run_pipeline.py --config config/config_test.yaml
```

**训练双任务**（独立目录，非本包运行时依赖）

```bash
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
cd ../MambaThyroidTrain
python train_multitask.py --image-dir ... --mask-dir ... --label-file ...
```

**MambaNA 超分（使用内嵌 `mamba_sr/`）**

```bash
cd mamba_sr && pip install -e . && python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml
```

## 与仓库根目录的关系

| 根目录路径 | 说明 |
|------------|------|
| `MambaThyroid/`（本目录） | **全部可运行架构与代码** |
| `../data/` | 数据与权重占位 |
| `../MambaNA/` | 仅**参考**；等效实现见 `mamba_sr/`、`mambathyroid/backbone/` |
| `../ThyroidCascadeAgent/` | 仅**参考**；等效实现见本目录 `segmentation/`、`pipeline/` 等 |

## 测试

```bash
pip install -e .
python tests/test_forward_shapes.py
```