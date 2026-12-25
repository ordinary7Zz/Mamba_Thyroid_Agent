# MambaNAThyroid

整体系统：**MambaNAThyroid = MambaNASegCls + ThyroidCascadeAgent**。  
训练见同级 [`MambaNAThyroidTrain/`](../MambaNAThyroidTrain/)。仓库根下 `MambaNA/`、`ThyroidCascadeAgent/` 仅供参考。数据权重使用 `../data/`（见 [`data/README.md`](../data/README.md)）。

| 名词 | 在本目录中的位置 |
|------|------------------|
| **MambaNASegCls** | `mambanasegcls/`：甲状腺分割 + 分类模型 |
| **ThyroidCascadeAgent** | `segmentation/`、`classification/`、`pipeline/`、`radiomics_judge/`、`routing/` |
| **MambaNA** | `mamba_sr/` 与 `mambanasegcls/backbone/`：超分框架及其主干 |

## 目录地图

```text
MambaNAThyroid/                  # 整体系统：MambaNASegCls + ThyroidCascadeAgent
├── mambanasegcls/              # MambaNASegCls（甲状腺双任务）
│   ├── backbone/              # 由超分框架 MambaNA 调整的主干
│   ├── models/                # MambaNA_UNet_MULTITASK
│   └── inference/             # MambaNASegCls 单模型推理 API
├── mamba_sr/                  # 完整 MambaNA 超分代码副本（原 MambaNA/ 树）
├── segmentation/              # ThyroidCascadeAgent 分割专家 + Agent
├── classification/            # ThyroidCascadeAgent 分类专家 + Agent
├── pipeline/                  # Phase 1–5 编排
├── radiomics_judge/           # GT radiomics 裁判
├── routing/                   # 路由策略
├── shared/                    # IO、LLM、网络定义
├── config/                    # 队列与 revision 配置
├── scripts/                   # revision / 批量实验脚本
├── tests/
├── train/                     # 指向 ../MambaNAThyroidTrain（训练已迁出）
├── run_pipeline.py            # MambaNAThyroid 级联入口
├── run_seg.py / run_cls.py
└── requirements.txt
```

## MambaNASegCls（双任务）

由超分框架 **MambaNA** 调整而来，替换原级联主专家 `dinov3_unet`。

| 支路 | 实现 |
|------|------|
| 分割 | 末层特征 + 合成金字塔 UNet 解码 |
| 分类 | 4×ASSB stage 特征融合 + BM / TI-RADS 头 |

级联中注册类型：`mambana_unet`、`mambana_unet_multitask`（见 `segmentation/mambana_unet_model.py`）。

## 安装与运行

先激活本机 conda 环境 `mamba_thyroid`：

```bash
source ~/miniconda3/bin/activate
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
cd MambaNAThyroid
```

该环境已可跑推理。若需按仓库重装本包（不覆盖 torch）：

```bash
pip install -e . --no-deps
```

**MambaNASegCls 单图推理（不走级联）**

```bash
python scripts/run_infer.py --image /path/to.png --checkpoint weights/mambana.pth
```

**MambaNAThyroid 完整级联（本目录内 ThyroidCascadeAgent pipeline）**

```bash
export DASHSCOPE_API_KEY=...   # 若 enable_agent: true
python run_pipeline.py --config config/config_test.yaml
```

**训练 MambaNASegCls**（独立目录，非本包运行时依赖）

```bash
conda activate /mnt/wangbd8/workspace/envs/mamba_thyroid
cd ../MambaNAThyroidTrain/MambaNASegCls
python train_multitask.py --image-dir ... --mask-dir ... --label-file ...
```

**MambaNA 超分（使用内嵌 `mamba_sr/`）**

```bash
cd mamba_sr && pip install -e . && python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml
```

## 与仓库根目录的关系

| 根目录路径 | 说明 |
|------------|------|
| `MambaNAThyroid/`（本目录） | **MambaNAThyroid 全部可运行架构与代码** |
| `../data/` | 数据与权重占位 |
| `../MambaNA/` | 仅**参考**；等效实现见 `mamba_sr/`、`mambanasegcls/backbone/` |
| `../ThyroidCascadeAgent/` | 仅**参考**；等效实现见本目录 `segmentation/`、`pipeline/` 等 |

## 测试

```bash
pip install -e .
python tests/test_forward_shapes.py
```
