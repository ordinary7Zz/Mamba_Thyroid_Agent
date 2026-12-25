# MambaNA

基于 [MambaIR / MambaIRv2](https://github.com/csguoh/MambaIR)（BasicSR 训练框架）的**图像超分辨率**研究代码库，收录 **MambaNA** 网络结构及医学 / 自然图像实验配置。本仓库从 `MambaIRv2` 工作区拆分，仅保留 MambaNA 实现，便于独立开发与版本管理。

---

## 模型概览

| 注册名 (`network_g.type`) | 代码文件 | 说明 |
|---------------------------|----------|------|
| `MambaNA` | `basicsr/archs/MambaNA_arch.py` | 在 MambaIRv2 式 ASSM / AttentiveLayer 上，可选 **窗口注意力** 与 **通道注意力** |

训练与推理封装（含大图分块 `test()`）：`model_type: MambaNAModel`，见 `basicsr/models/MambaNA_model.py`。

### 结构要点

- **ASSM / Selective Scan**：沿用 MambaIRv2 的非因果状态空间建模路径（依赖 `mamba_ssm`）。
- **可选空间注意力** `attention_block`：`None`、`Swin`、`NAT2D`（需 [NATTEN](https://github.com/SHI-Labs/NATTEN)）。
- **可选通道注意力** `channel_attention`：`None`、`MSCA`（`layers/FcaNet_Layer.py` 中的多光谱通道注意力）。
- 超分头：`pixelshuffle` 等，与 BasicSR 配置字段一致。

在 YAML 的 `network_g` 段中打开或关闭模块，例如：

```yaml
network_g:
  type: MambaNA
  # ...
  attention_block: 'NAT2D'   # 或注释掉 / 设为 null 表示不使用
  channel_attention: 'MSCA'
```

---

## 仓库结构

```
MambaNA/
├── basicsr/                 # 训练 / 测试 / 数据 / 指标
│   ├── archs/               # MambaNA + layers/
│   ├── models/              # MambaNAModel + SR 基类
│   ├── train.py             # 训练入口
│   └── test.py              # 测试入口
├── options/
│   ├── train/               # 按数据集划分的 MambaNA 训练配置
│   └── test/                # 推理与评测配置（不含权重文件）
├── MambaNA_utils/           # 推理、消融、IXI/BTMRI 辅助脚本
├── analysis/                # FLOPs、ERF 等分析脚本
├── environment.yaml
├── requirements.txt
├── setup.py
└── README.md
```

训练产物默认写入仓库根目录下的 `experiments/<实验名>/`（权重、日志、断点），已在 `.gitignore` 中排除。

---

## 环境安装

推荐使用 Conda 按 `environment.yaml` 创建环境（CUDA / `mamba_ssm` 版本需与 GPU 驱动匹配），或使用 `requirements.txt` 自行对齐版本。

```bash
cd /mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaNA

# 方式一：conda（示例）
# conda env create -f environment.yaml
# conda activate mambair

# 方式二：pip 依赖 + 可编辑安装
pip install -r requirements.txt
pip install -e .
```

关键第三方包：

- `torch` / `torchvision`
- `mamba_ssm`
- `natten`（使用 `NAT2D` 时）
- `einops`

`mamba_ssm` 与 `natten` 通常需按官方说明针对本机 CUDA 编译或安装预编译 wheel。

---

## 数据与配置

### 已提供的训练配置（`options/train/`）

| 目录 | 任务 |
|------|------|
| `BTMRI/` | 脑肿瘤 MRI 超分 ×2、×4 |
| `IXI_T1/` | IXI T1（`IXIPairedDataset`）×2、×4 |
| `MRI/` | 通用 MRI ×2 |
| `Urban/`、`BSD/`、`Manga/` | 自然 / 动漫图像 ×2 |

请将各 YAML 中的 `dataroot_gt`、`dataroot_lq` 改为本机数据路径。医学数据默认在兄弟目录 `DataSets` 下组织（与历史实验一致）。

### 测试配置（`options/test/`）

- `test_MambaNA_BTMRI_x2.yml`
- `test_MambaNA_BTMRI_x4.yml`

测试前在 `path` 段指定权重，例如：

```yaml
path:
  pretrain_network_g: /path/to/net_g_175000.pth
  strict_load_g: true
```

本仓库**不附带** `.pth` 检查点；可从原 `MambaIRv2/experiments/` 或本地备份复制。

---

## 训练与测试

单卡训练示例：

```bash
python basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml
```

多卡（与 BasicSR 相同）：

```bash
python -m torch.distributed.launch --nproc_per_node=8 --master_port=4321 \
  basicsr/train.py -opt options/train/BTMRI/MambaNA_BTMRI_x2.yml --launcher pytorch
```

测试 / 推理：

```bash
python basicsr/test.py -opt options/test/test_MambaNA_BTMRI_x2.yml
```

`MambaNA_utils/inference.py` 等脚本提供额外推理流程，详见 `MambaNA_utils/infer_start.md`。

---

## 复杂度分析

可参考 `analysis/flops_param_fvcore.py`（及 `utils_fvcore.py`），在本地实例化 `MambaNA` 后统计参数量与 FLOPs（与 MambaIR 官方分析脚本用法相近）。

---

## 致谢与引用

本实现建立在 **MambaIRv2** 与 **BasicSR** 之上。若在研究中用到 MambaIR 系列基线，请引用原作者论文；MambaNA 若为独立工作，请按你方论文/报告另行引用。

```bibtex
@inproceedings{guo2025mambairv2,
  title={MambaIRv2: Attentive State Space Restoration},
  author={Guo, Hang and others},
  booktitle={CVPR},
  year={2025}
}
```

---

## 许可证

参见仓库根目录 `LICENSE`（与上游 MambaIR 保持一致）。