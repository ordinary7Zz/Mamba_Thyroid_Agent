# 环境参考（本机已验证）

| 参考路径 | 用途 | 本仓库对应文件 |
|----------|------|----------------|
| `/mnt/wangbd8/workspace/envs/thyroid_infer` | 原 **ThyroidCascadeAgent** 推理/级联/AutoGluon | `../requirements-thyroid-infer.txt` + `thyroid_infer-pip-freeze.txt` |
| `/mnt/wangbd8/workspace/MambaIRv2/requirements.txt` | **MambaNA** 运行（mamba-ssm 栈） | `../requirements-mamba-runtime.txt` + `mambairv2-conda-export.txt` |

## 合并策略

1. **自行安装** `torch` / `torchvision`（requirements 中 deliberately 不包含，避免覆盖）。
2. `pip install -r requirements.txt`（thyroid-infer + mamba-runtime + tensorboardX）。
3. `pip install -e ../MambaNAThyroid --no-deps`（不触发 pyproject 里的 torch 依赖重装）。
4. 叠加 **mamba-runtime** 时请在 torch 已就绪后再装；与 CUDA 不兼容时查官方 wheel，勿为迁就 mamba 降级 numpy。

## 复现 thyroid_infer

```bash
# 1) torch / torchvision：按本机 CUDA 自行安装
# 2)
cd MambaNAThyroidTrain
pip install -r requirements.txt
pip install -e ../MambaNAThyroid --no-deps
```

或直接使用已有 **thyroid_infer**（已含 torch）：

```bash
conda activate /mnt/wangbd8/workspace/envs/thyroid_infer
pip install -r requirements-mamba-minimal.txt
pip install -e /mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaNAThyroid --no-deps
```