# 物性预测（ThermoML风格）复现实验框架

目标：把 `smiles/inchi + (T,P[,x]) -> y` 的条件物性/相平衡回归任务，按 `Random / Molecule / Scaffold / Condition OOD` 协议切分，跑一套可复现 baselines 与消融开关。

## 快速开始（先跑通流程）

1) 安装依赖（建议虚拟环境）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

说明：`rdkit-pypi` 当前在很多环境下仍要求 `numpy<2`；因此本项目依赖已固定为 `numpy<2.0`，强烈建议在 `.venv` 中安装，避免影响你全局 Python。

2) 用内置示例数据跑一次 baseline

```powershell
python -m physprop.cli run --config configs/example_density.yaml
```

结果会写到 `runs/` 下（包含 `metrics.json`、`predictions.csv`、`model.joblib`）。

3) 一键跑完“对比试验矩阵”（多个切分 × 多个模型 × 多个特征 × 是否使用条件）

```powershell
python -m physprop.cli sweep --config configs/example_sweep.yaml
```

会在 `runs/example_sweep/summary.csv` 汇总每个组合的 val/test 指标，直接可用于 Table 2/消融表格的底稿。

## 论文级复现（ThermoML JSON-LD：TCA 子集示例）

本仓库支持直接从 `chalklab/Dataset-NIST-TRC-JSONLD` 提供的 ThermoML JSON-LD 打包文件构建数据集并跑 sweep。

```powershell
.\scripts\run_paper_tca_all.ps1
```

- 数据来源：`https://github.com/chalklab/Dataset-NIST-TRC-JSONLD`（脚本默认下载 `tca_221221.zip`）
- 论文主文档：
  - `paper/paper_project_6parts.md`：论文写作 6 部分结构化材料（方法、动机、原理、数据、对比、消融）
  - `paper/paper_ready_physprop_TCA.md`：论文级结果与结论摘要（含对比与消融关键表）
- 关键结果表（由脚本自动生成）：
  - 密度（压力完备子集）：`paper/results_tca_mass_density_pressure_required_baseline_v1.md`、`paper/results_tca_mass_density_pressure_required_method_dualfeat_v2.md`
  - 黏度：`paper/results_tca_dynamic_viscosity_baseline_v2.md`、`paper/results_tca_dynamic_viscosity_method_final_v1.md`

## 接入你自己的数据

准备一个 CSV（UTF-8），至少包含这些列：

- `smiles` 或 `inchi`（二选一）
- `T`（温度，K）
- `P`（压力，Pa；如果没有就填同一个常数也行）
- `y`（目标值）
- 可选：`property`（性质名/任务名），用于多任务数据在同一文件中共存

然后参考 `configs/example_density.yaml` 新建你的配置，指定 `data.path`。

可选清洗开关：

- `data.dedup.enabled: true`：对重复的 `(smiles,T,P)` 做均值聚合（对应 ThermoML 的重复观测场景）。
- `data.transforms.log_target: true`：对 `y` 做 `log` 变换（要求 `y>0`）。

## 实现的 baselines（当前版本）

- `mean` / `median`
- `ridge`（描述符+线性）
- `svr_rbf`（描述符+SVR）
- `rf`（描述符+随机森林）
- `xgb`（描述符+梯度提升树）
- `fp_mlp`（Morgan指纹 + MLPRegressor）

## 切分协议（防泄漏）

- `random`
- `molecule`（按分子分组，分子不同才跨集合）
- `scaffold`（Murcko scaffold 分组）
- `condition_ood`（按温度阈值切分：训练低温，测试高温；阈值来自分位数）

## 说明

- 当前仓库只实现“可复现 baselines + 切分 + 评估 + 消融开关”的最小闭环；GNN/Transformer 可以在此基础上按同样协议接入。
- 对应论文思路与实验设计见 `PRD.md:31`。
