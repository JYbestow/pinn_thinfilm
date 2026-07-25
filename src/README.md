# src 目录导航

`src/` 同时保存正式主线代码与历史探索脚本。文件名中的 Stage 编号代表实验演进顺序，**不代表所有脚本都属于当前正式结论**。

## 当前主线：优先维护

| 文件 | 职责 |
|---|---|
| `tmm_torch_differentiable.py` | 可微 PyTorch TMM：PINN 光谱重建与 Jacobian 的物理核心 |
| `tmm_numpy_independent.py` | 独立 NumPy TMM：与可微实现交叉核对 |
| `stage13_single_spectrum_pinn.py` | `Stage13CNN` 一维残差 CNN 网络定义、材料读取与基础损失函数 |
| `final_unified_40_160_pipeline.py` | 40–160 nm 主线的数据/运行准备 |
| `final_unified_train_main.py` | M1 纯监督 CNN 训练入口 |
| `final_unified_train_physics.py` | M2/M3/M4 物理约束训练入口 |
| `final_unified_evaluate.py` | 主线 checkpoint 的统一评估 |
| `final_unified_completion_pipeline.py` | bootstrap、external、conformal、risk、Jacobian、层数扫描与报告补全 |
| `plot_final_unified_bootstrap.py` | 从审计 CSV 生成 bootstrap 置信区间图；不重算实验结果 |

## 专题支线

- `reproduce_kim2020_cnn_lm.py`：Kim 2020 两层 CNN + 有界 LM 方法流程复现。
- `five_layer_*.py`：五层局部 CNN、候选覆盖率和多起点 TMM 支线。
- `stage23*`–`stage37*`：1024/2048 信息量、cINN、TFNN、候选选择、可辨识性与架构诊断。
- `stage38*`、`stage39*`：后续架构与训练稳定性探索。

## 历史开发脚本

`stage1`–`stage22_*`、`stage4_*`–`stage12_*` 用于保留建模链路与历史可复核性。除修复明确 bug 外，不建议直接在其中新增正式实验；新实验应使用独立文件与独立结果目录。

## 命名约定

- `*_smoke`：小数据/少 epoch 的可运行性检查。
- `*_quick`：低预算趋势检查，不是正式统计结果。
- `*_formal` 或无 smoke/quick 的 v1/v2：正式运行版本，但仍需核对其 README/报告中的任务协议。
- `*_v2`：通常表示对 v1 的物理符号、数据或训练问题作出修正后的版本；两者不能直接混合汇总。
