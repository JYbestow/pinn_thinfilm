# pinn_thinfilm 文件整理说明

## 整理原则

项目已有大量 checkpoint、数据缓存和历史报告。为确保旧的恢复命令、结果链接与审计路径仍可使用，本次整理采用**建立导航、标记用途、保留原路径**的方式，而不批量移动或删除目录。

这比按名称强行重排更安全：许多训练脚本会在结果目录中寻找固定名称的 checkpoint、`run_state.json`、缓存数据和日志；移动后很容易造成“代码能运行但无法复核旧结果”的隐患。

## 建议的日常入口

```text
README.md                                      项目总体边界与历史路线
docs/PROJECT_LOG.md                            按 Stage 记录的详细实验日志
docs/PROJECT_FILE_GUIDE.md                     本文件：文件导航与命名约定
results/README.md                              实验结果目录索引
reports/PROJECT_WORK_SUMMARY_2026-07-19.md     当前工作总结与结论
```

## 目录职责

```text
pinn_thinfilm/
├─ materials/       固定材料 n/k 数据与来源快照；不要随意覆盖
├─ data/            可复用数据；当前正式基准的数据冻结信息应随结果目录一同核对
├─ src/             主线与历史实验脚本，见 src/README.md
├─ configs/         主线、补全分析和层数扫描的配置文件
├─ scripts/         启动、监控及顺序执行脚本
├─ results/         原始实验资产，见 results/README.md
├─ reports/         面向阅读者的专题报告与项目总览
├─ docs/            项目说明、阶段日志和文件导航
├─ tests/           TMM 与训练链路的检查代码
├─ results_smoke/   早期 smoke 运行产物；保留但不用于正式结论
└─ results_debug/   早期 debug 运行产物；保留但不用于正式结论
```

## 当前“正式”与“探索”口径

| 类别 | 可以用于什么 | 不可以用于什么 |
|---|---|---|
| `final_unified_40_160_v2` + `..._completion` | 当前 40–160 nm、2048 点统一基准及其统计补全 | 外推到实测仪器或任意训练 seed |
| `stage21_sub50nm_alignment_formal_v1` | `[10,50)` nm 课题对齐 benchmark | 与 40–160 nm MAE 直接比较 |
| Stage22–37 诊断 | 解释采样、层数、候选与弱可辨识性 | 宣称已得到新的正式精度上限 |
| Kim 2020 支线 | 验证 CNN 初值 + 有界物理精修的方法流程 | 宣称已严格复现论文实测样品 |
| Five-layer 支线 | 研究局部 CNN 与候选输出 | 替代 20 层主线结论 |
| smoke/probe/debug | 复现运行环境、显存与恢复问题 | 报告正式性能数字 |

## 后续新增实验的最低规范

1. 新脚本放在 `src/`，文件名说明阶段与目的；不要覆盖旧 Stage 脚本。
2. 新结果使用独立的 `results/<experiment>_vN/` 目录。
3. 每个正式结果目录至少保存 `run_state.json`、配置、checkpoint、表格、图、简短报告与数据/材料 hash。
4. 先做 `smoke`，正式运行与 smoke 分目录。
5. 在 `docs/PROJECT_LOG.md` 与 `results/README.md` 中增加一行索引；不要只在聊天记录中保留结论。
