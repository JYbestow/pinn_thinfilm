# 统一 v2 可复现性说明

- 配置：`configs/final_unified_40_160_v2.yaml`。
- 冻结数据：`results/final_unified_40_160_v2/data/`；split 哈希见 `tables/02_dataset_manifest.json`。
- TMM 闭环：`tables/03_tmm_closure.json`。
- CNN 训练：`src/final_unified_train_main.py --seed 0|1|2`；每个 checkpoint 的 validation 指标位于 `main/`。
- 只读评估：`src/final_unified_evaluate.py`；原始逐 seed 结果为 `tables/09_external_validation.csv`，聚合结果为 `tables/06_main_aggregate.csv`。
- 所有 v2 路径均独立于 `final_40_160_v1`、Stage38、Stage39 和 Stage39A；未覆盖历史数据。
