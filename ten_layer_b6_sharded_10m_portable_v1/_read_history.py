"""读取本实验包内已归档训练历史的简易工具。"""

import csv
from pathlib import Path


# 使用脚本自身所在目录，避免依赖原主机的绝对路径。
path = Path(__file__).resolve().parent / "results" / "ten_b6_sharded_10M_seed5101_ep40" / "training_history.csv"
with open(path, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    print(f"columns: {reader.fieldnames}")
    rows = list(reader)
for r in rows:
    k = list(r.keys())[0]
    loss = float(r['train_loss_normalized_mse'])
    mae = float(r['validation_mae_nm'])
    corr = float(r['validation_corr'])
    sec = float(r['epoch_seconds'])
    print(f"{k}={r[k]:>3s}  loss={loss:.6f}  val_mae={mae:.2f}nm  corr={corr:.4f}  time={sec:.0f}s")
