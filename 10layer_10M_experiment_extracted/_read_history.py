import csv
path = r'C:\Users\Administrator\Desktop\five_layer_b6_only_portable_v1\results\ten_b6_sharded_10M_seed5101_ep40\training_history.csv'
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
