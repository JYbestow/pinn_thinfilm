"""完成最终评估和报告生成（训练已完成，只需跑 eval）。"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PACKAGE_ROOT = Path(__file__).resolve().parent
import run_five_layer_b4w as _rt
_rt.PACKAGE_ROOT = PACKAGE_ROOT
_rt.CODE_VERSION = "ten-layer-b6-lr-portable-v1-sharded"
_rt.LAYERS = 10
_rt.LAYER_MATERIALS = ("SiO2", "TiO2") * 5
_rt.THICKNESS_MAX_NM = _rt.THICKNESS_MIN_NM + _rt.THICKNESS_SPAN_NM

from run_five_layer_b4w import (
    LAYERS, WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS,
    THICKNESS_MIN_NM, THICKNESS_SPAN_NM,
    build_n_profiles, reflectance_tmm, cache_paths, utc_now, write_json, write_csv,
    MemmapSpectrumDataset, data_loader, make_input,
    validation_metrics, predict_and_evaluate, midpoint_metrics, compact_metrics,
    write_result_tables, plot_outputs, write_report, torch_load,
)
from b4w_model import FiveLayerB4WGatedFPN as Model

RESULTS = PACKAGE_ROOT / "results" / "ten_b6_sharded_10M_seed5101_ep40"
CACHE = PACKAGE_ROOT / "data_cache_10layer_v1_10M"
EVAL_BATCH = 1024
SEED = 5101
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 载入最佳模型
ckpt = torch_load(RESULTS / "best_model.pt", device)
run_config = ckpt["run_config"]
model = Model(output_dim=LAYERS).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()
best_epoch = ckpt["epoch"]
best_mae = ckpt["validation_mae_nm"]
print(f"Best model: epoch={best_epoch}, val_mae={best_mae:.4f}nm")

# 准备数据
paths = cache_paths(CACHE)
val_ds = MemmapSpectrumDataset(paths["validation_reflectance"], paths["validation_thickness"], 5000)
test_ds = MemmapSpectrumDataset(paths["test_reflectance"], paths["test_thickness"], 10000)
ext_ds = MemmapSpectrumDataset(paths["external_clean_reflectance"], paths["external_clean_thickness"], 5000)
wavelength_channel = torch.linspace(-1, 1, WAVELENGTH_POINTS, device=device).unsqueeze(0)
wavelength_np = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS, dtype=np.float32)
wavelength_physical = torch.from_numpy(wavelength_np).to(device)
n_profiles = build_n_profiles(wavelength_np, device)

# 评估
final_val = validation_metrics(model=model, dataset=val_ds, batch_size=EVAL_BATCH, seed=SEED, wavelength_channel=wavelength_channel, device=device)
test, test_pred, test_truth = predict_and_evaluate(model=model, dataset=test_ds, batch_size=EVAL_BATCH, seed=SEED, wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical, n_profiles=n_profiles, device=device)
ext, ext_pred, ext_truth = predict_and_evaluate(model=model, dataset=ext_ds, batch_size=EVAL_BATCH, seed=SEED, wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical, n_profiles=n_profiles, device=device)
test_bl, ext_bl = midpoint_metrics(test_ds), midpoint_metrics(ext_ds)

print(f"Test MAE: {test['mae_nm']:.4f}nm, Ext MAE: {ext['mae_nm']:.4f}nm")

# 写结果
write_result_tables(root=RESULTS, model_key="b6_gated_fpn", validation=final_val, test=test, external=ext, test_baseline=test_bl, external_baseline=ext_bl, test_prediction=test_pred, test_truth=test_truth, external_prediction=ext_pred, external_truth=ext_truth)

# 读 history
import csv
history_path = RESULTS / "training_history.csv"
history = []
with open(history_path, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        history.append(r)

plot_outputs(RESULTS, history, test_pred, test_truth, test)

write_report(root=RESULTS, run_config=run_config, model_key="b6_gated_fpn", validation=final_val, test=test, external=ext, test_baseline=test_bl, external_baseline=ext_bl, best_epoch=best_epoch)

summary = {
    "status": "completed", "completed_utc": utc_now(),
    "best_epoch": best_epoch, "best_validation_mae_nm": best_mae,
    "test": compact_metrics(test), "external_clean": compact_metrics(ext),
    "test_midpoint_baseline": compact_metrics(test_bl),
    "external_midpoint_baseline": compact_metrics(ext_bl),
    "training_seconds": float(history[-1]["epoch_seconds"]),
    "checkpoint": str(RESULTS / "best_model.pt"),
}
write_json(RESULTS / "summary.json", summary)
print("Done! All reports generated.")
