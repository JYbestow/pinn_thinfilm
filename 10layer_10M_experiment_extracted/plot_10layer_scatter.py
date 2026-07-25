"""画当前最佳 10 层模型的预测散点图（不干扰训练）。"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PACKAGE_ROOT = Path(__file__).resolve().parent

import run_five_layer_b4w as _rt
_rt.PACKAGE_ROOT = PACKAGE_ROOT
_rt.CODE_VERSION = "plot"
_rt.LAYERS = 10
_rt.LAYER_MATERIALS = ("SiO2", "TiO2") * 5
_rt.THICKNESS_MAX_NM = _rt.THICKNESS_MIN_NM + _rt.THICKNESS_SPAN_NM

from run_five_layer_b4w import (
    LAYERS, WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS,
    THICKNESS_MIN_NM, THICKNESS_SPAN_NM, build_n_profiles,
    MemmapSpectrumDataset, cache_paths, data_loader, make_input, torch_load,
)
from b4w_model import FiveLayerB4WGatedFPN as Model

MATERIALS = ("SiO2", "TiO2") * 5
RESULTS = PACKAGE_ROOT / "results" / "ten_b6_sharded_10M_seed5101_ep40"
CACHE = PACKAGE_ROOT / "data_cache_10layer_v1_10M"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 加载最佳模型
ckpt = torch_load(RESULTS / "best_model.pt", device)
model = Model(output_dim=LAYERS).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()
print(f"Loaded best model: epoch={ckpt['epoch']}, val_mae={ckpt['validation_mae_nm']:.4f}nm")

# 测试集
paths = cache_paths(CACHE)
test_ds = MemmapSpectrumDataset(paths["test_reflectance"], paths["test_thickness"], 10000)
wavelength_channel = torch.linspace(-1, 1, WAVELENGTH_POINTS, device=device).unsqueeze(0)
wavelength_np = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS, dtype=np.float32)
n_profiles = build_n_profiles(wavelength_np, device)

# 预测
loader = data_loader(test_ds, batch_size=512, shuffle=False, seed=5101, device=device)
preds, truths = [], []
with torch.no_grad():
    for reflectance, target_norm in loader:
        x, y = make_input(reflectance, target_norm, wavelength_channel, device)
        pred_nm = model(x).cpu().numpy()
        true_nm = (y * THICKNESS_SPAN_NM + THICKNESS_MIN_NM).cpu().numpy()
        preds.append(pred_nm)
        truths.append(true_nm)
pred = np.concatenate(preds)
truth = np.concatenate(truths)

# 算指标
error = pred - truth
mae = float(np.abs(error).mean())
rmse = float(np.sqrt(np.square(error).mean()))
per_layer_mae = np.abs(error).mean(axis=0)
print(f"Test MAE: {mae:.4f} nm, RMSE: {rmse:.4f} nm")
for i in range(LAYERS):
    print(f"  Layer {i+1} ({MATERIALS[i]}): MAE={per_layer_mae[i]:.4f} nm")

# 画图
fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), sharex=True, sharey=True)
for layer in range(LAYERS):
    ax = axes[layer // 5][layer % 5]
    ax.scatter(truth[:, layer], pred[:, layer], s=2, alpha=0.3, color="#3874a8")
    ax.plot([40, 160], [40, 160], "k--", linewidth=1)
    ax.set_title(f"Layer {layer+1} ({MATERIALS[layer]})\nMAE={per_layer_mae[layer]:.2f}nm")
    ax.set_xlim(40, 160); ax.set_ylim(40, 160)
    ax.grid(alpha=0.2)

fig.suptitle(f"10-Layer B6 Gated FPN | Epoch {ckpt['epoch']} | Test MAE={mae:.2f}nm", fontsize=13)
fig.tight_layout()
out = RESULTS / "scatter_epoch13.png"
fig.savefig(out, dpi=150)
print(f"\nSaved: {out}")
plt.close(fig)
