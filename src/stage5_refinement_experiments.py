"""阶段 5：NN/PINN 初值 + least_squares 优化精修。

当前优先支持两个 2 参数任务：
1. bilayer: Air / SiO2 / TiO2 / Si
2. periodic_shared: Air / (SiO2 / TiO2)^N / Si，共享厚度参数 [d_sio2, d_tio2]

说明：
1. 不修改原始 TMM 物理公式；
2. 为了让 SciPy 有限差分 Jacobian 更稳定，这里单独使用 numpy float64 / complex128
   版本的相干 TMM wrapper；
3. alpha=0 对应无物理损失 baseline，alpha>0 对应 PINN；
4. warmup_epochs 表示前若干 epoch 只训练厚度损失。
"""

import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import least_squares

from stage3_bilayer_experiments import load_material_profiles, load_model as load_bilayer_model
from stage3_bilayer_experiments import train_model as train_bilayer_model
from stage4_periodic_shared_experiments import (
    alpha_tag,
    generate_dataset as generate_periodic_dataset,
    load_model as load_periodic_model,
    train_model as train_periodic_model,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed):
    """固定随机种子，便于复现实验。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_int_list(text):
    """把逗号分隔字符串解析成整数列表。"""
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_float_list(text):
    """把逗号分隔字符串解析成浮点数列表。"""
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def noise_tag(noise_level):
    """把噪声水平转换成稳定的文件夹名，例如 0.03 -> noise_0p03。"""
    return f"noise_{noise_level:.2f}".replace(".", "p")


def write_csv(path, rows, fieldnames):
    """保存 csv，使用 utf-8-sig 方便 Excel 打开。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ensure_bilayer_data(args):
    """阶段 5 不自动生成 bilayer 数据；缺失时给出明确提示。"""
    data_dir = Path(args.data_dir)
    required = ["train.npz", "val.npz", "test.npz", "wavelength.npy"]
    if all((data_dir / name).exists() for name in required):
        return
    raise FileNotFoundError(
        "Please generate bilayer data first:\n"
        "python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files --material-dir materials"
    )


def load_bilayer_test_arrays(data_dir):
    """读取 bilayer 测试集光谱、标签和波长。"""
    test = np.load(Path(data_dir) / "test.npz")
    wavelength = np.load(Path(data_dir) / "wavelength.npy").astype(np.float64)
    return test["spectra"].astype(np.float64), test["thickness"].astype(np.float64), wavelength


def sample_subset(spectra, thickness, num_refine_samples, seed):
    """从测试集抽取固定数量样本用于精修。"""
    total = len(thickness)
    count = min(num_refine_samples, total)
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=count, replace=False)
    return idx, spectra[idx], thickness[idx]


def to_numpy_complex_profile(value, wavelength_len):
    """把标量或波长依赖折射率整理成 [num_points] complex128。"""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.full(wavelength_len, arr, dtype=np.complex128)
    return arr.astype(np.complex128).reshape(-1)


def coherent_multilayer_reflectance_numpy(wavelength, thickness, n_list):
    """numpy float64 / complex128 版本相干多层膜反射率。"""
    wavelength = np.asarray(wavelength, dtype=np.float64).reshape(1, -1)
    thickness = np.asarray(thickness, dtype=np.float64)
    if thickness.ndim == 1:
        thickness = thickness.reshape(1, -1)

    batch_size, num_layers = thickness.shape
    num_points = wavelength.shape[1]
    if len(n_list) != num_layers + 2:
        raise ValueError("n_list length must equal num_layers + 2")

    n_profiles = [to_numpy_complex_profile(n, num_points).reshape(1, -1) for n in n_list]
    m11 = np.ones((batch_size, num_points), dtype=np.complex128)
    m12 = np.zeros((batch_size, num_points), dtype=np.complex128)
    m21 = np.zeros((batch_size, num_points), dtype=np.complex128)
    m22 = np.ones((batch_size, num_points), dtype=np.complex128)

    for layer_idx in range(num_layers):
        n1 = n_profiles[layer_idx]
        n2 = n_profiles[layer_idx + 1]
        r = (n1 - n2) / (n1 + n2)
        t = 2.0 * n1 / (n1 + n2)
        i11 = 1.0 / t
        i12 = r / t
        i21 = r / t
        i22 = 1.0 / t

        nm11 = m11 * i11 + m12 * i21
        nm12 = m11 * i12 + m12 * i22
        nm21 = m21 * i11 + m22 * i21
        nm22 = m21 * i12 + m22 * i22
        m11, m12, m21, m22 = nm11, nm12, nm21, nm22

        d_layer = thickness[:, layer_idx].reshape(-1, 1)
        delta = 2.0 * np.pi * n_profiles[layer_idx + 1] * d_layer / wavelength
        p_forward = np.exp(-1.0j * delta)
        p_backward = np.exp(1.0j * delta)
        m11 = m11 * p_forward
        m12 = m12 * p_backward
        m21 = m21 * p_forward
        m22 = m22 * p_backward

    n1 = n_profiles[-2]
    n2 = n_profiles[-1]
    r = (n1 - n2) / (n1 + n2)
    t = 2.0 * n1 / (n1 + n2)
    i11 = 1.0 / t
    i12 = r / t
    i21 = r / t
    i22 = 1.0 / t

    nm11 = m11 * i11 + m12 * i21
    nm12 = m11 * i12 + m12 * i22
    nm21 = m21 * i11 + m22 * i21
    nm22 = m21 * i12 + m22 * i22
    m11, _, m21, _ = nm11, nm12, nm21, nm22

    r_total = m21 / m11
    return np.abs(r_total) ** 2


def make_bilayer_reconstruct_fn(wavelength_np, nk_sio2, nk_tio2, nk_si):
    """构建 bilayer 的 numpy float64 TMM wrapper。"""
    n_list = [
        np.complex128(1.0 + 0.0j),
        np.asarray(nk_sio2[0].detach().cpu().numpy(), dtype=np.float64)
        + 1.0j * np.asarray(nk_sio2[1].detach().cpu().numpy(), dtype=np.float64),
        np.asarray(nk_tio2[0].detach().cpu().numpy(), dtype=np.float64)
        + 1.0j * np.asarray(nk_tio2[1].detach().cpu().numpy(), dtype=np.float64),
        np.asarray(nk_si[0].detach().cpu().numpy(), dtype=np.float64)
        + 1.0j * np.asarray(nk_si[1].detach().cpu().numpy(), dtype=np.float64),
    ]
    wavelength_np = np.asarray(wavelength_np, dtype=np.float64)

    def reconstruct(d_nm):
        thickness = np.asarray(d_nm, dtype=np.float64).reshape(1, 2)
        return coherent_multilayer_reflectance_numpy(wavelength_np, thickness, n_list)[0].astype(np.float64)

    return reconstruct


def make_periodic_shared_reconstruct_fn(wavelength_t, n_list_t, num_periods):
    """构建 periodic_shared 的 numpy float64 TMM wrapper。"""
    wavelength_np = np.asarray(wavelength_t.detach().cpu().numpy(), dtype=np.float64)
    n_list_np = []
    for item in n_list_t:
        if torch.is_tensor(item):
            if torch.is_complex(item):
                n_list_np.append(np.asarray(item.detach().cpu().numpy(), dtype=np.complex128))
            else:
                n_list_np.append(np.asarray(item.detach().cpu().numpy(), dtype=np.float64).astype(np.complex128))
        else:
            n_list_np.append(np.asarray(item, dtype=np.complex128))

    def reconstruct(d_nm):
        shared = np.asarray(d_nm, dtype=np.float64).reshape(1, 2)
        full = np.tile(shared, (1, num_periods)).reshape(1, 2 * num_periods)
        return coherent_multilayer_reflectance_numpy(wavelength_np, full, n_list_np)[0].astype(np.float64)

    return reconstruct


def prepare_bilayer_task(args):
    """准备双层膜任务所需的数据、模型和 TMM wrapper。"""
    ensure_bilayer_data(args)
    spectra, thickness, wavelength_np = load_bilayer_test_arrays(args.data_dir)
    sample_idx, spectra_sub, thickness_sub = sample_subset(spectra, thickness, args.num_refine_samples, args.seed)
    noise_level = float(getattr(args, "noise_level_for_data", 0.0))
    if noise_level > 0:
        rng = np.random.default_rng(args.seed + int(round(noise_level * 10000)) + 2025)
        noise = noise_level * rng.standard_normal(spectra_sub.shape)
        spectra_sub = np.clip(spectra_sub + noise, 0.0, 1.0)
    device = torch.device(args.device)
    wavelength_t = torch.from_numpy(wavelength_np.astype(np.float32)).to(device)
    nk_sio2, nk_tio2, nk_si = load_material_profiles(args, wavelength_t, device)

    task_dir = Path(getattr(args, "bilayer_task_dir_override", Path(args.results_dir) / "bilayer"))
    models_dir = Path(getattr(args, "model_dir_override", task_dir / "models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    input_dim = spectra.shape[1]
    nn_path = models_dir / "nn.pt"
    pinn_path = models_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"
    if args.retrain or not nn_path.exists():
        train_bilayer_model(args, nn_path, None, args.seed + 11)
    if args.retrain or not pinn_path.exists():
        train_bilayer_model(args, pinn_path, args.alpha, args.seed + 1011)

    return {
        "task_name": "bilayer",
        "task_dir": task_dir,
        "spectra": spectra_sub,
        "thickness": thickness_sub,
        "sample_index": sample_idx,
        "wavelength": wavelength_np,
        "nn_model": load_bilayer_model(args, nn_path, input_dim),
        "pinn_model": load_bilayer_model(args, pinn_path, input_dim),
        "reconstruct": make_bilayer_reconstruct_fn(wavelength_np, nk_sio2, nk_tio2, nk_si),
    }


def prepare_periodic_shared_task(args):
    """准备周期共享厚度任务所需的数据、模型和 TMM wrapper。"""
    data = generate_periodic_dataset(args, args.num_periods)
    spectra, thickness = data["test"]
    sample_idx, spectra_sub, thickness_sub = sample_subset(spectra, thickness, args.num_refine_samples, args.seed)

    task_dir = Path(args.results_dir) / f"periodic_shared_N{args.num_periods}"
    models_dir = task_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    input_dim = spectra.shape[1]
    nn_path = models_dir / "nn.pt"
    pinn_path = models_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"
    if args.retrain or not nn_path.exists():
        train_periodic_model(args, data, nn_path, None, args.seed + 21)
    if args.retrain or not pinn_path.exists():
        train_periodic_model(args, data, pinn_path, args.alpha, args.seed + 1021)

    return {
        "task_name": "periodic_shared",
        "task_dir": task_dir,
        "spectra": spectra_sub.astype(np.float64),
        "thickness": thickness_sub.astype(np.float64),
        "sample_index": sample_idx,
        "wavelength": data["wavelength"].detach().cpu().numpy().astype(np.float64),
        "nn_model": load_periodic_model(args, nn_path, input_dim),
        "pinn_model": load_periodic_model(args, pinn_path, input_dim),
        "reconstruct": make_periodic_shared_reconstruct_fn(data["wavelength"], data["n_list"], args.num_periods),
    }


def predict_init(model, spectrum, device):
    """用神经网络模型给单条光谱做初值预测。"""
    x = torch.from_numpy(np.asarray(spectrum, dtype=np.float32)[None, :]).to(device)
    with torch.no_grad():
        pred = model(x).cpu().numpy()[0]
    return pred.astype(np.float64)


def compute_mae(pred_d, true_d):
    """两个厚度参数的平均绝对误差。"""
    return float(np.mean(np.abs(np.asarray(pred_d, dtype=np.float64) - np.asarray(true_d, dtype=np.float64))))


def compute_spectrum_mse(reconstruct_fn, d_nm, spectrum):
    """计算给定厚度参数下的光谱重构 MSE。"""
    recon = reconstruct_fn(d_nm)
    spectrum = np.asarray(spectrum, dtype=np.float64)
    return float(np.mean((recon - spectrum) ** 2))


def residual_vector(d, spectrum, reconstruct_fn):
    """least_squares 残差：必须只依赖当前传入的 d。"""
    d = np.asarray(d, dtype=np.float64)
    recon = reconstruct_fn(d)
    spectrum = np.asarray(spectrum, dtype=np.float64)
    return (recon - spectrum).astype(np.float64)


def debug_residual_sensitivity(init_d, spectrum, reconstruct_fn):
    """检查 residual 是否真的随厚度变化。"""
    d0 = np.asarray(init_d, dtype=np.float64)
    d1 = d0 + np.array([1.0, 0.0], dtype=np.float64)
    d2 = d0 + np.array([0.0, 1.0], dtype=np.float64)
    r0 = residual_vector(d0, spectrum, reconstruct_fn)
    r1 = residual_vector(d1, spectrum, reconstruct_fn)
    r2 = residual_vector(d2, spectrum, reconstruct_fn)
    return {
        "delta_residual_norm_sio2": float(np.linalg.norm(r1 - r0)),
        "delta_residual_norm_tio2": float(np.linalg.norm(r2 - r0)),
    }


def refine_once(init_d, spectrum, reconstruct_fn, args):
    """对一个初值执行一次 least_squares。"""
    init_d = np.asarray(init_d, dtype=np.float64)
    spectrum = np.asarray(spectrum, dtype=np.float64)
    lower = np.full(2, args.d_min, dtype=np.float64)
    upper = np.full(2, args.d_max, dtype=np.float64)
    start = time.perf_counter()
    try:
        result = least_squares(
            fun=lambda d: residual_vector(d, spectrum, reconstruct_fn),
            x0=init_d,
            bounds=(lower, upper),
            loss=args.loss,
            max_nfev=args.max_nfev,
            jac="3-point",
            diff_step=args.diff_step,
            x_scale=np.array([args.x_scale, args.x_scale], dtype=np.float64),
            ftol=args.ftol,
            xtol=args.xtol,
            gtol=args.gtol,
        )
        refined = result.x.astype(np.float64)
        grad = getattr(result, "grad", None)
        return {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "cost": float(result.cost),
            "optimality": float(getattr(result, "optimality", np.nan)),
            "active_mask": "|".join(str(int(v)) for v in np.asarray(getattr(result, "active_mask", [0, 0])).tolist()),
            "grad_norm": float(np.linalg.norm(grad)) if grad is not None else np.nan,
            "time_sec": time.perf_counter() - start,
            "refined_d": refined,
            "delta_d_norm": float(np.linalg.norm(refined - init_d)),
        }
    except Exception as exc:
        return {
            "success": False,
            "status": -999,
            "message": str(exc),
            "nfev": np.nan,
            "cost": np.nan,
            "optimality": np.nan,
            "active_mask": "",
            "grad_norm": np.nan,
            "time_sec": time.perf_counter() - start,
            "refined_d": init_d.copy(),
            "delta_d_norm": 0.0,
        }


def refine_with_random_starts(spectrum, reconstruct_fn, args, seed):
    """随机采样多个初值，取最终 cost 最小的一次。"""
    rng = np.random.default_rng(seed)
    best_result = None
    best_init = None
    for _ in range(args.random_starts):
        init_d = rng.uniform(args.d_min, args.d_max, size=2).astype(np.float64)
        result = refine_once(init_d, spectrum, reconstruct_fn, args)
        score = result["cost"] if np.isfinite(result["cost"]) else np.inf
        if best_result is None or score < best_result["cost"]:
            best_result = result
            best_init = init_d
    return best_init, best_result


def build_row(sample_index, subset_index, task_name, init_method, result, true_d, init_d, refined_d, spectrum, reconstruct_fn):
    """整理单个样本的一行结果。"""
    init_spectrum_mse = compute_spectrum_mse(reconstruct_fn, init_d, spectrum)
    refined_spectrum_mse = compute_spectrum_mse(reconstruct_fn, refined_d, spectrum)
    return {
        "sample_index": int(sample_index),
        "subset_index": int(subset_index),
        "task": task_name,
        "init_method": init_method,
        "success": result["success"],
        "status": result["status"],
        "message": result["message"],
        "nfev": result["nfev"],
        "cost": result["cost"],
        "optimality": result["optimality"],
        "active_mask": result["active_mask"],
        "grad_norm": result["grad_norm"],
        "delta_d_norm": result["delta_d_norm"],
        "time_sec": result["time_sec"],
        "true_d_sio2": float(true_d[0]),
        "true_d_tio2": float(true_d[1]),
        "init_d_sio2": float(init_d[0]),
        "init_d_tio2": float(init_d[1]),
        "refined_d_sio2": float(refined_d[0]),
        "refined_d_tio2": float(refined_d[1]),
        "init_mae_nm": compute_mae(init_d, true_d),
        "refined_mae_nm": compute_mae(refined_d, true_d),
        "init_spectrum_mse": init_spectrum_mse,
        "refined_spectrum_mse": refined_spectrum_mse,
    }


def summarize_rows(rows):
    """按 init_method 汇总 refinement 指标。"""
    summary = []
    methods = sorted({row["init_method"] for row in rows})
    for method in methods:
        sub = [row for row in rows if row["init_method"] == method]
        success_mask = np.array([bool(row["success"]) for row in sub], dtype=bool)
        nfev = np.array([row["nfev"] for row in sub if np.isfinite(row["nfev"])], dtype=np.float64)
        delta_norms = np.array([row["delta_d_norm"] for row in sub], dtype=np.float64)
        cost_reductions = np.array([row["init_spectrum_mse"] - row["refined_spectrum_mse"] for row in sub], dtype=np.float64)
        summary.append(
            {
                "init_method": method,
                "num_samples": len(sub),
                "success_rate": float(success_mask.mean()) if len(sub) else 0.0,
                "mean_init_mae_nm": float(np.mean([row["init_mae_nm"] for row in sub])),
                "mean_refined_mae_nm": float(np.mean([row["refined_mae_nm"] for row in sub])),
                "median_init_mae_nm": float(np.median([row["init_mae_nm"] for row in sub])),
                "median_refined_mae_nm": float(np.median([row["refined_mae_nm"] for row in sub])),
                "mean_init_spectrum_mse": float(np.mean([row["init_spectrum_mse"] for row in sub])),
                "mean_refined_spectrum_mse": float(np.mean([row["refined_spectrum_mse"] for row in sub])),
                "mean_delta_d_norm": float(np.mean(delta_norms)),
                "median_delta_d_norm": float(np.median(delta_norms)),
                "mean_nfev": float(np.mean(nfev)) if len(nfev) else np.nan,
                "median_nfev": float(np.median(nfev)) if len(nfev) else np.nan,
                "mean_cost_reduction": float(np.mean(cost_reductions)),
                "median_cost_reduction": float(np.median(cost_reductions)),
                "mean_time_sec": float(np.mean([row["time_sec"] for row in sub])),
                "failure_count": int(np.sum(~success_mask)),
            }
        )
    return summary


def plot_before_after(summary_rows, output_path, before_key, after_key, ylabel, title):
    """比较不同初值方法优化前后的指标。"""
    methods = [row["init_method"] for row in summary_rows]
    x = np.arange(len(methods))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, [row[before_key] for row in summary_rows], width=width, label="优化前")
    plt.bar(x + width / 2, [row[after_key] for row in summary_rows], width=width, label="优化后")
    plt.xticks(x, methods, rotation=15)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_nfev(summary_rows, output_path):
    """比较不同初值方法的迭代次数。"""
    methods = [row["init_method"] for row in summary_rows]
    plt.figure(figsize=(8, 4))
    plt.bar(methods, [row["median_nfev"] for row in summary_rows])
    plt.ylabel("median nfev")
    plt.title("least_squares 迭代次数比较")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_scatter(rows, output_path):
    """画真实厚度 vs 初值 / 优化后厚度散点图。"""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for idx, title in [(0, "SiO2"), (1, "TiO2")]:
        ax = axes[idx]
        for method in sorted({row["init_method"] for row in rows}):
            sub = [row for row in rows if row["init_method"] == method]
            true_v = [row["true_d_sio2"] if idx == 0 else row["true_d_tio2"] for row in sub]
            init_v = [row["init_d_sio2"] if idx == 0 else row["init_d_tio2"] for row in sub]
            refined_v = [row["refined_d_sio2"] if idx == 0 else row["refined_d_tio2"] for row in sub]
            ax.scatter(true_v, init_v, s=10, alpha=0.18, label=f"{method} init")
            ax.scatter(true_v, refined_v, s=10, alpha=0.35, label=f"{method} refined")
        ax.plot([50, 500], [50, 500], "k--", linewidth=1)
        ax.set_xlabel("真实厚度 (nm)")
        ax.set_ylabel("预测厚度 (nm)")
        ax.set_title(title)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_example(rows, spectra, wavelength, reconstruct_fn, output_path):
    """随机取一个样本，画优化前后光谱。"""
    if not rows:
        return
    methods = sorted({row["init_method"] for row in rows})
    subset_idx = int(rows[0]["subset_index"])
    sample_rows = [row for row in rows if row["subset_index"] == subset_idx]
    input_spec = spectra[subset_idx]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(wavelength, input_spec, linewidth=2, label="R_input")
    axes[1].plot(wavelength, input_spec, linewidth=2, label="R_input")
    for method in methods:
        row = next(item for item in sample_rows if item["init_method"] == method)
        init_recon = reconstruct_fn([row["init_d_sio2"], row["init_d_tio2"]])
        refined_recon = reconstruct_fn([row["refined_d_sio2"], row["refined_d_tio2"]])
        axes[0].plot(wavelength, init_recon, "--", label=f"{method} init")
        axes[1].plot(wavelength, refined_recon, "--", label=f"{method} refined")
    axes[0].set_ylabel("反射率")
    axes[0].set_title("优化前光谱重构")
    axes[1].set_ylabel("反射率")
    axes[1].set_xlabel("波长 (nm)")
    axes[1].set_title("优化后光谱重构")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def print_debug_one_sample(sample_index, true_d, init_method, init_d, result_row, sensitivity):
    """打印单样本调试信息。"""
    print("=" * 72)
    print(f"[debug-one-sample] sample_index={sample_index}, init_method={init_method}")
    print(f"true_d        = {np.asarray(true_d, dtype=np.float64)}")
    print(f"init_d        = {np.asarray(init_d, dtype=np.float64)}")
    print(f"refined_d     = {[result_row['refined_d_sio2'], result_row['refined_d_tio2']]}")
    print(f"init_mae_nm   = {result_row['init_mae_nm']:.6f}")
    print(f"refined_mae_nm= {result_row['refined_mae_nm']:.6f}")
    print(f"init_spec_mse = {result_row['init_spectrum_mse']:.10f}")
    print(f"refined_spec_mse = {result_row['refined_spectrum_mse']:.10f}")
    print(f"nfev          = {result_row['nfev']}")
    print(f"status        = {result_row['status']}")
    print(f"message       = {result_row['message']}")
    print(f"optimality    = {result_row['optimality']}")
    print(f"grad_norm     = {result_row['grad_norm']}")
    print(f"delta_d_norm  = {result_row['delta_d_norm']:.6f}")
    print(f"delta_residual_norm_sio2 = {sensitivity['delta_residual_norm_sio2']:.10f}")
    print(f"delta_residual_norm_tio2 = {sensitivity['delta_residual_norm_tio2']:.10f}")


def build_period_sweep_summary_row(num_periods, summary_row):
    """把单个周期数的 summary 行扩展成总汇总表格式。"""
    init_mae = float(summary_row["mean_init_mae_nm"])
    refined_mae = float(summary_row["mean_refined_mae_nm"])
    init_mse = float(summary_row["mean_init_spectrum_mse"])
    refined_mse = float(summary_row["mean_refined_spectrum_mse"])
    mae_improvement = init_mae - refined_mae
    mse_improvement = init_mse - refined_mse
    return {
        "num_periods": int(num_periods),
        "num_layers": int(2 * num_periods),
        "init_method": summary_row["init_method"],
        "num_samples": int(summary_row["num_samples"]),
        "success_rate": float(summary_row["success_rate"]),
        "mean_init_mae_nm": init_mae,
        "mean_refined_mae_nm": refined_mae,
        "mae_improvement_nm": mae_improvement,
        "mae_improvement_percent": (mae_improvement / init_mae * 100.0) if init_mae > 0 else np.nan,
        "mean_init_spectrum_mse": init_mse,
        "mean_refined_spectrum_mse": refined_mse,
        "spectrum_mse_improvement": mse_improvement,
        "spectrum_mse_improvement_percent": (mse_improvement / init_mse * 100.0) if init_mse > 0 else np.nan,
        "median_nfev": float(summary_row["median_nfev"]),
        "mean_nfev": float(summary_row["mean_nfev"]),
        "mean_time_sec": float(summary_row["mean_time_sec"]),
        "mean_delta_d_norm": float(summary_row["mean_delta_d_norm"]),
        "median_delta_d_norm": float(summary_row["median_delta_d_norm"]),
        "mean_cost_reduction": float(summary_row["mean_cost_reduction"]),
        "median_cost_reduction": float(summary_row["median_cost_reduction"]),
        "failure_count": int(summary_row["failure_count"]),
    }


def build_noise_sweep_summary_row(noise_level, summary_row):
    """把单个噪声水平的 summary 行扩展成噪声 sweep 总汇总表格格式。"""
    init_mae = float(summary_row["mean_init_mae_nm"])
    refined_mae = float(summary_row["mean_refined_mae_nm"])
    init_mse = float(summary_row["mean_init_spectrum_mse"])
    refined_mse = float(summary_row["mean_refined_spectrum_mse"])
    mae_improvement = init_mae - refined_mae
    mse_improvement = init_mse - refined_mse
    return {
        "noise_level": float(noise_level),
        "init_method": summary_row["init_method"],
        "num_samples": int(summary_row["num_samples"]),
        "success_rate": float(summary_row["success_rate"]),
        "mean_init_mae_nm": init_mae,
        "mean_refined_mae_nm": refined_mae,
        "mae_improvement_nm": mae_improvement,
        "mae_improvement_percent": (mae_improvement / init_mae * 100.0) if init_mae > 0 else np.nan,
        "mean_init_spectrum_mse": init_mse,
        "mean_refined_spectrum_mse": refined_mse,
        "spectrum_mse_improvement": mse_improvement,
        "spectrum_mse_improvement_percent": (mse_improvement / init_mse * 100.0) if init_mse > 0 else np.nan,
        "median_nfev": float(summary_row["median_nfev"]),
        "mean_nfev": float(summary_row["mean_nfev"]),
        "mean_time_sec": float(summary_row["mean_time_sec"]),
        "mean_delta_d_norm": float(summary_row["mean_delta_d_norm"]),
        "median_delta_d_norm": float(summary_row["median_delta_d_norm"]),
        "mean_cost_reduction": float(summary_row["mean_cost_reduction"]),
        "median_cost_reduction": float(summary_row["median_cost_reduction"]),
        "failure_count": int(summary_row["failure_count"]),
    }


def plot_period_sweep_before_after(rows, output_path, before_key, after_key, ylabel, title):
    """画周期 sweep 中优化前后指标随周期数变化。"""
    methods = sorted({row["init_method"] for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    for idx, method in enumerate(methods):
        ax = axes[idx]
        sub = sorted([row for row in rows if row["init_method"] == method], key=lambda item: item["num_periods"])
        periods = [row["num_periods"] for row in sub]
        before = [row[before_key] for row in sub]
        after = [row[after_key] for row in sub]
        ax.plot(periods, before, marker="o", label="init")
        ax.plot(periods, after, marker="s", label="refined")
        ax.set_title(method)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[len(methods):]:
        ax.axis("off")
    for ax in axes[: len(methods)]:
        ax.set_xlabel("num_periods")
    fig.suptitle(title)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_period_sweep_single_metric(rows, output_path, key, ylabel, title):
    """画单个指标随周期数变化。"""
    plt.figure(figsize=(8, 5))
    for method in sorted({row["init_method"] for row in rows}):
        sub = sorted([row for row in rows if row["init_method"] == method], key=lambda item: item["num_periods"])
        periods = [row["num_periods"] for row in sub]
        values = [row[key] for row in sub]
        plt.plot(periods, values, marker="o", label=method)
    plt.xlabel("num_periods")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_noise_sweep_before_after(rows, output_path, before_key, after_key, ylabel, title):
    """画噪声 sweep 中优化前后指标随噪声水平变化。"""
    methods = sorted({row["init_method"] for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    for idx, method in enumerate(methods):
        ax = axes[idx]
        sub = sorted([row for row in rows if row["init_method"] == method], key=lambda item: item["noise_level"])
        noise_levels = [row["noise_level"] for row in sub]
        before = [row[before_key] for row in sub]
        after = [row[after_key] for row in sub]
        ax.plot(noise_levels, before, marker="o", label="init")
        ax.plot(noise_levels, after, marker="s", label="refined")
        ax.set_title(method)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[len(methods):]:
        ax.axis("off")
    for ax in axes[: len(methods)]:
        ax.set_xlabel("noise_level")
    fig.suptitle(title)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_noise_sweep_single_metric(rows, output_path, key, ylabel, title):
    """画单个指标随噪声水平变化。"""
    plt.figure(figsize=(8, 5))
    for method in sorted({row["init_method"] for row in rows}):
        sub = sorted([row for row in rows if row["init_method"] == method], key=lambda item: item["noise_level"])
        noise_levels = [row["noise_level"] for row in sub]
        values = [row[key] for row in sub]
        plt.plot(noise_levels, values, marker="o", label=method)
    plt.xlabel("noise_level")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_refinement(args):
    """执行阶段 5 单个任务的精修流程。"""
    set_seed(args.seed)
    task = prepare_bilayer_task(args) if args.task == "bilayer" else prepare_periodic_shared_task(args)
    device = torch.device(args.device)
    raw_rows = []
    midpoint = np.array([(args.d_min + args.d_max) / 2.0, (args.d_min + args.d_max) / 2.0], dtype=np.float64)
    sample_indices = [0] if args.debug_one_sample else list(range(len(task["spectra"])))

    for i in sample_indices:
        sample_index = int(task["sample_index"][i])
        spectrum = np.asarray(task["spectra"][i], dtype=np.float64)
        true_d = np.asarray(task["thickness"][i], dtype=np.float64)
        nn_init = predict_init(task["nn_model"], spectrum, device)
        pinn_init = predict_init(task["pinn_model"], spectrum, device)
        init_specs = {
            "midpoint_init": midpoint.copy(),
            "nn_init": nn_init,
            "pinn_init": pinn_init,
        }

        for method, init_d in init_specs.items():
            sensitivity = debug_residual_sensitivity(init_d, spectrum, task["reconstruct"])
            result = refine_once(init_d, spectrum, task["reconstruct"], args)
            row = build_row(sample_index, i, task["task_name"], method, result, true_d, init_d, result["refined_d"], spectrum, task["reconstruct"])
            raw_rows.append(row)
            if args.debug_one_sample:
                print_debug_one_sample(sample_index, true_d, method, init_d, row, sensitivity)

        random_init, random_result = refine_with_random_starts(
            spectrum, task["reconstruct"], args, args.seed + sample_index + i * 17
        )
        random_sensitivity = debug_residual_sensitivity(random_init, spectrum, task["reconstruct"])
        row = build_row(sample_index, i, task["task_name"], "random_init", random_result, true_d, random_init, random_result["refined_d"], spectrum, task["reconstruct"])
        raw_rows.append(row)
        if args.debug_one_sample:
            print_debug_one_sample(sample_index, true_d, "random_init", random_init, row, random_sensitivity)

    raw_fields = [
        "sample_index",
        "subset_index",
        "task",
        "init_method",
        "success",
        "status",
        "message",
        "nfev",
        "cost",
        "optimality",
        "active_mask",
        "grad_norm",
        "delta_d_norm",
        "time_sec",
        "true_d_sio2",
        "true_d_tio2",
        "init_d_sio2",
        "init_d_tio2",
        "refined_d_sio2",
        "refined_d_tio2",
        "init_mae_nm",
        "refined_mae_nm",
        "init_spectrum_mse",
        "refined_spectrum_mse",
    ]
    write_csv(task["task_dir"] / "refinement_raw.csv", raw_rows, raw_fields)

    summary_rows = summarize_rows(raw_rows)
    summary_fields = [
        "init_method",
        "num_samples",
        "success_rate",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "median_init_mae_nm",
        "median_refined_mae_nm",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "mean_delta_d_norm",
        "median_delta_d_norm",
        "mean_nfev",
        "median_nfev",
        "mean_cost_reduction",
        "median_cost_reduction",
        "mean_time_sec",
        "failure_count",
    ]
    write_csv(task["task_dir"] / "refinement_summary.csv", summary_rows, summary_fields)

    plot_before_after(
        summary_rows,
        task["task_dir"] / "refinement_mae_comparison.png",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "mean MAE (nm)",
        "优化前后 MAE 比较",
    )
    plot_before_after(
        summary_rows,
        task["task_dir"] / "refinement_spectrum_mse_comparison.png",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "mean spectrum MSE",
        "优化前后光谱 MSE 比较",
    )
    plot_nfev(summary_rows, task["task_dir"] / "nfev_comparison.png")
    plot_scatter(raw_rows, task["task_dir"] / "prediction_scatter_before_after.png")
    plot_example(raw_rows, task["spectra"], task["wavelength"], task["reconstruct"], task["task_dir"] / "example_reconstruction_before_after.png")
    return task["task_dir"], raw_rows, summary_rows


def run_period_sweep(args):
    """对 periodic_shared 任务运行多个周期数的精修对比实验。"""
    if args.task != "periodic_shared":
        raise ValueError("--run-period-sweep 只支持 --task periodic_shared。")

    periods = parse_int_list(args.sweep_periods)
    aggregate_rows = []
    for num_periods in periods:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.num_periods = num_periods
        task_dir, _, summary_rows = run_refinement(sub_args)
        print(f"[period sweep] N={num_periods} 完成，结果目录: {task_dir}")
        for summary_row in summary_rows:
            aggregate_rows.append(build_period_sweep_summary_row(num_periods, summary_row))

    summary_fields = [
        "num_periods",
        "num_layers",
        "init_method",
        "num_samples",
        "success_rate",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "mae_improvement_nm",
        "mae_improvement_percent",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "spectrum_mse_improvement",
        "spectrum_mse_improvement_percent",
        "median_nfev",
        "mean_nfev",
        "mean_time_sec",
        "mean_delta_d_norm",
        "median_delta_d_norm",
        "mean_cost_reduction",
        "median_cost_reduction",
        "failure_count",
    ]
    write_csv(Path(args.results_dir) / "period_sweep_refinement_summary.csv", aggregate_rows, summary_fields)
    plot_period_sweep_before_after(
        aggregate_rows,
        Path(args.results_dir) / "period_sweep_mae_comparison.png",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "mean MAE (nm)",
        "周期数对比：优化前后 MAE",
    )
    plot_period_sweep_before_after(
        aggregate_rows,
        Path(args.results_dir) / "period_sweep_spectrum_mse_comparison.png",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "mean spectrum MSE",
        "周期数对比：优化前后光谱 MSE",
    )
    plot_period_sweep_single_metric(
        aggregate_rows,
        Path(args.results_dir) / "period_sweep_nfev_comparison.png",
        "median_nfev",
        "median nfev",
        "周期数对比：least_squares 迭代次数",
    )
    plot_period_sweep_single_metric(
        aggregate_rows,
        Path(args.results_dir) / "period_sweep_improvement.png",
        "mae_improvement_nm",
        "MAE improvement (nm)",
        "周期数对比：精修带来的厚度 MAE 改善",
    )
    return Path(args.results_dir), aggregate_rows


def run_noise_sweep(args):
    """对 bilayer 任务运行不同噪声水平下的精修对比实验。"""
    if args.task != "bilayer":
        raise ValueError("--run-noise-sweep 只支持 --task bilayer。")

    noise_levels = parse_float_list(args.noise_levels)
    base_dir = Path(args.results_dir) / "bilayer_noise"
    aggregate_rows = []
    for noise_level in noise_levels:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.noise_level_for_data = noise_level
        sub_args.bilayer_task_dir_override = base_dir / noise_tag(noise_level)
        sub_args.model_dir_override = base_dir / "models"
        task_dir, _, summary_rows = run_refinement(sub_args)
        print(f"[noise sweep] noise={noise_level:.2f} 完成，结果目录: {task_dir}")
        for summary_row in summary_rows:
            aggregate_rows.append(build_noise_sweep_summary_row(noise_level, summary_row))

    summary_fields = [
        "noise_level",
        "init_method",
        "num_samples",
        "success_rate",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "mae_improvement_nm",
        "mae_improvement_percent",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "spectrum_mse_improvement",
        "spectrum_mse_improvement_percent",
        "median_nfev",
        "mean_nfev",
        "mean_time_sec",
        "mean_delta_d_norm",
        "median_delta_d_norm",
        "mean_cost_reduction",
        "median_cost_reduction",
        "failure_count",
    ]
    write_csv(base_dir / "noise_sweep_refinement_summary.csv", aggregate_rows, summary_fields)
    plot_noise_sweep_before_after(
        aggregate_rows,
        base_dir / "noise_sweep_mae_comparison.png",
        "mean_init_mae_nm",
        "mean_refined_mae_nm",
        "mean MAE (nm)",
        "噪声水平对比：优化前后 MAE",
    )
    plot_noise_sweep_before_after(
        aggregate_rows,
        base_dir / "noise_sweep_spectrum_mse_comparison.png",
        "mean_init_spectrum_mse",
        "mean_refined_spectrum_mse",
        "mean spectrum MSE",
        "噪声水平对比：优化前后光谱 MSE",
    )
    plot_noise_sweep_single_metric(
        aggregate_rows,
        base_dir / "noise_sweep_nfev_comparison.png",
        "median_nfev",
        "median nfev",
        "噪声水平对比：least_squares 迭代次数",
    )
    plot_noise_sweep_single_metric(
        aggregate_rows,
        base_dir / "noise_sweep_improvement.png",
        "mae_improvement_nm",
        "MAE improvement (nm)",
        "噪声水平对比：精修带来的厚度 MAE 改善",
    )
    return base_dir, aggregate_rows


def main():
    parser = argparse.ArgumentParser(description="阶段 5：NN/PINN 初值 + least_squares 优化精修。")
    parser.add_argument("--task", choices=["bilayer", "periodic_shared"], default="bilayer")
    parser.add_argument("--results-dir", type=str, default="results/stage5_refinement")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--data-dir", type=str, default="data/bilayer")
    parser.add_argument("--num-periods", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-refine-samples", type=int, default=200)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--random-starts", type=int, default=3)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--loss", type=str, default="soft_l1", choices=["linear", "soft_l1", "huber"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-batch-size", type=int, default=1024)
    parser.add_argument("--diff-step", type=float, default=1e-3)
    parser.add_argument("--x-scale", type=float, default=100.0)
    parser.add_argument("--ftol", type=float, default=1e-10)
    parser.add_argument("--xtol", type=float, default=1e-10)
    parser.add_argument("--gtol", type=float, default=1e-10)
    parser.add_argument("--debug-one-sample", action="store_true")
    parser.add_argument("--run-noise-sweep", action="store_true")
    parser.add_argument("--noise-levels", type=str, default="0,0.01,0.03,0.05,0.10")
    parser.add_argument("--run-period-sweep", action="store_true")
    parser.add_argument("--sweep-periods", type=str, default="5,10,25,50")
    args = parser.parse_args()

    if args.run_noise_sweep:
        results_dir, _ = run_noise_sweep(args)
        print("阶段 5 bilayer 噪声精修实验完成")
        print(f"结果目录: {results_dir}")
    elif args.run_period_sweep:
        results_dir, _ = run_period_sweep(args)
        print("阶段 5 周期数对比精修实验完成")
        print(f"结果目录: {results_dir}")
    else:
        task_dir, _, _ = run_refinement(args)
        print("阶段 5 精修实验完成")
        print(f"结果目录: {task_dir}")


if __name__ == "__main__":
    main()
