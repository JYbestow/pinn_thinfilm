"""阶段 3 双层膜进一步分析。

分析内容：
1. d_SiO2、d_TiO2 预测散点图。
2. 每层厚度误差分布直方图。
3. 少样本实验重复训练，输出均值和标准差。
4. MLP 与 1D-CNN 对比。
5. 不同厚度范围下 NN 与 PINN 对比。
"""

import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from dataset_multilayer import generate_multilayer_dataset
from materials import default_material_dir, load_material_nk, split_complex_nk
from model import MultiThicknessMLP, SpectrumCNN1D
from tmm_multilayer import air_sio2_tio2_si_reflectance_dispersion

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_float_list(value):
    """把命令行中的 '0.01,0.1,1' 转成浮点数列表。"""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value):
    """把命令行中的 '100,500,1000' 转成整数列表。"""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_range_list(value):
    """把 '50:300,50:500,100:1000' 转成 [(50,300), ...]。"""
    ranges = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        left, right = item.split(":")
        ranges.append((float(left), float(right)))
    return ranges


def range_tag(d_min, d_max):
    return f"{d_min:g}_{d_max:g}".replace(".", "p")


def alpha_tag(alpha):
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def ensure_dataset(data_dir, args, d_min, d_max, seed):
    """如果指定目录没有双层膜数据，就按给定厚度范围自动生成。"""
    data_dir = Path(data_dir)
    required = ["train.npz", "val.npz", "test.npz", "wavelength.npy"]
    if all((data_dir / name).exists() for name in required):
        return
    generate_multilayer_dataset(
        output_dir=data_dir,
        num_samples=args.num_samples,
        num_points=args.num_points,
        d1_min=d_min,
        d1_max=d_max,
        d2_min=d_min,
        d2_max=d_max,
        use_material_files=True,
        material_dir=args.material_dir,
        seed=seed,
    )


def load_split(data_dir, split, max_samples=None, seed=42):
    data = np.load(Path(data_dir) / f"{split}.npz")
    spectra = data["spectra"].astype(np.float32)
    thickness = data["thickness"].astype(np.float32)
    if max_samples is not None and max_samples < len(thickness):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(thickness), size=max_samples, replace=False)
        spectra = spectra[idx]
        thickness = thickness[idx]
    return TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())


def make_loader(spectra, thickness, batch_size):
    return DataLoader(
        TensorDataset(torch.from_numpy(spectra.astype(np.float32)).float(), torch.from_numpy(thickness.astype(np.float32)).float()),
        batch_size=batch_size,
    )


def normalize_thickness(thickness, d_min, d_max):
    """把 nm 厚度映射到 [0, 1]，用于计算 L_thickness。"""
    return (thickness - d_min) / (d_max - d_min)


def load_material_profiles(material_dir, wavelength, device):
    """读取三种材料的 n/k 色散，并放到 CPU 或 GPU 上供 TMM 使用。"""
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    nk_sio2 = split_complex_nk(load_material_nk("SiO2", wavelength, material_dir))
    nk_tio2 = split_complex_nk(load_material_nk("TiO2-Rutile", wavelength, material_dir))
    nk_si = split_complex_nk(load_material_nk("Si", wavelength, material_dir))
    return tuple((n.to(device), k.to(device)) for n, k in [nk_sio2, nk_tio2, nk_si])


def make_model(arch, input_dim, d_min, d_max, device):
    """根据 arch 创建模型：mlp 是全连接网络，cnn 是一维卷积网络。"""
    d_min_pair = (d_min, d_min)
    d_max_pair = (d_max, d_max)
    if arch == "mlp":
        return MultiThicknessMLP(input_dim=input_dim, d_min=d_min_pair, d_max=d_max_pair).to(device)
    if arch == "cnn":
        return SpectrumCNN1D(input_dim=input_dim, d_min=d_min_pair, d_max=d_max_pair).to(device)
    raise ValueError(f"未知模型结构: {arch}")


def train_model(args, data_dir, model_path, arch, alpha, seed, d_min, d_max, max_train_samples=None, epochs=None):
    """训练一个 NN 或 PINN。

    alpha=None 表示普通 NN；alpha 为数字表示 PINN。
    arch='mlp' 使用全连接网络；arch='cnn' 使用 1D-CNN。
    """
    set_seed(seed)
    device = torch.device(args.device)
    epochs = args.epochs if epochs is None else epochs
    train_set = load_split(data_dir, "train", max_samples=max_train_samples, seed=seed)
    val_set = load_split(data_dir, "val")
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    wavelength = torch.from_numpy(np.load(Path(data_dir) / "wavelength.npy").astype(np.float32)).float().to(device)
    nk_sio2, nk_tio2, nk_si = load_material_profiles(args.material_dir, wavelength, device)
    input_dim = train_set.tensors[0].shape[1]
    model = make_model(arch, input_dim, d_min, d_max, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    d_min_tensor = torch.tensor([d_min, d_min], dtype=torch.float32, device=device).view(1, -1)
    d_max_tensor = torch.tensor([d_max, d_max], dtype=torch.float32, device=device).view(1, -1)
    is_pinn = alpha is not None
    best_val = float("inf")
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for _ in tqdm(range(epochs), desc=f"训练 {model_path.stem}"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            # 厚度监督项：L_thickness = MSE(d_pred_norm, d_true_norm)。
            loss = criterion(normalize_thickness(pred, d_min_tensor, d_max_tensor), normalize_thickness(y, d_min_tensor, d_max_tensor))
            if is_pinn:
                # 光谱物理项：L_spectrum = MSE(TMM(d_pred), R_input)。
                recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
                # alpha 控制光谱物理项在总损失中的占比。
                loss = loss + alpha * criterion(recon, x)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss = criterion(normalize_thickness(pred, d_min_tensor, d_max_tensor), normalize_thickness(y, d_min_tensor, d_max_tensor))
                if is_pinn:
                    recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)
    return model_path


def evaluate_model(args, data_dir, model_path, arch, d_min, d_max):
    """返回指标，同时返回预测值和真值，便于画散点图和误差直方图。"""
    device = torch.device(args.device)
    test = np.load(Path(data_dir) / "test.npz")
    spectra = test["spectra"].astype(np.float32)
    thickness = test["thickness"].astype(np.float32)
    loader = make_loader(spectra, thickness, args.batch_size)
    wavelength = torch.from_numpy(np.load(Path(data_dir) / "wavelength.npy").astype(np.float32)).float().to(device)
    nk_sio2, nk_tio2, nk_si = load_material_profiles(args.material_dir, wavelength, device)
    model = make_model(arch, spectra.shape[1], d_min, d_max, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            # 评估时对 NN 和 PINN 都计算 R_recon，便于比较物理一致性。
            recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
            preds.append(pred.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    # 双层膜每一列分别计算 MAE，再取平均得到 mae_mean_nm。
    mae_each = np.mean(np.abs(pred - true), axis=0)
    metrics = {
        "mae_sio2_nm": float(mae_each[0]),
        "mae_tio2_nm": float(mae_each[1]),
        "mae_mean_nm": float(np.mean(mae_each)),
        "spectrum_mse": float(torch.stack(spec_losses).mean().item()),
    }
    return metrics, pred, true


def plot_prediction_scatter(true, pred_nn, pred_pinn, output_path):
    """分别画 SiO2 和 TiO2 的预测厚度 vs 真实厚度散点图。"""
    layer_names = ["SiO2", "TiO2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for idx, ax in enumerate(axes):
        ax.scatter(true[:, idx], pred_nn[:, idx], s=10, alpha=0.35, label="NN")
        ax.scatter(true[:, idx], pred_pinn[:, idx], s=10, alpha=0.35, label="PINN")
        low = min(true[:, idx].min(), pred_nn[:, idx].min(), pred_pinn[:, idx].min())
        high = max(true[:, idx].max(), pred_nn[:, idx].max(), pred_pinn[:, idx].max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_xlabel(f"真实厚度 d_{layer_names[idx]} (nm)")
        ax.set_ylabel(f"预测厚度 d_{layer_names[idx]} (nm)")
        ax.set_title(f"{layer_names[idx]} 厚度预测散点图")
        ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_error_histogram(true, pred_nn, pred_pinn, output_path):
    """分别画两层膜的误差分布，观察误差是否集中在 0 附近。"""
    layer_names = ["SiO2", "TiO2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for idx, ax in enumerate(axes):
        err_nn = np.abs(pred_nn[:, idx] - true[:, idx])
        err_pinn = np.abs(pred_pinn[:, idx] - true[:, idx])
        ax.hist(err_nn, bins=40, alpha=0.6, label="NN")
        ax.hist(err_pinn, bins=40, alpha=0.6, label="PINN")
        ax.set_xlabel(f"|误差| d_{layer_names[idx]} (nm)")
        ax.set_ylabel("样本数")
        ax.set_title(f"{layer_names[idx]} 误差分布")
        ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sample_efficiency(rows, output_path):
    plt.figure(figsize=(7, 4))
    for model in ["NN", "PINN"]:
        sub = [row for row in rows if row["model"] == model]
        plt.errorbar(
            [row["train_samples"] for row in sub],
            [row["mae_mean_nm_mean"] for row in sub],
            yerr=[row["mae_mean_nm_std"] for row in sub],
            marker="o",
            capsize=4,
            label=model,
        )
    plt.xscale("log")
    plt.xlabel("训练样本数")
    plt.ylabel("平均 MAE (nm)")
    plt.title("双层膜少样本实验：均值和标准差")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_architecture_comparison(rows, output_path):
    labels = [f"{row['architecture'].upper()}-{row['method']}" for row in rows]
    values = [row["mae_mean_nm"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, values)
    plt.ylabel("平均 MAE (nm)")
    plt.title("MLP 与 1D-CNN 对比")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_range_comparison(rows, output_path):
    ranges = sorted({row["range_nm"] for row in rows})
    x = np.arange(len(ranges))
    width = 0.35
    nn_values = [next(row["mae_mean_nm"] for row in rows if row["range_nm"] == r and row["model"] == "NN") for r in ranges]
    pinn_values = [next(row["mae_mean_nm"] for row in rows if row["range_nm"] == r and row["model"] == "PINN") for r in ranges]
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, nn_values, width, label="NN")
    plt.bar(x + width / 2, pinn_values, width, label="PINN")
    plt.xticks(x, ranges)
    plt.xlabel("厚度范围 (nm)")
    plt.ylabel("平均 MAE (nm)")
    plt.title("不同厚度范围下的双层膜反演误差")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_base_prediction_analysis(args, results_dir, models_dir):
    """训练/加载 MLP-NN 和 MLP-PINN，并画散点图和误差分布图。"""
    ensure_dataset(args.data_dir, args, args.d_min, args.d_max, args.seed)
    nn_path = models_dir / "mlp_nn.pt"
    pinn_path = models_dir / f"mlp_pinn_alpha_{alpha_tag(args.alpha)}.pt"
    if args.retrain or not nn_path.exists():
        train_model(args, args.data_dir, nn_path, "mlp", None, args.seed, args.d_min, args.d_max)
    if args.retrain or not pinn_path.exists():
        train_model(args, args.data_dir, pinn_path, "mlp", args.alpha, args.seed + 1, args.d_min, args.d_max)

    nn_metrics, pred_nn, true = evaluate_model(args, args.data_dir, nn_path, "mlp", args.d_min, args.d_max)
    pinn_metrics, pred_pinn, _ = evaluate_model(args, args.data_dir, pinn_path, "mlp", args.d_min, args.d_max)
    write_csv(
        results_dir / "prediction_metrics.csv",
        [{"model": "NN", "architecture": "mlp", "alpha": "", **nn_metrics}, {"model": "PINN", "architecture": "mlp", "alpha": args.alpha, **pinn_metrics}],
        ["model", "architecture", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"],
    )
    plot_prediction_scatter(true, pred_nn, pred_pinn, results_dir / "prediction_scatter_nn_vs_pinn.png")
    plot_error_histogram(true, pred_nn, pred_pinn, results_dir / "error_histogram_nn_vs_pinn.png")
    return nn_path, pinn_path


def run_sample_efficiency(args, results_dir, models_dir):
    """少样本实验：每个样本数重复训练多次，输出均值和标准差。"""
    train_total = len(np.load(Path(args.data_dir) / "train.npz")["thickness"])
    raw_rows, summary_rows = [], []
    for train_samples in args.train_sizes:
        actual_samples = min(train_samples, train_total)
        for model_name, alpha in [("NN", None), ("PINN", args.alpha)]:
            repeat_rows = []
            for repeat in range(args.sample_repeats):
                path = models_dir / f"sample_{actual_samples}_{model_name.lower()}_repeat_{repeat}.pt"
                if args.retrain or not path.exists():
                    train_model(
                        args,
                        args.data_dir,
                        path,
                        "mlp",
                        alpha,
                        args.seed + train_samples + repeat,
                        args.d_min,
                        args.d_max,
                        max_train_samples=actual_samples,
                        epochs=args.sample_epochs,
                    )
                metrics, _, _ = evaluate_model(args, args.data_dir, path, "mlp", args.d_min, args.d_max)
                row = {"train_samples": actual_samples, "requested_train_samples": train_samples, "model": model_name, "repeat": repeat, "alpha": "" if alpha is None else alpha, **metrics}
                raw_rows.append(row)
                repeat_rows.append(row)
            summary_rows.append(
                {
                    "train_samples": actual_samples,
                    "requested_train_samples": train_samples,
                    "model": model_name,
                    "repeats": args.sample_repeats,
                    "alpha": "" if alpha is None else alpha,
                    "mae_sio2_nm_mean": mean_std([r["mae_sio2_nm"] for r in repeat_rows])[0],
                    "mae_sio2_nm_std": mean_std([r["mae_sio2_nm"] for r in repeat_rows])[1],
                    "mae_tio2_nm_mean": mean_std([r["mae_tio2_nm"] for r in repeat_rows])[0],
                    "mae_tio2_nm_std": mean_std([r["mae_tio2_nm"] for r in repeat_rows])[1],
                    "mae_mean_nm_mean": mean_std([r["mae_mean_nm"] for r in repeat_rows])[0],
                    "mae_mean_nm_std": mean_std([r["mae_mean_nm"] for r in repeat_rows])[1],
                    "spectrum_mse_mean": mean_std([r["spectrum_mse"] for r in repeat_rows])[0],
                    "spectrum_mse_std": mean_std([r["spectrum_mse"] for r in repeat_rows])[1],
                }
            )
    write_csv(results_dir / "sample_efficiency_raw.csv", raw_rows, ["train_samples", "requested_train_samples", "model", "repeat", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    write_csv(results_dir / "sample_efficiency_mean_std.csv", summary_rows, ["train_samples", "requested_train_samples", "model", "repeats", "alpha", "mae_sio2_nm_mean", "mae_sio2_nm_std", "mae_tio2_nm_mean", "mae_tio2_nm_std", "mae_mean_nm_mean", "mae_mean_nm_std", "spectrum_mse_mean", "spectrum_mse_std"])
    plot_sample_efficiency(summary_rows, results_dir / "sample_efficiency_mean_std.png")


def run_architecture_comparison(args, results_dir, models_dir, mlp_nn_path, mlp_pinn_path):
    """比较 MLP 和 1D-CNN。每种结构都训练 NN 和 PINN 两种模式。"""
    rows = []
    configs = [
        ("mlp", "NN", None, mlp_nn_path),
        ("mlp", "PINN", args.alpha, mlp_pinn_path),
        ("cnn", "NN", None, models_dir / "cnn_nn.pt"),
        ("cnn", "PINN", args.alpha, models_dir / f"cnn_pinn_alpha_{alpha_tag(args.alpha)}.pt"),
    ]
    for arch, method, alpha, path in configs:
        # MLP-NN 和 MLP-PINN 已经在基础预测分析中训练/加载过，这里直接复用。
        should_train = arch == "cnn" and (args.retrain or not path.exists())
        if should_train:
            train_model(args, args.data_dir, path, arch, alpha, args.seed + len(rows), args.d_min, args.d_max, epochs=args.arch_epochs)
        metrics, _, _ = evaluate_model(args, args.data_dir, path, arch, args.d_min, args.d_max)
        rows.append({"architecture": arch, "method": method, "alpha": "" if alpha is None else alpha, **metrics})
    write_csv(results_dir / "architecture_comparison.csv", rows, ["architecture", "method", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    plot_architecture_comparison(rows, results_dir / "architecture_comparison.png")


def run_thickness_range_experiment(args, results_dir, models_dir):
    """比较不同厚度范围下 NN 和 PINN 的 MAE。"""
    rows = []
    range_data_root = results_dir / "range_data"
    for d_min, d_max in args.thickness_ranges:
        tag = range_tag(d_min, d_max)
        data_dir = range_data_root / tag
        ensure_dataset(data_dir, args, d_min, d_max, args.seed + int(d_min) + int(d_max))
        for model_name, alpha in [("NN", None), ("PINN", args.alpha)]:
            path = models_dir / f"range_{tag}_{model_name.lower()}.pt"
            if args.retrain or not path.exists():
                train_model(args, data_dir, path, "mlp", alpha, args.seed + int(d_min) + int(d_max), d_min, d_max, epochs=args.range_epochs)
            metrics, _, _ = evaluate_model(args, data_dir, path, "mlp", d_min, d_max)
            rows.append({"range_nm": f"{d_min:g}-{d_max:g}", "d_min": d_min, "d_max": d_max, "model": model_name, "alpha": "" if alpha is None else alpha, **metrics})
    write_csv(results_dir / "thickness_range_metrics.csv", rows, ["range_nm", "d_min", "d_max", "model", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    plot_range_comparison(rows, results_dir / "thickness_range_comparison.png")


def main():
    parser = argparse.ArgumentParser(description="阶段 3 双层膜进一步分析。")
    parser.add_argument("--data-dir", type=str, default="data/bilayer")
    parser.add_argument("--results-dir", type=str, default="results/bilayer_analysis")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--sample-epochs", type=int, default=50)
    parser.add_argument("--arch-epochs", type=int, default=50)
    parser.add_argument("--range-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-sizes", type=parse_int_list, default=parse_int_list("100,500,1000,5000,10000"))
    parser.add_argument("--sample-repeats", type=int, default=3)
    parser.add_argument("--thickness-ranges", type=parse_range_list, default=parse_range_list("50:300,50:500,100:1000"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    models_dir = results_dir / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    mlp_nn_path, mlp_pinn_path = run_base_prediction_analysis(args, results_dir, models_dir)
    run_sample_efficiency(args, results_dir, models_dir)
    run_architecture_comparison(args, results_dir, models_dir, mlp_nn_path, mlp_pinn_path)
    run_thickness_range_experiment(args, results_dir, models_dir)

    print("阶段 3 双层膜分析完成")
    print(f"结果目录: {results_dir}")


if __name__ == "__main__":
    main()
