"""阶段 2 增强实验。

改进点：
1. 厚度损失使用归一化后的 MSE，而不是直接用 nm 单位计算。
2. alpha sweep 每个 alpha 重复训练多次，输出均值和标准差。
3. 增加噪声鲁棒性、少样本和光谱残差图。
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

from dataset import add_gaussian_noise, generate_dataset
from model import ThicknessMLP
from tmm import single_layer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def alpha_tag(alpha):
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_thickness(thickness, d_min=50.0, d_max=500.0):
    """把 nm 厚度归一化到 [0, 1]，只用于训练损失。"""
    return (thickness - d_min) / (d_max - d_min)


def ensure_dataset(data_dir, num_samples, num_points, seed):
    data_dir = Path(data_dir)
    required = ["train.npz", "val.npz", "test.npz", "wavelength.npy"]
    if all((data_dir / name).exists() for name in required):
        return
    generate_dataset(data_dir, num_samples=num_samples, num_points=num_points, seed=seed)


def load_split(data_dir, split, max_samples=None, seed=42):
    data = np.load(Path(data_dir) / f"{split}.npz")
    spectra = data["spectra"].astype(np.float32)
    thickness = data["thickness"].astype(np.float32)

    if max_samples is not None and max_samples < len(thickness):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(thickness), size=max_samples, replace=False)
        spectra = spectra[idx]
        thickness = thickness[idx]

    x = torch.from_numpy(spectra).float()
    y = torch.from_numpy(thickness).float()
    return TensorDataset(x, y)


def make_loader(spectra, thickness, batch_size):
    x = torch.from_numpy(spectra.astype(np.float32)).float()
    y = torch.from_numpy(thickness.astype(np.float32)).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_single_model(
    data_dir,
    model_path,
    alpha,
    epochs,
    batch_size,
    lr,
    device,
    seed,
    max_train_samples=None,
):
    """训练一个 NN 或 PINN。

    alpha=None 表示普通 NN；alpha 为数字表示 PINN。
    """
    set_seed(seed)
    train_set = load_split(data_dir, "train", max_samples=max_train_samples, seed=seed)
    val_set = load_split(data_dir, "val")
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    input_dim = train_set.tensors[0].shape[1]
    wavelength = torch.from_numpy(np.load(Path(data_dir) / "wavelength.npy")).float().to(device)
    model = ThicknessMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    is_pinn = alpha is not None
    best_val = float("inf")

    for _ in tqdm(range(epochs), desc=f"训练 {model_path.stem}"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(normalize_thickness(pred), normalize_thickness(y))
            if is_pinn:
                recon = single_layer_reflectance(wavelength, pred)
                loss = loss + alpha * criterion(recon, x)
            loss.backward()
            optimizer.step()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss = criterion(normalize_thickness(pred), normalize_thickness(y))
                if is_pinn:
                    recon = single_layer_reflectance(wavelength, pred)
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_total += val_loss.item() * x.size(0)
        val_total /= len(val_loader.dataset)
        if val_total < best_val:
            best_val = val_total
            torch.save(model.state_dict(), model_path)

    return model_path


def load_model(path, input_dim, device):
    model = ThicknessMLP(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def evaluate_model(model, loader, wavelength, device):
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            recon = single_layer_reflectance(wavelength, pred)
            preds.append(pred.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())

    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    mae = float(np.mean(np.abs(pred - true)))
    rel = float(np.mean(np.abs(pred - true) / true) * 100.0)
    spec_mse = float(torch.stack(spec_losses).mean().item())
    return pred, true, mae, rel, spec_mse


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def run_alpha_sweep(args, data_dir, results_dir, models_dir, device, test_loader, wavelength, input_dim):
    raw_rows = []
    summary_rows = []
    best = {"alpha": None, "mae": float("inf"), "model_path": None}

    for alpha in args.alphas:
        repeat_metrics = []
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            model_path = models_dir / f"alpha_{alpha_tag(alpha)}_repeat_{repeat}.pt"
            if args.retrain or not model_path.exists():
                train_single_model(
                    data_dir=data_dir,
                    model_path=model_path,
                    alpha=alpha,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                    seed=seed,
                )
            model = load_model(model_path, input_dim, device)
            _, _, mae, rel, spec_mse = evaluate_model(model, test_loader, wavelength, device)
            row = {
                "alpha": alpha,
                "repeat": repeat,
                "mae_nm": mae,
                "relative_error_percent": rel,
                "spectrum_mse": spec_mse,
                "model_path": str(model_path),
            }
            raw_rows.append(row)
            repeat_metrics.append(row)
            if mae < best["mae"]:
                best = {"alpha": alpha, "mae": mae, "model_path": model_path}

        mae_mean, mae_std = mean_std([row["mae_nm"] for row in repeat_metrics])
        rel_mean, rel_std = mean_std([row["relative_error_percent"] for row in repeat_metrics])
        spec_mean, spec_std = mean_std([row["spectrum_mse"] for row in repeat_metrics])
        summary_rows.append(
            {
                "alpha": alpha,
                "repeats": args.repeats,
                "mae_mean_nm": mae_mean,
                "mae_std_nm": mae_std,
                "relative_error_mean_percent": rel_mean,
                "relative_error_std_percent": rel_std,
                "spectrum_mse_mean": spec_mean,
                "spectrum_mse_std": spec_std,
            }
        )

    write_csv(
        results_dir / "alpha_sweep_raw.csv",
        raw_rows,
        ["alpha", "repeat", "mae_nm", "relative_error_percent", "spectrum_mse", "model_path"],
    )
    write_csv(
        results_dir / "alpha_sweep_mean_std.csv",
        summary_rows,
        [
            "alpha",
            "repeats",
            "mae_mean_nm",
            "mae_std_nm",
            "relative_error_mean_percent",
            "relative_error_std_percent",
            "spectrum_mse_mean",
            "spectrum_mse_std",
        ],
    )
    plot_alpha_sweep(summary_rows, results_dir / "alpha_sweep_mean_std.png")
    return best, summary_rows


def plot_alpha_sweep(rows, output_path):
    alphas = [row["alpha"] for row in rows]
    mae = [row["mae_mean_nm"] for row in rows]
    mae_err = [row["mae_std_nm"] for row in rows]
    spec = [row["spectrum_mse_mean"] for row in rows]
    spec_err = [row["spectrum_mse_std"] for row in rows]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    mae_line = ax1.errorbar(alphas, mae, yerr=mae_err, marker="o", capsize=4, label="MAE")
    ax1.set_xscale("symlog", linthresh=1e-6)
    ax1.set_xlabel("alpha")
    ax1.set_ylabel("厚度 MAE (nm)")

    ax2 = ax1.twinx()
    spec_line = ax2.errorbar(alphas, spec, yerr=spec_err, marker="s", capsize=4, color="tab:orange", label="光谱 MSE")
    ax2.set_ylabel("光谱重构 MSE")

    ax1.legend([mae_line, spec_line], ["MAE", "光谱 MSE"], loc="best")
    plt.title("alpha sweep 均值与标准差")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def train_nn_baseline(args, data_dir, models_dir, device):
    model_path = models_dir / "nn_baseline.pt"
    if args.retrain or not model_path.exists():
        train_single_model(
            data_dir=data_dir,
            model_path=model_path,
            alpha=None,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            seed=args.seed,
        )
    return model_path


def run_noise_experiment(args, results_dir, nn_model, pinn_model, spectra, thickness, wavelength, device, input_dim):
    rows = []
    for noise in args.noise_levels:
        noisy = spectra if noise == 0 else add_gaussian_noise(spectra, noise_level=noise, seed=args.seed + 99)
        loader = make_loader(noisy, thickness, args.batch_size)
        for label, model_path in [("NN", nn_model), ("PINN", pinn_model)]:
            model = load_model(model_path, input_dim, device)
            _, _, mae, rel, spec_mse = evaluate_model(model, loader, wavelength, device)
            rows.append(
                {
                    "noise_level": noise,
                    "model": label,
                    "mae_nm": mae,
                    "relative_error_percent": rel,
                    "spectrum_mse": spec_mse,
                }
            )
    write_csv(
        results_dir / "noise_robustness.csv",
        rows,
        ["noise_level", "model", "mae_nm", "relative_error_percent", "spectrum_mse"],
    )
    plot_noise(rows, results_dir / "noise_robustness.png")


def plot_noise(rows, output_path):
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        sub = [row for row in rows if row["model"] == model]
        plt.plot([row["noise_level"] * 100 for row in sub], [row["mae_nm"] for row in sub], marker="o", label=model)
    plt.xlabel("高斯噪声水平 (%)")
    plt.ylabel("厚度 MAE (nm)")
    plt.title("噪声鲁棒性实验")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_sample_efficiency(args, data_dir, results_dir, models_dir, best_alpha, test_loader, wavelength, device, input_dim):
    rows = []
    for n_train in args.train_sizes:
        for repeat in range(args.sample_repeats):
            seed = args.seed + 1000 + repeat
            for label, alpha in [("NN", None), ("PINN", best_alpha)]:
                model_path = models_dir / f"sample_{n_train}_{label.lower()}_repeat_{repeat}.pt"
                if args.retrain or not model_path.exists():
                    train_single_model(
                        data_dir=data_dir,
                        model_path=model_path,
                        alpha=alpha,
                        epochs=args.sample_epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        device=device,
                        seed=seed,
                        max_train_samples=n_train,
                    )
                model = load_model(model_path, input_dim, device)
                _, _, mae, rel, spec_mse = evaluate_model(model, test_loader, wavelength, device)
                rows.append(
                    {
                        "train_samples": n_train,
                        "repeat": repeat,
                        "model": label,
                        "alpha": "" if alpha is None else alpha,
                        "mae_nm": mae,
                        "relative_error_percent": rel,
                        "spectrum_mse": spec_mse,
                    }
                )

    write_csv(
        results_dir / "sample_efficiency.csv",
        rows,
        ["train_samples", "repeat", "model", "alpha", "mae_nm", "relative_error_percent", "spectrum_mse"],
    )
    plot_sample_efficiency(rows, results_dir / "sample_efficiency.png")


def plot_sample_efficiency(rows, output_path):
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        xs, ys, yerr = [], [], []
        for n_train in sorted({row["train_samples"] for row in rows}):
            values = [row["mae_nm"] for row in rows if row["model"] == model and row["train_samples"] == n_train]
            mean, std = mean_std(values)
            xs.append(n_train)
            ys.append(mean)
            yerr.append(std)
        plt.errorbar(xs, ys, yerr=yerr, marker="o", capsize=4, label=model)
    plt.xscale("log")
    plt.xlabel("训练样本数")
    plt.ylabel("测试集 MAE (nm)")
    plt.title("少样本实验")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reconstruction_with_residual(args, results_dir, nn_model_path, pinn_model_path, spectra, wavelength, device, input_dim):
    rng = np.random.default_rng(args.seed)
    sample_id = int(rng.integers(0, len(spectra)))
    x = torch.from_numpy(spectra[sample_id : sample_id + 1]).float().to(device)

    recon_map = {}
    for label, path in [("NN", nn_model_path), ("PINN", pinn_model_path)]:
        model = load_model(path, input_dim, device)
        with torch.no_grad():
            pred = model(x)
            recon = single_layer_reflectance(wavelength, pred).cpu().numpy()[0]
        recon_map[label] = recon

    wavelength_np = wavelength.cpu().numpy()
    input_spec = spectra[sample_id]
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(wavelength_np, input_spec, label="R_input", linewidth=2)
    axes[0].plot(wavelength_np, recon_map["NN"], "--", label="R_recon_NN")
    axes[0].plot(wavelength_np, recon_map["PINN"], "--", label="R_recon_PINN")
    axes[0].set_ylabel("反射率")
    axes[0].legend()
    axes[0].set_title("光谱重构与残差")

    axes[1].plot(wavelength_np, recon_map["NN"] - input_spec, label="residual_NN")
    axes[1].plot(wavelength_np, recon_map["PINN"] - input_spec, label="residual_PINN")
    axes[1].axhline(0, color="k", linewidth=1)
    axes[1].set_xlabel("波长 (nm)")
    axes[1].set_ylabel("重构残差")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(results_dir / "reconstruction_with_residual.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="运行阶段 2 增强实验。")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results/stage2/advanced")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--sample-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sample-repeats", type=int, default=1)
    parser.add_argument("--alphas", type=parse_float_list, default=parse_float_list("0,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1"))
    parser.add_argument("--noise-levels", type=parse_float_list, default=parse_float_list("0,0.01,0.03,0.05,0.10"))
    parser.add_argument("--train-sizes", type=parse_int_list, default=parse_int_list("100,500,1000,5000,10000"))
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    models_dir = results_dir / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ensure_dataset(data_dir, args.num_samples, args.num_points, args.seed)
    test = np.load(data_dir / "test.npz")
    spectra = test["spectra"].astype(np.float32)
    thickness = test["thickness"].astype(np.float32)
    test_loader = make_loader(spectra, thickness, args.batch_size)
    wavelength = torch.from_numpy(np.load(data_dir / "wavelength.npy").astype(np.float32)).float().to(device)
    input_dim = spectra.shape[1]

    nn_model_path = train_nn_baseline(args, data_dir, models_dir, device)
    best, _ = run_alpha_sweep(args, data_dir, results_dir, models_dir, device, test_loader, wavelength, input_dim)
    best_alpha = best["alpha"]
    best_pinn_path = best["model_path"]

    run_noise_experiment(args, results_dir, nn_model_path, best_pinn_path, spectra, thickness, wavelength, device, input_dim)
    run_sample_efficiency(args, data_dir, results_dir, models_dir, best_alpha, test_loader, wavelength, device, input_dim)
    plot_reconstruction_with_residual(args, results_dir, nn_model_path, best_pinn_path, spectra, wavelength, device, input_dim)

    print("阶段 2 增强实验完成")
    print(f"最佳 alpha: {best_alpha}")
    print(f"结果目录: {results_dir}")


if __name__ == "__main__":
    main()
