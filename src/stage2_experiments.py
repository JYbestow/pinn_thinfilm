"""阶段 2：单层膜 Air / SiO2 / Si 的完整实验验证。

这个脚本把阶段 2 的几个实验集中到一个入口：
1. 画不同厚度下的 TMM 反射率光谱
2. 训练并比较普通 NN 和 PINN
3. 扫描 alpha 权重
4. 测试 1%、3%、5% 噪声鲁棒性
5. 保存厚度散点图、光谱重构图、CSV 表格
"""

import argparse
import csv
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
from tmm import default_wavelength, single_layer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def alpha_tag(alpha):
    """把 alpha 数值转换成适合文件名使用的字符串。"""
    return f"{alpha:g}".replace(".", "p")


def ensure_dataset(data_dir, num_samples, num_points, seed):
    """如果数据集不存在，就自动生成一份。"""
    data_dir = Path(data_dir)
    required = ["train.npz", "val.npz", "test.npz", "wavelength.npy"]
    if all((data_dir / name).exists() for name in required):
        return
    generate_dataset(
        output_dir=data_dir,
        num_samples=num_samples,
        num_points=num_points,
        seed=seed,
    )


def load_split(data_dir, split):
    """读取 train/val/test 数据。"""
    data = np.load(Path(data_dir) / f"{split}.npz")
    x = torch.from_numpy(data["spectra"]).float()
    y = torch.from_numpy(data["thickness"]).float()
    return TensorDataset(x, y)


def make_loader(spectra, thickness, batch_size):
    """把 numpy 数据包装为 DataLoader。"""
    x = torch.from_numpy(spectra).float()
    y = torch.from_numpy(thickness).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def write_csv(path, rows, fieldnames):
    """保存实验表格。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_tmm_spectra(wavelength, thickness_values, output_path, device):
    """画不同膜厚下的 TMM 正向反射率光谱。"""
    thickness = torch.tensor(thickness_values, dtype=torch.float32, device=device).view(-1, 1)
    with torch.no_grad():
        spectra = single_layer_reflectance(wavelength.to(device), thickness).cpu().numpy()

    plt.figure(figsize=(7, 4))
    for d, r in zip(thickness_values, spectra):
        plt.plot(wavelength.cpu().numpy(), r, label=f"{d:g} nm")
    plt.xlabel("波长 (nm)")
    plt.ylabel("反射率")
    plt.title("不同 SiO2 厚度下的 TMM 反射率光谱")
    plt.legend(title="膜厚")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_loss(history, output_path, title):
    """保存训练损失曲线。"""
    plt.figure(figsize=(6, 4))
    for key, values in history.items():
        plt.plot(values, label=key)
    plt.xlabel("训练轮数 Epoch")
    plt.ylabel("损失值（厚度项已归一化）")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def normalize_thickness(thickness, d_min=50.0, d_max=500.0):
    """把 nm 单位厚度归一化到 [0, 1]，用于训练损失。"""
    return (thickness - d_min) / (d_max - d_min)


def train_model(data_dir, results_dir, model_name, alpha, epochs, batch_size, lr, device):
    """训练一个模型。

    alpha=None 表示普通 NN，只使用厚度损失。
    alpha 为数字时表示 PINN，使用厚度损失 + alpha * 光谱损失。
    """
    train_loader = DataLoader(load_split(data_dir, "train"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(load_split(data_dir, "val"), batch_size=batch_size)
    input_dim = train_loader.dataset.tensors[0].shape[1]
    wavelength = torch.from_numpy(np.load(Path(data_dir) / "wavelength.npy")).float().to(device)

    model = ThicknessMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    is_pinn = alpha is not None

    history = {"train_total": [], "val_total": []}
    if is_pinn:
        history["train_thickness"] = []
        history["train_spectrum"] = []

    best_val = float("inf")
    model_path = Path(results_dir) / f"{model_name}.pt"
    desc = f"训练 {model_name}"

    for _ in tqdm(range(epochs), desc=desc):
        model.train()
        sums = {"total": 0.0, "thickness": 0.0, "spectrum": 0.0}

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss_thick = criterion(normalize_thickness(pred), normalize_thickness(y))

            if is_pinn:
                recon = single_layer_reflectance(wavelength, pred)
                loss_spec = criterion(recon, x)
                loss = loss_thick + alpha * loss_spec
            else:
                loss_spec = torch.zeros((), device=device)
                loss = loss_thick

            loss.backward()
            optimizer.step()

            sums["total"] += loss.item() * x.size(0)
            sums["thickness"] += loss_thick.item() * x.size(0)
            sums["spectrum"] += loss_spec.item() * x.size(0)

        n_train = len(train_loader.dataset)
        history["train_total"].append(sums["total"] / n_train)
        if is_pinn:
            history["train_thickness"].append(sums["thickness"] / n_train)
            history["train_spectrum"].append(sums["spectrum"] / n_train)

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
        history["val_total"].append(val_total)

        if val_total < best_val:
            best_val = val_total
            torch.save(model.state_dict(), model_path)

    plot_loss(history, Path(results_dir) / f"{model_name}_loss.png", model_name)
    return model_path


def load_model(path, input_dim, device):
    """加载训练好的模型。"""
    model = ThicknessMLP(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def evaluate_model(model, loader, wavelength, device):
    """计算厚度 MAE、相对误差和光谱重构 MSE。"""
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


def plot_scatter(true, predictions, output_path):
    """保存多个模型的厚度预测散点图。"""
    plt.figure(figsize=(5, 5))
    for label, pred in predictions.items():
        plt.scatter(true, pred, s=8, alpha=0.45, label=label)
    lims = [float(true.min()), float(true.max())]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel("真实膜厚 (nm)")
    plt.ylabel("预测膜厚 (nm)")
    plt.title("厚度预测散点图")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reconstruction(wavelength_np, spectrum, recon_map, output_path):
    """保存输入光谱和重构光谱对比图。"""
    plt.figure(figsize=(7, 4))
    plt.plot(wavelength_np, spectrum, label="输入光谱", linewidth=2)
    for label, recon in recon_map.items():
        plt.plot(wavelength_np, recon, "--", label=label)
    plt.xlabel("波长 (nm)")
    plt.ylabel("反射率")
    plt.title("输入光谱与重构光谱对比")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_alpha_metrics(rows, output_path):
    """保存 alpha 权重实验趋势图。"""
    alphas = [row["alpha"] for row in rows]
    mae = [row["mae_nm"] for row in rows]
    spec = [row["spectrum_mse"] for row in rows]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(alphas, mae, marker="o", label="厚度 MAE")
    ax1.set_xscale("symlog", linthresh=0.01)
    ax1.set_xlabel("alpha")
    ax1.set_ylabel("厚度 MAE (nm)")

    ax2 = ax1.twinx()
    ax2.plot(alphas, spec, marker="s", color="tab:orange", label="光谱 MSE")
    ax2.set_ylabel("光谱重构 MSE")

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")
    plt.title("alpha 权重实验")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_stage2(args):
    """运行阶段 2 实验。"""
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ensure_dataset(data_dir, args.num_samples, args.num_points, args.seed)
    wavelength_np = np.load(data_dir / "wavelength.npy").astype(np.float32)
    wavelength = torch.from_numpy(wavelength_np).float().to(device)

    plot_tmm_spectra(
        wavelength=torch.from_numpy(wavelength_np).float(),
        thickness_values=args.thicknesses,
        output_path=results_dir / "stage2_tmm_spectra.png",
        device=device,
    )

    test = np.load(data_dir / "test.npz")
    spectra = test["spectra"].astype(np.float32)
    thickness = test["thickness"].astype(np.float32)
    test_loader = make_loader(spectra, thickness, args.batch_size)
    input_dim = spectra.shape[1]

    model_paths = {}
    nn_path = results_dir / "stage2_nn.pt"
    if args.retrain or not nn_path.exists():
        train_model(data_dir, results_dir, "stage2_nn", None, args.epochs, args.batch_size, args.lr, device)
    model_paths["NN"] = nn_path

    for alpha in args.alphas:
        tag = alpha_tag(alpha)
        name = f"stage2_pinn_alpha_{tag}"
        path = results_dir / f"{name}.pt"
        if args.retrain or not path.exists():
            train_model(data_dir, results_dir, name, alpha, args.epochs, args.batch_size, args.lr, device)
        model_paths[f"PINN_alpha_{alpha:g}"] = path

    clean_rows = []
    predictions_for_scatter = {}
    recon_for_plot = {}
    sample_id = args.sample_id
    x0 = torch.from_numpy(spectra[sample_id : sample_id + 1]).float().to(device)

    for model_label, path in model_paths.items():
        model = load_model(path, input_dim, device)
        pred, true, mae, rel, spec_mse = evaluate_model(model, test_loader, wavelength, device)
        clean_rows.append(
            {
                "model": model_label,
                "mae_nm": mae,
                "relative_error_percent": rel,
                "spectrum_mse": spec_mse,
            }
        )
        if model_label in ["NN", "PINN_alpha_1"]:
            predictions_for_scatter[model_label] = pred.ravel()
            with torch.no_grad():
                d_pred = model(x0)
                recon = single_layer_reflectance(wavelength, d_pred).cpu().numpy()[0]
            recon_for_plot[model_label] = recon

    write_csv(
        results_dir / "stage2_clean_metrics.csv",
        clean_rows,
        ["model", "mae_nm", "relative_error_percent", "spectrum_mse"],
    )

    alpha_rows = []
    for row in clean_rows:
        if row["model"].startswith("PINN_alpha_"):
            alpha_rows.append(
                {
                    "alpha": float(row["model"].replace("PINN_alpha_", "")),
                    "mae_nm": row["mae_nm"],
                    "relative_error_percent": row["relative_error_percent"],
                    "spectrum_mse": row["spectrum_mse"],
                }
            )
    alpha_rows.sort(key=lambda item: item["alpha"])
    write_csv(
        results_dir / "stage2_alpha_metrics.csv",
        alpha_rows,
        ["alpha", "mae_nm", "relative_error_percent", "spectrum_mse"],
    )
    plot_alpha_metrics(alpha_rows, results_dir / "stage2_alpha_metrics.png")

    if "NN" in predictions_for_scatter and "PINN_alpha_1" in predictions_for_scatter:
        plot_scatter(
            true.ravel(),
            predictions_for_scatter,
            results_dir / "stage2_thickness_scatter_nn_vs_pinn.png",
        )
        plot_reconstruction(
            wavelength_np,
            spectra[sample_id],
            recon_for_plot,
            results_dir / "stage2_spectrum_reconstruction_nn_vs_pinn.png",
        )

    noise_rows = []
    for noise in args.noise_levels:
        noisy = add_gaussian_noise(spectra, noise_level=noise, seed=args.seed + 100)
        noisy_loader = make_loader(noisy.astype(np.float32), thickness, args.batch_size)
        for model_label in ["NN", "PINN_alpha_1"]:
            if model_label not in model_paths:
                continue
            model = load_model(model_paths[model_label], input_dim, device)
            _, _, mae, rel, spec_mse = evaluate_model(model, noisy_loader, wavelength, device)
            noise_rows.append(
                {
                    "noise_level": noise,
                    "model": model_label,
                    "mae_nm": mae,
                    "relative_error_percent": rel,
                    "spectrum_mse": spec_mse,
                }
            )

    write_csv(
        results_dir / "stage2_noise_metrics.csv",
        noise_rows,
        ["noise_level", "model", "mae_nm", "relative_error_percent", "spectrum_mse"],
    )

    print("阶段 2 实验完成，结果已保存到:", results_dir)
    print("主要表格:")
    print(" - stage2_clean_metrics.csv")
    print(" - stage2_alpha_metrics.csv")
    print(" - stage2_noise_metrics.csv")
    print("主要图片:")
    print(" - stage2_tmm_spectra.png")
    print(" - stage2_alpha_metrics.png")
    print(" - stage2_thickness_scatter_nn_vs_pinn.png")
    print(" - stage2_spectrum_reconstruction_nn_vs_pinn.png")


def parse_float_list(value):
    """解析逗号分隔的浮点数列表。"""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="运行阶段 2：单层膜完整实验验证。")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results/stage2")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alphas", type=parse_float_list, default=parse_float_list("0,0.01,0.1,1,10"))
    parser.add_argument("--noise-levels", type=parse_float_list, default=parse_float_list("0.01,0.03,0.05"))
    parser.add_argument("--thicknesses", type=parse_float_list, default=parse_float_list("50,100,200,300,400,500"))
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--retrain", action="store_true", help="即使模型已存在，也重新训练。")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_stage2(args)


if __name__ == "__main__":
    main()
