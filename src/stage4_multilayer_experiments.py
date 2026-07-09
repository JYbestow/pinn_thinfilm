"""阶段 4：固定周期多层膜 Air / (SiO2 / TiO2)^N / Si 实验。

物理假设保持为：垂直入射、s 波、光滑界面、相干 TMM。

第一步推荐运行 --num-periods 2，对应 4 层膜：
Air / SiO2 / TiO2 / SiO2 / TiO2 / Si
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from dataset import add_gaussian_noise
from materials import default_material_dir, load_material_nk
from model import MultiThicknessMLP
from tmm import default_wavelength
from tmm_multilayer import coherent_multilayer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_int_list(value):
    """把命令行中的 '1,2,5,10' 转成整数列表。"""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    """把命令行中的 '0,0.01,0.03' 转成浮点数列表。"""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def alpha_tag(alpha):
    """把 alpha 转成适合放进文件名的字符串。"""
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    """固定随机种子，减少重复运行时的随机波动。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows, fieldnames):
    """保存 csv 表格，utf-8-sig 便于用 Excel 打开中文。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_layer_materials(num_periods):
    """构造固定周期膜层序列。

    num_periods=2 时返回：
    ["SiO2", "TiO2", "SiO2", "TiO2"]
    """
    if num_periods < 1:
        raise ValueError("--num-periods 必须大于等于 1。")
    return ["SiO2", "TiO2"] * num_periods


def layer_names(layer_materials):
    """给每一层生成带序号的名称，便于画图和 csv 表头。"""
    return [f"{material}_{idx + 1}" for idx, material in enumerate(layer_materials)]


def material_to_table_name(material):
    """TiO2 默认使用 rutile 数据文件，其余材料名直接使用。"""
    return "TiO2-Rutile" if material == "TiO2" else material


def load_n_list(layer_materials, wavelength, material_dir, device):
    """读取 Air / 多层薄膜 / Si 的复折射率列表，供通用 TMM 使用。"""
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    n_list = [load_material_nk("Air", wavelength, material_dir).to(device)]
    for material in layer_materials:
        n_list.append(load_material_nk(material_to_table_name(material), wavelength, material_dir).to(device))
    n_list.append(load_material_nk("Si", wavelength, material_dir).to(device))
    return n_list


def simulate_spectra(wavelength, thickness, n_list, batch_size, device):
    """分批调用 TMM 生成光谱，避免样本多、层数多时一次占用太多显存。"""
    spectra_batches = []
    with torch.no_grad():
        for start in range(0, len(thickness), batch_size):
            batch = torch.from_numpy(thickness[start : start + batch_size]).float().to(device)
            spectra = coherent_multilayer_reflectance(wavelength, batch, n_list)
            spectra_batches.append(spectra.cpu().numpy().astype(np.float32))
    return np.concatenate(spectra_batches, axis=0)


def generate_dataset(args, num_periods):
    """随机生成多层膜厚度，并用 TMM 生成仿真反射率光谱。"""
    set_seed(args.seed + num_periods)
    device = torch.device(args.device)
    layer_materials = build_layer_materials(num_periods)
    num_layers = len(layer_materials)
    wavelength = default_wavelength(num_points=args.num_points).to(device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)

    rng = np.random.default_rng(args.seed + num_periods)
    thickness = rng.uniform(args.d_min, args.d_max, size=(args.num_samples, num_layers)).astype(np.float32)
    spectra = simulate_spectra(wavelength, thickness, n_list, args.sim_batch_size, device)

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (spectra[train_idx], thickness[train_idx]),
        "val": (spectra[val_idx], thickness[val_idx]),
        "test": (spectra[test_idx], thickness[test_idx]),
    }


def make_loader(spectra, thickness, batch_size, shuffle=False, seed=42):
    """把 numpy 光谱和厚度包装成 DataLoader。"""
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def normalize_thickness(thickness, d_min, d_max):
    """把 nm 厚度归一化到 [0, 1] 后计算 MSE。"""
    return (thickness - d_min) / (d_max - d_min)


def make_model(input_dim, num_layers, d_min, d_max, device):
    """创建输出维度等于膜层数的 MLP。"""
    return MultiThicknessMLP(
        input_dim=input_dim,
        d_min=tuple([d_min] * num_layers),
        d_max=tuple([d_max] * num_layers),
    ).to(device)


def train_model(args, data, model_path, alpha, seed):
    """训练 NN 或 PINN，并返回实际训练耗时。

    alpha=None 表示普通 NN；alpha 为数字时表示 PINN。
    """
    set_seed(seed)
    device = torch.device(args.device)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    spectra_train, thickness_train = data["train"]
    spectra_val, thickness_val = data["val"]
    num_layers = thickness_train.shape[1]
    input_dim = spectra_train.shape[1]
    model = make_model(input_dim, num_layers, args.d_min, args.d_max, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    d_min = torch.full((1, num_layers), args.d_min, dtype=torch.float32, device=device)
    d_max = torch.full((1, num_layers), args.d_max, dtype=torch.float32, device=device)
    train_loader = make_loader(spectra_train, thickness_train, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(spectra_val, thickness_val, args.batch_size)
    is_pinn = alpha is not None
    best_val = float("inf")

    start_time = time.perf_counter()
    for _ in tqdm(range(args.epochs), desc=f"训练 {model_path.stem}"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
            if is_pinn:
                recon = coherent_multilayer_reflectance(data["wavelength"], pred, data["n_list"])
                loss = loss + alpha * criterion(recon, x)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
                if is_pinn:
                    recon = coherent_multilayer_reflectance(data["wavelength"], pred, data["n_list"])
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)
    return time.perf_counter() - start_time


def load_model(args, model_path, input_dim, num_layers):
    """按当前膜层数创建模型并加载权重。"""
    device = torch.device(args.device)
    model = make_model(input_dim, num_layers, args.d_min, args.d_max, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_model(args, data, model_path, spectra=None, thickness=None):
    """计算每层 MAE、平均 MAE、最大 MAE 和光谱重构 MSE。"""
    device = torch.device(args.device)
    if spectra is None or thickness is None:
        spectra, thickness = data["test"]
    loader = make_loader(spectra.astype(np.float32), thickness.astype(np.float32), args.batch_size)
    input_dim = spectra.shape[1]
    num_layers = thickness.shape[1]
    model = load_model(args, model_path, input_dim, num_layers)
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            recon = coherent_multilayer_reflectance(data["wavelength"], pred, data["n_list"])
            preds.append(pred.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    mae_each = np.mean(np.abs(pred - true), axis=0)
    return {
        "mae_each_nm": mae_each,
        "mae_mean_nm": float(np.mean(mae_each)),
        "mae_max_nm": float(np.max(mae_each)),
        "spectrum_mse": float(torch.stack(spec_losses).mean().item()),
        "pred": pred,
        "true": true,
    }


def metric_row(model_name, alpha, metrics, names, num_periods, train_time_s):
    """把评估结果整理成一行 csv。"""
    row = {
        "num_periods": num_periods,
        "num_layers": len(names),
        "model": model_name,
        "alpha": "" if alpha is None else alpha,
        "mae_mean_nm": metrics["mae_mean_nm"],
        "mae_max_nm": metrics["mae_max_nm"],
        "spectrum_mse": metrics["spectrum_mse"],
        "train_time_s": train_time_s,
    }
    for idx, value in enumerate(metrics["mae_each_nm"]):
        row[f"mae_layer_{idx + 1}_{names[idx]}_nm"] = float(value)
    return row


def per_period_fieldnames(names):
    """生成 nn_vs_pinn.csv 的动态表头。"""
    base = ["num_periods", "num_layers", "model", "alpha", "mae_mean_nm", "mae_max_nm", "spectrum_mse", "train_time_s"]
    return base + [f"mae_layer_{idx + 1}_{name}_nm" for idx, name in enumerate(names)]


def plot_per_layer_mae(names, nn_metrics, pinn_metrics, output_path):
    """画每一层的 MAE 柱状图。"""
    x = np.arange(len(names))
    width = 0.38
    plt.figure(figsize=(max(8, len(names) * 0.55), 4))
    plt.bar(x - width / 2, nn_metrics["mae_each_nm"], width, label="NN")
    plt.bar(x + width / 2, pinn_metrics["mae_each_nm"], width, label="PINN")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("MAE (nm)")
    plt.title("每层厚度预测误差")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_scatter(names, nn_metrics, pinn_metrics, output_path):
    """画每层预测厚度 vs 真实厚度散点图。"""
    num_layers = len(names)
    cols = min(4, num_layers)
    rows = int(np.ceil(num_layers / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    true = nn_metrics["true"]
    pred_nn = nn_metrics["pred"]
    pred_pinn = pinn_metrics["pred"]
    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx >= num_layers:
            ax.axis("off")
            continue
        ax.scatter(true[:, idx], pred_nn[:, idx], s=8, alpha=0.35, label="NN")
        ax.scatter(true[:, idx], pred_pinn[:, idx], s=8, alpha=0.35, label="PINN")
        low = min(true[:, idx].min(), pred_nn[:, idx].min(), pred_pinn[:, idx].min())
        high = max(true[:, idx].max(), pred_nn[:, idx].max(), pred_pinn[:, idx].max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_title(names[idx])
        ax.set_xlabel("真实厚度 (nm)")
        ax.set_ylabel("预测厚度 (nm)")
        if idx == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reconstruction_residual(args, data, nn_path, pinn_path, output_path):
    """随机选一个测试样本，画输入光谱、重构光谱和残差。"""
    device = torch.device(args.device)
    spectra, _ = data["test"]
    sample_id = int(np.random.default_rng(args.seed).integers(0, len(spectra)))
    x = torch.from_numpy(spectra[sample_id : sample_id + 1]).float().to(device)
    recon_map = {}
    num_layers = data["test"][1].shape[1]
    input_dim = spectra.shape[1]
    for label, path in [("NN", nn_path), ("PINN", pinn_path)]:
        model = load_model(args, path, input_dim, num_layers)
        with torch.no_grad():
            pred = model(x)
            recon = coherent_multilayer_reflectance(data["wavelength"], pred, data["n_list"]).cpu().numpy()[0]
        recon_map[label] = recon

    wl = data["wavelength"].detach().cpu().numpy()
    input_spec = spectra[sample_id]
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(wl, input_spec, label="R_input", linewidth=2)
    axes[0].plot(wl, recon_map["NN"], "--", label="R_recon_NN")
    axes[0].plot(wl, recon_map["PINN"], "--", label="R_recon_PINN")
    axes[0].set_ylabel("反射率")
    axes[0].legend()
    axes[1].plot(wl, recon_map["NN"] - input_spec, label="residual_NN")
    axes[1].plot(wl, recon_map["PINN"] - input_spec, label="residual_PINN")
    axes[1].axhline(0, color="k", linewidth=1)
    axes[1].set_xlabel("波长 (nm)")
    axes[1].set_ylabel("残差")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_noise(rows, output_path):
    """画噪声鲁棒性曲线。"""
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        sub = [row for row in rows if row["model"] == model]
        plt.plot([row["noise_level"] * 100 for row in sub], [row["mae_mean_nm"] for row in sub], marker="o", label=model)
    plt.xlabel("噪声水平 (%)")
    plt.ylabel("平均 MAE (nm)")
    plt.title("多层膜噪声鲁棒性")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_layer_scaling(rows, output_path):
    """画层数递增实验的平均 MAE 曲线。"""
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        sub = sorted([row for row in rows if row["model"] == model], key=lambda item: item["num_layers"])
        plt.plot([row["num_layers"] for row in sub], [row["mae_mean_nm"] for row in sub], marker="o", label=model)
    plt.xlabel("膜层数")
    plt.ylabel("平均 MAE (nm)")
    plt.title("层数递增实验")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_period(args, num_periods, make_detail_plots=False):
    """完成某一个周期数下的 NN/PINN 训练、评估和可选画图。"""
    data = generate_dataset(args, num_periods)
    names = layer_names(data["layer_materials"])
    period_dir = Path(args.results_dir) / f"periods_{num_periods}"
    models_dir = period_dir / "models"
    period_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    nn_path = models_dir / "nn.pt"
    pinn_path = models_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"

    train_time_nn = 0.0
    train_time_pinn = 0.0
    if args.retrain or not nn_path.exists():
        train_time_nn = train_model(args, data, nn_path, None, args.seed + num_periods)
    if args.retrain or not pinn_path.exists():
        train_time_pinn = train_model(args, data, pinn_path, args.alpha, args.seed + num_periods + 1000)

    nn_metrics = evaluate_model(args, data, nn_path)
    pinn_metrics = evaluate_model(args, data, pinn_path)
    rows = [
        metric_row("NN", None, nn_metrics, names, num_periods, train_time_nn),
        metric_row("PINN", args.alpha, pinn_metrics, names, num_periods, train_time_pinn),
    ]
    write_csv(period_dir / "nn_vs_pinn.csv", rows, per_period_fieldnames(names))

    if make_detail_plots:
        plot_per_layer_mae(names, nn_metrics, pinn_metrics, period_dir / "per_layer_mae.png")
        plot_prediction_scatter(names, nn_metrics, pinn_metrics, period_dir / "prediction_scatter_layers.png")
        plot_reconstruction_residual(args, data, nn_path, pinn_path, period_dir / "reconstruction_with_residual.png")

        spectra, thickness = data["test"]
        noise_rows = []
        for noise in args.noise_levels:
            noisy = spectra if noise == 0 else add_gaussian_noise(spectra, noise, seed=args.seed + 99)
            for model_name, path in [("NN", nn_path), ("PINN", pinn_path)]:
                metrics = evaluate_model(args, data, path, spectra=noisy, thickness=thickness)
                noise_rows.append(
                    {
                        "noise_level": noise,
                        "model": model_name,
                        "mae_mean_nm": metrics["mae_mean_nm"],
                        "mae_max_nm": metrics["mae_max_nm"],
                        "spectrum_mse": metrics["spectrum_mse"],
                    }
                )
        write_csv(period_dir / "noise_robustness.csv", noise_rows, ["noise_level", "model", "mae_mean_nm", "mae_max_nm", "spectrum_mse"])
        plot_noise(noise_rows, period_dir / "noise_robustness.png")

    return rows


def main():
    parser = argparse.ArgumentParser(description="运行阶段 4：Air / (SiO2 / TiO2)^N / Si 多层膜实验。")
    parser.add_argument("--results-dir", type=str, default="results/multilayer")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-periods", type=int, default=2, help="SiO2/TiO2 周期数；2 表示 4 层膜。")
    parser.add_argument("--scaling-periods", type=parse_int_list, default=parse_int_list("1,2,5,10"))
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sim-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--noise-levels", type=parse_float_list, default=parse_float_list("0,0.01,0.03,0.05,0.10"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    completed = {}
    completed[args.num_periods] = run_period(args, args.num_periods, make_detail_plots=True)

    scaling_rows = []
    for num_periods in args.scaling_periods:
        if num_periods in completed:
            rows = completed[num_periods]
        else:
            rows = run_period(args, num_periods, make_detail_plots=False)
            completed[num_periods] = rows
        for row in rows:
            scaling_rows.append(
                {
                    "num_periods": row["num_periods"],
                    "num_layers": row["num_layers"],
                    "model": row["model"],
                    "alpha": row["alpha"],
                    "mae_mean_nm": row["mae_mean_nm"],
                    "mae_max_nm": row["mae_max_nm"],
                    "spectrum_mse": row["spectrum_mse"],
                    "train_time_s": row["train_time_s"],
                }
            )

    write_csv(
        results_dir / "layer_scaling_metrics.csv",
        scaling_rows,
        ["num_periods", "num_layers", "model", "alpha", "mae_mean_nm", "mae_max_nm", "spectrum_mse", "train_time_s"],
    )
    plot_layer_scaling(scaling_rows, results_dir / "layer_scaling_mae.png")

    print("阶段 4 多层膜实验完成")
    print(f"主实验周期数: {args.num_periods}，膜层数: {2 * args.num_periods}")
    print(f"结果目录: {results_dir}")


if __name__ == "__main__":
    main()
