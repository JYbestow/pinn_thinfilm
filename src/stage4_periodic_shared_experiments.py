"""阶段 4 版本 A：周期膜共享厚度反演。

结构为 Air / (SiO2 / TiO2)^N / Si，但网络只输出两个共享厚度：
[d_SiO2_shared, d_TiO2_shared]。

送入 TMM 时再展开为：
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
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
    """把 '1,2,5,10,25,50' 转成整数列表。"""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    """把 '0,0.01,0.03' 转成浮点数列表。"""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def alpha_tag(alpha):
    """把 alpha 转成适合文件名的字符串。"""
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    """固定随机种子，便于复现实验。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows, fieldnames):
    """保存 csv，使用 utf-8-sig 方便 Excel 打开。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_layer_materials(num_periods):
    """构造 Air/(SiO2/TiO2)^N/Si 中间的薄膜层材料序列。"""
    if num_periods < 1:
        raise ValueError("--num-periods 必须大于等于 1。")
    return ["SiO2", "TiO2"] * num_periods


def material_to_table_name(material):
    """TiO2 使用 rutile 数据表。"""
    return "TiO2-Rutile" if material == "TiO2" else material


def load_n_list(layer_materials, wavelength, material_dir, device):
    """读取 Air / 周期膜 / Si 的复折射率列表。"""
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    n_list = [load_material_nk("Air", wavelength, material_dir).to(device)]
    for material in layer_materials:
        n_list.append(load_material_nk(material_to_table_name(material), wavelength, material_dir).to(device))
    n_list.append(load_material_nk("Si", wavelength, material_dir).to(device))
    return n_list


def expand_shared_thickness(shared_thickness, num_periods):
    """把 [d_SiO2_shared, d_TiO2_shared] 展开成 2N 层厚度。

    输入:
        shared_thickness: [batch_size, 2]

    输出:
        full_thickness: [batch_size, 2*num_periods]
    """
    return shared_thickness.repeat(1, num_periods)


def debug_shared_expansion():
    """打印 N=3 时的材料序列和厚度展开结果，用于检查共享厚度逻辑。"""
    materials = build_layer_materials(3)
    shared = torch.tensor([[100.0, 200.0]])
    expanded = expand_shared_thickness(shared, 3)[0].tolist()
    symbols = ["d_sio2", "d_tio2"] * 3
    print("debug num_periods = 3")
    print(f"materials = {materials}")
    print(f"thickness_symbols = {symbols}")
    print(f"thickness_example_nm = {expanded}")


def simulate_spectra(wavelength, shared_thickness, n_list, num_periods, batch_size, device):
    """用共享厚度生成周期膜光谱。"""
    spectra_batches = []
    with torch.no_grad():
        for start in range(0, len(shared_thickness), batch_size):
            shared = torch.from_numpy(shared_thickness[start : start + batch_size]).float().to(device)
            full_thickness = expand_shared_thickness(shared, num_periods)
            spectra = coherent_multilayer_reflectance(wavelength, full_thickness, n_list)
            spectra_batches.append(spectra.cpu().numpy().astype(np.float32))
    return np.concatenate(spectra_batches, axis=0)


def generate_dataset(args, num_periods):
    """随机生成共享厚度标签，并用展开后的厚度调用 TMM 生成光谱。"""
    set_seed(args.seed + num_periods)
    device = torch.device(args.device)
    layer_materials = build_layer_materials(num_periods)
    wavelength = default_wavelength(num_points=args.num_points).to(device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)

    rng = np.random.default_rng(args.seed + num_periods)
    shared_thickness = rng.uniform(args.d_min, args.d_max, size=(args.num_samples, 2)).astype(np.float32)
    spectra = simulate_spectra(wavelength, shared_thickness, n_list, num_periods, args.sim_batch_size, device)

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "num_periods": num_periods,
        "num_layers": 2 * num_periods,
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (spectra[train_idx], shared_thickness[train_idx]),
        "val": (spectra[val_idx], shared_thickness[val_idx]),
        "test": (spectra[test_idx], shared_thickness[test_idx]),
    }


def make_loader(spectra, thickness, batch_size, shuffle=False, seed=42):
    """把光谱和共享厚度标签包装成 DataLoader。"""
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def normalize_thickness(thickness, d_min, d_max):
    """训练时在 [0, 1] 归一化厚度上计算 MSE。"""
    return (thickness - d_min) / (d_max - d_min)


def make_model(input_dim, d_min, d_max, device):
    """周期共享版本的网络输出维度固定为 2。"""
    return MultiThicknessMLP(input_dim=input_dim, d_min=(d_min, d_min), d_max=(d_max, d_max)).to(device)


def save_loss_components(history, output_dir, prefix="pinn_loss_components", warmup_epochs=0):
    """保存 PINN 每个 epoch 的总损失、厚度损失和光谱损失。"""
    if not history:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    png_path = output_dir / f"{prefix}.png"
    write_csv(csv_path, history, ["epoch", "loss_total", "loss_thickness", "loss_spectrum"])

    plt.figure(figsize=(7, 4))
    plt.plot([row["epoch"] for row in history], [row["loss_total"] for row in history], label="总损失")
    plt.plot([row["epoch"] for row in history], [row["loss_thickness"] for row in history], label="厚度损失")
    plt.plot([row["epoch"] for row in history], [row["loss_spectrum"] for row in history], label="光谱损失")
    if warmup_epochs > 0:
        plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up 结束")
    plt.xlabel("训练轮数 Epoch")
    plt.ylabel("损失")
    plt.title("PINN 损失组成")
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()


def train_model(args, data, model_path, alpha, seed, loss_log_dir=None, loss_log_prefix="pinn_loss_components"):
    """训练普通 NN 或 PINN。

    NN 只使用共享厚度监督损失；
    PINN 额外把两个共享厚度展开后送入 TMM，计算光谱重构损失。
    """
    set_seed(seed)
    device = torch.device(args.device)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    spectra_train, thickness_train = data["train"]
    spectra_val, thickness_val = data["val"]
    input_dim = spectra_train.shape[1]
    model = make_model(input_dim, args.d_min, args.d_max, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    d_min = torch.tensor([[args.d_min, args.d_min]], dtype=torch.float32, device=device)
    d_max = torch.tensor([[args.d_max, args.d_max]], dtype=torch.float32, device=device)
    train_loader = make_loader(spectra_train, thickness_train, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(spectra_val, thickness_val, args.batch_size)
    is_pinn = alpha is not None
    best_val = float("inf")
    history = []
    if is_pinn:
        train_desc = f"N={data['num_periods']} 层={data['num_layers']} PINN alpha={alpha:g} warmup={args.warmup_epochs}"
    else:
        train_desc = f"N={data['num_periods']} 层={data['num_layers']} NN"

    start_time = time.perf_counter()
    for epoch in tqdm(range(args.epochs), desc=train_desc):
        model.train()
        sum_total = 0.0
        sum_thickness = 0.0
        sum_spectrum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred_shared = model(x)
            loss_thickness = criterion(normalize_thickness(pred_shared, d_min, d_max), normalize_thickness(y, d_min, d_max))
            loss = loss_thickness
            loss_spectrum = torch.tensor(0.0, device=device)
            if is_pinn:
                pred_full = expand_shared_thickness(pred_shared, data["num_periods"])
                recon = coherent_multilayer_reflectance(data["wavelength"], pred_full, data["n_list"])
                loss_spectrum = criterion(recon, x)
                # warm-up 阶段只训练厚度监督项，避免一开始被光谱损失牵着走。
                if epoch >= args.warmup_epochs:
                    loss = loss_thickness + alpha * loss_spectrum
            loss.backward()
            optimizer.step()
            sum_total += loss.item() * x.size(0)
            sum_thickness += loss_thickness.item() * x.size(0)
            sum_spectrum += loss_spectrum.item() * x.size(0)

        if is_pinn:
            n_train = len(train_loader.dataset)
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss_total": sum_total / n_train,
                    "loss_thickness": sum_thickness / n_train,
                    "loss_spectrum": sum_spectrum / n_train,
                }
            )

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred_shared = model(x)
                val_loss = criterion(normalize_thickness(pred_shared, d_min, d_max), normalize_thickness(y, d_min, d_max))
                if is_pinn and epoch >= args.warmup_epochs:
                    pred_full = expand_shared_thickness(pred_shared, data["num_periods"])
                    recon = coherent_multilayer_reflectance(data["wavelength"], pred_full, data["n_list"])
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)
    if is_pinn and loss_log_dir is not None:
        save_loss_components(history, loss_log_dir, loss_log_prefix, warmup_epochs=args.warmup_epochs)
    return time.perf_counter() - start_time


def load_model(args, model_path, input_dim):
    """加载输出维度为 2 的共享厚度模型。"""
    device = torch.device(args.device)
    model = make_model(input_dim, args.d_min, args.d_max, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_model(args, data, model_path, spectra=None, thickness=None):
    """计算共享厚度 MAE 和 TMM 光谱重构 MSE。"""
    device = torch.device(args.device)
    if spectra is None or thickness is None:
        spectra, thickness = data["test"]
    loader = make_loader(spectra.astype(np.float32), thickness.astype(np.float32), args.batch_size)
    model = load_model(args, model_path, spectra.shape[1])
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred_shared = model(x)
            pred_full = expand_shared_thickness(pred_shared, data["num_periods"])
            recon = coherent_multilayer_reflectance(data["wavelength"], pred_full, data["n_list"])
            preds.append(pred_shared.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    mae_each = np.mean(np.abs(pred - true), axis=0)
    return {
        "mae_sio2_shared_nm": float(mae_each[0]),
        "mae_tio2_shared_nm": float(mae_each[1]),
        "mae_mean_nm": float(np.mean(mae_each)),
        "spectrum_mse": float(torch.stack(spec_losses).mean().item()),
        "pred": pred,
        "true": true,
    }


def metric_row(model_name, alpha, metrics, data, train_time_s):
    """把评估结果整理为 csv 行。"""
    return {
        "num_periods": data["num_periods"],
        "num_layers": data["num_layers"],
        "model": model_name,
        "alpha": "" if alpha is None else alpha,
        "mae_sio2_shared_nm": metrics["mae_sio2_shared_nm"],
        "mae_tio2_shared_nm": metrics["mae_tio2_shared_nm"],
        "mae_mean_nm": metrics["mae_mean_nm"],
        "spectrum_mse": metrics["spectrum_mse"],
        "train_time_s": train_time_s,
    }


def make_period_summary_rows(rows, warmup_epochs):
    """把 NN/PINN 长表整理成周期递增实验的一行对照表。"""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["num_periods"], {})[row["model"]] = row

    summary_rows = []
    for num_periods in sorted(grouped):
        group = grouped[num_periods]
        if "NN" not in group or "PINN" not in group:
            continue
        nn = group["NN"]
        pinn = group["PINN"]
        summary_rows.append(
            {
                "num_periods": num_periods,
                "num_layers": nn["num_layers"],
                "alpha": pinn["alpha"],
                "warmup_epochs": warmup_epochs,
                "nn_mae_sio2_shared_nm": nn["mae_sio2_shared_nm"],
                "nn_mae_tio2_shared_nm": nn["mae_tio2_shared_nm"],
                "nn_mae_mean_nm": nn["mae_mean_nm"],
                "nn_spectrum_mse": nn["spectrum_mse"],
                "pinn_mae_sio2_shared_nm": pinn["mae_sio2_shared_nm"],
                "pinn_mae_tio2_shared_nm": pinn["mae_tio2_shared_nm"],
                "pinn_mae_mean_nm": pinn["mae_mean_nm"],
                "pinn_spectrum_mse": pinn["spectrum_mse"],
                "nn_train_time_s": nn["train_time_s"],
                "pinn_train_time_s": pinn["train_time_s"],
            }
        )
    return summary_rows


def plot_prediction_scatter(nn_metrics, pinn_metrics, output_path):
    """画两个共享厚度参数的预测散点图。"""
    names = ["d_SiO2_shared", "d_TiO2_shared"]
    true = nn_metrics["true"]
    pred_nn = nn_metrics["pred"]
    pred_pinn = pinn_metrics["pred"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for idx, ax in enumerate(axes):
        ax.scatter(true[:, idx], pred_nn[:, idx], s=10, alpha=0.35, label="NN")
        ax.scatter(true[:, idx], pred_pinn[:, idx], s=10, alpha=0.35, label="PINN")
        low = min(true[:, idx].min(), pred_nn[:, idx].min(), pred_pinn[:, idx].min())
        high = max(true[:, idx].max(), pred_nn[:, idx].max(), pred_pinn[:, idx].max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_xlabel("真实厚度 (nm)")
        ax.set_ylabel("预测厚度 (nm)")
        ax.set_title(names[idx])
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
    for label, path in [("NN", nn_path), ("PINN", pinn_path)]:
        model = load_model(args, path, spectra.shape[1])
        with torch.no_grad():
            pred_shared = model(x)
            pred_full = expand_shared_thickness(pred_shared, data["num_periods"])
            recon = coherent_multilayer_reflectance(data["wavelength"], pred_full, data["n_list"]).cpu().numpy()[0]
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
    plt.ylabel("共享厚度平均 MAE (nm)")
    plt.title("周期共享厚度噪声鲁棒性")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_period_scaling(rows, output_path):
    """画周期数递增时的平均 MAE。"""
    plt.figure(figsize=(7, 4))
    sub = sorted(rows, key=lambda item: item["num_periods"])
    plt.plot([row["num_periods"] for row in sub], [row["nn_mae_mean_nm"] for row in sub], marker="o", label="NN")
    plt.plot([row["num_periods"] for row in sub], [row["pinn_mae_mean_nm"] for row in sub], marker="o", label="PINN")
    plt.xlabel("周期数 N")
    plt.ylabel("共享厚度平均 MAE (nm)")
    plt.title("周期膜共享厚度：周期数递增实验")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_alpha_sweep(rows, output_path):
    """画周期共享厚度 alpha sweep 曲线。"""
    plt.figure(figsize=(7, 4))
    plt.plot([row["alpha"] for row in rows], [row["mae_mean_nm"] for row in rows], marker="o", label="平均 MAE")
    plt.xscale("symlog", linthresh=1e-6)
    plt.xlabel("alpha")
    plt.ylabel("共享厚度平均 MAE (nm)")
    plt.title("周期共享厚度 alpha sweep")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def mean_std(values):
    """返回均值和样本标准差；只有一次重复时标准差记为 0。"""
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return float(values.mean()), std


def plot_key_alpha_repeats(rows, output_path):
    """画关键 alpha 重复实验的平均 MAE 误差棒。"""
    plt.figure(figsize=(7, 4))
    plt.errorbar(
        [row["alpha"] for row in rows],
        [row["mae_mean_nm_mean"] for row in rows],
        yerr=[row["mae_mean_nm_std"] for row in rows],
        marker="o",
        capsize=4,
    )
    plt.xscale("symlog", linthresh=1e-6)
    plt.xlabel("alpha")
    plt.ylabel("共享厚度平均 MAE (nm)")
    plt.title("关键 alpha 重复实验")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_period_repeats(rows, output_path):
    """画关键周期数重复实验：不同 N 下 alpha=0 和 alpha>0 的误差棒对比。"""
    periods = sorted({row["num_periods"] for row in rows})
    alphas = sorted({row["alpha"] for row in rows})
    x = np.arange(len(periods))
    width = 0.8 / max(len(alphas), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for idx, alpha in enumerate(alphas):
        sub_by_period = {row["num_periods"]: row for row in rows if row["alpha"] == alpha}
        offset = (idx - (len(alphas) - 1) / 2) * width
        label = f"alpha={alpha:g}"
        axes[0].bar(
            x + offset,
            [sub_by_period[p]["mae_mean_nm_mean"] for p in periods],
            width=width,
            yerr=[sub_by_period[p]["mae_mean_nm_std"] for p in periods],
            capsize=4,
            label=label,
        )
        axes[1].bar(
            x + offset,
            [sub_by_period[p]["spectrum_mse_mean"] for p in periods],
            width=width,
            yerr=[sub_by_period[p]["spectrum_mse_std"] for p in periods],
            capsize=4,
            label=label,
        )

    axes[0].set_xlabel("周期数 N")
    axes[0].set_ylabel("共享厚度平均 MAE (nm)")
    axes[0].set_title("关键周期数重复实验：平均 MAE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(periods)
    axes[0].legend()
    axes[1].set_xlabel("周期数 N")
    axes[1].set_ylabel("光谱 MSE")
    axes[1].set_title("关键周期数重复实验：光谱 MSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(periods)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_alpha_sweep(args, num_periods):
    """对指定周期数运行 PINN alpha sweep，用于排查 alpha=1 退化问题。"""
    data = generate_dataset(args, num_periods)
    results_dir = Path(args.results_dir)
    period_dir = results_dir / f"periods_{num_periods}"
    models_dir = period_dir / "alpha_sweep_models"
    loss_dir = period_dir / "alpha_sweep_loss_logs"
    models_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"\n[alpha sweep] N={num_periods}, 膜层数={data['num_layers']}, alpha 个数={len(args.sweep_alphas)}")
    for alpha in args.sweep_alphas:
        print(f"[alpha sweep] N={num_periods}, alpha={alpha:g}")
        model_path = models_dir / f"pinn_alpha_{alpha_tag(alpha)}.pt"
        if args.retrain or not model_path.exists():
            train_model(
                args,
                data,
                model_path,
                alpha,
                args.seed + num_periods + int(alpha * 1_000_000) + 2000,
                loss_log_dir=loss_dir,
                loss_log_prefix=f"pinn_alpha_{alpha_tag(alpha)}_loss_components",
            )
        metrics = evaluate_model(args, data, model_path)
        rows.append(
            {
                "num_periods": num_periods,
                "num_layers": data["num_layers"],
                "alpha": alpha,
                "mae_sio2_shared_nm": metrics["mae_sio2_shared_nm"],
                "mae_tio2_shared_nm": metrics["mae_tio2_shared_nm"],
                "mae_mean_nm": metrics["mae_mean_nm"],
                "spectrum_mse": metrics["spectrum_mse"],
            }
        )

    fieldnames = ["num_periods", "num_layers", "alpha", "mae_sio2_shared_nm", "mae_tio2_shared_nm", "mae_mean_nm", "spectrum_mse"]
    write_csv(results_dir / f"alpha_sweep_periods_{num_periods}.csv", rows, fieldnames)
    plot_alpha_sweep(rows, results_dir / f"alpha_sweep_periods_{num_periods}.png")
    return rows


def run_key_alpha_repeats(args, num_periods):
    """对少量关键 alpha 重复训练，比较不同物理损失权重的稳定性。"""
    results_dir = Path(args.results_dir)
    data = generate_dataset(args, num_periods)
    period_dir = results_dir / f"periods_{num_periods}"
    models_dir = period_dir / "key_alpha_repeat_models"
    loss_dir = period_dir / "key_alpha_repeat_loss_logs"
    models_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []

    print(f"\n[key alpha repeats] N={num_periods}, 膜层数={data['num_layers']}, repeats={args.repeats}")
    for alpha in args.key_alphas:
        for repeat in range(args.repeats):
            print(f"[key alpha repeats] N={num_periods}, alpha={alpha:g}, repeat={repeat + 1}/{args.repeats}")
            model_path = models_dir / f"pinn_alpha_{alpha_tag(alpha)}_repeat_{repeat}.pt"
            train_time = 0.0
            if args.retrain or not model_path.exists():
                train_time = train_model(
                    args,
                    data,
                    model_path,
                    alpha,
                    args.seed + num_periods * 1000 + repeat * 100 + int(alpha * 1_000_000),
                    loss_log_dir=loss_dir,
                    loss_log_prefix=f"pinn_alpha_{alpha_tag(alpha)}_repeat_{repeat}_loss_components",
                )
            metrics = evaluate_model(args, data, model_path)
            raw_rows.append(
                {
                    "num_periods": num_periods,
                    "num_layers": data["num_layers"],
                    "alpha": alpha,
                    "repeat": repeat,
                    "warmup_epochs": args.warmup_epochs,
                    "mae_sio2_shared_nm": metrics["mae_sio2_shared_nm"],
                    "mae_tio2_shared_nm": metrics["mae_tio2_shared_nm"],
                    "mae_mean_nm": metrics["mae_mean_nm"],
                    "spectrum_mse": metrics["spectrum_mse"],
                    "train_time_s": train_time,
                }
            )

    raw_fieldnames = [
        "num_periods",
        "num_layers",
        "alpha",
        "repeat",
        "warmup_epochs",
        "mae_sio2_shared_nm",
        "mae_tio2_shared_nm",
        "mae_mean_nm",
        "spectrum_mse",
        "train_time_s",
    ]
    write_csv(results_dir / f"key_alpha_repeats_periods_{num_periods}_raw.csv", raw_rows, raw_fieldnames)

    summary_rows = []
    for alpha in args.key_alphas:
        sub = [row for row in raw_rows if row["alpha"] == alpha]
        sio2_mean, sio2_std = mean_std([row["mae_sio2_shared_nm"] for row in sub])
        tio2_mean, tio2_std = mean_std([row["mae_tio2_shared_nm"] for row in sub])
        mean_mae, std_mae = mean_std([row["mae_mean_nm"] for row in sub])
        mse_mean, mse_std = mean_std([row["spectrum_mse"] for row in sub])
        summary_rows.append(
            {
                "num_periods": num_periods,
                "num_layers": data["num_layers"],
                "alpha": alpha,
                "repeats": args.repeats,
                "warmup_epochs": args.warmup_epochs,
                "mae_sio2_shared_nm_mean": sio2_mean,
                "mae_sio2_shared_nm_std": sio2_std,
                "mae_tio2_shared_nm_mean": tio2_mean,
                "mae_tio2_shared_nm_std": tio2_std,
                "mae_mean_nm_mean": mean_mae,
                "mae_mean_nm_std": std_mae,
                "spectrum_mse_mean": mse_mean,
                "spectrum_mse_std": mse_std,
            }
        )

    summary_fieldnames = [
        "num_periods",
        "num_layers",
        "alpha",
        "repeats",
        "warmup_epochs",
        "mae_sio2_shared_nm_mean",
        "mae_sio2_shared_nm_std",
        "mae_tio2_shared_nm_mean",
        "mae_tio2_shared_nm_std",
        "mae_mean_nm_mean",
        "mae_mean_nm_std",
        "spectrum_mse_mean",
        "spectrum_mse_std",
    ]
    write_csv(results_dir / f"key_alpha_repeats_periods_{num_periods}_mean_std.csv", summary_rows, summary_fieldnames)
    plot_key_alpha_repeats(summary_rows, results_dir / f"key_alpha_repeats_periods_{num_periods}_mean_std.png")
    return raw_rows, summary_rows


def run_period_repeats(args):
    """对多个关键周期数重复训练，比较 alpha=0 baseline 和候选 PINN alpha。"""
    results_dir = Path(args.results_dir)
    raw_rows = []

    for num_periods in args.repeat_periods:
        data = generate_dataset(args, num_periods)
        period_dir = results_dir / f"periods_{num_periods}"
        models_dir = period_dir / "period_repeat_models"
        loss_dir = period_dir / "period_repeat_loss_logs"
        models_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[period repeats] N={num_periods}, 膜层数={data['num_layers']}, repeats={args.repeats}")
        for alpha in args.repeat_alphas:
            for repeat in range(args.repeats):
                print(f"[period repeats] N={num_periods}, alpha={alpha:g}, repeat={repeat + 1}/{args.repeats}")
                model_path = models_dir / f"pinn_alpha_{alpha_tag(alpha)}_repeat_{repeat}.pt"
                train_time = 0.0
                if args.retrain or not model_path.exists():
                    train_time = train_model(
                        args,
                        data,
                        model_path,
                        alpha,
                        args.seed + num_periods * 1000 + repeat * 100 + int(alpha * 1_000_000),
                        loss_log_dir=loss_dir,
                        loss_log_prefix=f"pinn_alpha_{alpha_tag(alpha)}_repeat_{repeat}_loss_components",
                    )
                metrics = evaluate_model(args, data, model_path)
                raw_rows.append(
                    {
                        "num_periods": num_periods,
                        "num_layers": data["num_layers"],
                        "alpha": alpha,
                        "repeat": repeat,
                        "warmup_epochs": args.warmup_epochs,
                        "mae_sio2_shared_nm": metrics["mae_sio2_shared_nm"],
                        "mae_tio2_shared_nm": metrics["mae_tio2_shared_nm"],
                        "mae_mean_nm": metrics["mae_mean_nm"],
                        "spectrum_mse": metrics["spectrum_mse"],
                        "train_time_s": train_time,
                    }
                )

    raw_fieldnames = [
        "num_periods",
        "num_layers",
        "alpha",
        "repeat",
        "warmup_epochs",
        "mae_sio2_shared_nm",
        "mae_tio2_shared_nm",
        "mae_mean_nm",
        "spectrum_mse",
        "train_time_s",
    ]
    write_csv(results_dir / "period_repeats_raw.csv", raw_rows, raw_fieldnames)

    summary_rows = []
    for num_periods in args.repeat_periods:
        for alpha in args.repeat_alphas:
            sub = [row for row in raw_rows if row["num_periods"] == num_periods and row["alpha"] == alpha]
            if not sub:
                continue
            sio2_mean, sio2_std = mean_std([row["mae_sio2_shared_nm"] for row in sub])
            tio2_mean, tio2_std = mean_std([row["mae_tio2_shared_nm"] for row in sub])
            mean_mae, std_mae = mean_std([row["mae_mean_nm"] for row in sub])
            mse_mean, mse_std = mean_std([row["spectrum_mse"] for row in sub])
            time_mean, time_std = mean_std([row["train_time_s"] for row in sub])
            summary_rows.append(
                {
                    "num_periods": num_periods,
                    "num_layers": 2 * num_periods,
                    "alpha": alpha,
                    "repeats": args.repeats,
                    "warmup_epochs": args.warmup_epochs,
                    "mae_sio2_shared_nm_mean": sio2_mean,
                    "mae_sio2_shared_nm_std": sio2_std,
                    "mae_tio2_shared_nm_mean": tio2_mean,
                    "mae_tio2_shared_nm_std": tio2_std,
                    "mae_mean_nm_mean": mean_mae,
                    "mae_mean_nm_std": std_mae,
                    "spectrum_mse_mean": mse_mean,
                    "spectrum_mse_std": mse_std,
                    "train_time_s_mean": time_mean,
                    "train_time_s_std": time_std,
                }
            )

    summary_fieldnames = [
        "num_periods",
        "num_layers",
        "alpha",
        "repeats",
        "warmup_epochs",
        "mae_sio2_shared_nm_mean",
        "mae_sio2_shared_nm_std",
        "mae_tio2_shared_nm_mean",
        "mae_tio2_shared_nm_std",
        "mae_mean_nm_mean",
        "mae_mean_nm_std",
        "spectrum_mse_mean",
        "spectrum_mse_std",
        "train_time_s_mean",
        "train_time_s_std",
    ]
    write_csv(results_dir / "period_repeats_mean_std.csv", summary_rows, summary_fieldnames)
    plot_period_repeats(summary_rows, results_dir / "period_repeats_mean_std.png")
    return raw_rows, summary_rows


def run_period(args, num_periods, make_detail_plots=False):
    """运行某个周期数下的 NN/PINN 对比。"""
    data = generate_dataset(args, num_periods)
    mode = "主实验/详细图" if make_detail_plots else "层数递增"
    print(f"\n[{mode}] N={num_periods}, 膜层数={data['num_layers']}, 输出参数=2")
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
        train_time_pinn = train_model(
            args,
            data,
            pinn_path,
            args.alpha,
            args.seed + num_periods + 1000,
            loss_log_dir=period_dir,
            loss_log_prefix="pinn_loss_components",
        )

    nn_metrics = evaluate_model(args, data, nn_path)
    pinn_metrics = evaluate_model(args, data, pinn_path)
    rows = [
        metric_row("NN", None, nn_metrics, data, train_time_nn),
        metric_row("PINN", args.alpha, pinn_metrics, data, train_time_pinn),
    ]
    fieldnames = [
        "num_periods",
        "num_layers",
        "model",
        "alpha",
        "mae_sio2_shared_nm",
        "mae_tio2_shared_nm",
        "mae_mean_nm",
        "spectrum_mse",
        "train_time_s",
    ]
    write_csv(period_dir / "nn_vs_pinn.csv", rows, fieldnames)

    if make_detail_plots:
        plot_prediction_scatter(nn_metrics, pinn_metrics, period_dir / "prediction_scatter.png")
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
                        "mae_sio2_shared_nm": metrics["mae_sio2_shared_nm"],
                        "mae_tio2_shared_nm": metrics["mae_tio2_shared_nm"],
                        "mae_mean_nm": metrics["mae_mean_nm"],
                        "spectrum_mse": metrics["spectrum_mse"],
                    }
                )
        noise_fields = ["noise_level", "model", "mae_sio2_shared_nm", "mae_tio2_shared_nm", "mae_mean_nm", "spectrum_mse"]
        write_csv(period_dir / "noise_robustness.csv", noise_rows, noise_fields)
        plot_noise(noise_rows, period_dir / "noise_robustness.png")

    return rows


def main():
    parser = argparse.ArgumentParser(description="运行阶段 4 版本 A：周期膜共享厚度反演。")
    parser.add_argument("--results-dir", type=str, default="results/periodic_shared")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-periods", type=int, default=10)
    parser.add_argument("--scaling-periods", type=parse_int_list, default=parse_int_list("1,2,5,10,25,50"))
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sim-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0, help="PINN 光谱重构损失权重；alpha=0 等价于不加入物理损失的 baseline，alpha>0 表示 PINN。")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="PINN 前若干 epoch 只使用厚度损失，之后再加入 alpha * 光谱重构损失。")
    parser.add_argument("--run-alpha-sweep", action="store_true", help="运行周期共享厚度 alpha sweep 诊断实验。")
    parser.add_argument("--sweep-periods", type=parse_int_list, default=parse_int_list("5,10"))
    parser.add_argument("--sweep-alphas", type=parse_float_list, default=parse_float_list("0,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1"))
    parser.add_argument("--run-key-alpha-repeats", action="store_true", help="运行关键 alpha 重复实验。")
    parser.add_argument("--repeat-periods", type=parse_int_list, default=parse_int_list("10"))
    parser.add_argument("--key-alphas", type=parse_float_list, default=parse_float_list("0,1e-5,1e-4,1e-3"))
    parser.add_argument("--run-period-repeats", action="store_true", help="运行关键周期数重复实验，比较 repeat-alphas 中的 alpha。")
    parser.add_argument("--repeat-alphas", type=parse_float_list, default=parse_float_list("0,1e-3"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--noise-levels", type=parse_float_list, default=parse_float_list("0,0.01,0.03,0.05,0.10"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--debug-expansion", action="store_true", help="打印 N=3 的材料序列和共享厚度展开结果。")
    parser.add_argument("--debug-expansion-only", action="store_true", help="只打印共享厚度展开结果，不运行训练。")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.debug_expansion or args.debug_expansion_only:
        debug_shared_expansion()
        if args.debug_expansion_only:
            return

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.run_key_alpha_repeats:
        for num_periods in args.repeat_periods:
            run_key_alpha_repeats(args, num_periods)
        print("阶段 4 关键 alpha 重复实验完成")
        print(f"结果目录: {results_dir}")
        return

    if args.run_period_repeats:
        run_period_repeats(args)
        print("阶段 4B 关键周期数重复实验完成")
        print(f"结果目录: {results_dir}")
        return

    scaling_rows = []
    for num_periods in args.scaling_periods:
        rows = run_period(args, num_periods, make_detail_plots=True)
        scaling_rows.extend(rows)

    summary_rows = make_period_summary_rows(scaling_rows, args.warmup_epochs)
    summary_fieldnames = [
        "num_periods",
        "num_layers",
        "alpha",
        "warmup_epochs",
        "nn_mae_sio2_shared_nm",
        "nn_mae_tio2_shared_nm",
        "nn_mae_mean_nm",
        "nn_spectrum_mse",
        "pinn_mae_sio2_shared_nm",
        "pinn_mae_tio2_shared_nm",
        "pinn_mae_mean_nm",
        "pinn_spectrum_mse",
        "nn_train_time_s",
        "pinn_train_time_s",
    ]
    write_csv(results_dir / "period_scaling_metrics.csv", summary_rows, summary_fieldnames)
    plot_period_scaling(summary_rows, results_dir / "period_scaling_mae.png")

    if args.run_alpha_sweep:
        for num_periods in args.sweep_periods:
            run_alpha_sweep(args, num_periods)

    print("阶段 4 周期共享厚度实验完成")
    print(f"主实验周期数: {args.num_periods}，实际膜层数: {2 * args.num_periods}")
    print("网络输出维度: 2，即 [d_SiO2_shared, d_TiO2_shared]")
    print(f"结果目录: {results_dir}")


if __name__ == "__main__":
    main()
