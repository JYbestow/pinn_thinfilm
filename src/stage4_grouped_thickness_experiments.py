"""阶段 4C：周期膜分组厚度反演。

结构为 Air / (SiO2 / TiO2)^N / Si。
网络输出 2*num_groups 个厚度参数，每组共享一对 SiO2/TiO2 厚度。
"""

import argparse
import copy
import csv
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from materials import default_material_dir, load_material_nk
from model import MultiThicknessMLP
from tmm import default_wavelength
from tmm_multilayer import coherent_multilayer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_int_list(value):
    """把 '1,2,5,10' 转成整数列表。"""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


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


def validate_group_config(num_periods, num_groups):
    """检查周期数是否能被分组数整除。"""
    if num_periods < 1 or num_groups < 1:
        raise ValueError("num_periods and num_groups must be positive.")
    if num_periods % num_groups != 0:
        raise ValueError("num_periods must be divisible by num_groups.")


def build_grouped_material_sequence(num_periods):
    """构造 Air/(SiO2/TiO2)^N/Si 中间薄膜层的材料序列。"""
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


def expand_grouped_thickness(group_thickness, num_periods, num_groups):
    """把分组厚度展开成完整 2*num_periods 层厚度。

    输入:
        group_thickness: [batch_size, 2*num_groups]

    输出:
        expanded_thickness: [batch_size, 2*num_periods]
    """
    validate_group_config(num_periods, num_groups)
    periods_per_group = num_periods // num_groups
    chunks = []
    for group_idx in range(num_groups):
        pair = group_thickness[:, 2 * group_idx : 2 * group_idx + 2]
        chunks.append(pair.repeat(1, periods_per_group))
    return torch.cat(chunks, dim=1)


def debug_grouped_expansion(num_periods, num_groups):
    """打印分组厚度展开示例，用于检查标签与材料序列是否对齐。"""
    validate_group_config(num_periods, num_groups)
    periods_per_group = num_periods // num_groups
    values = []
    labels = []
    for group_idx in range(num_groups):
        values.extend([100.0 + 200.0 * group_idx, 200.0 + 200.0 * group_idx])
        labels.extend([f"d_sio2_g{group_idx + 1}", f"d_tio2_g{group_idx + 1}"])
    group_thickness = torch.tensor([values], dtype=torch.float32)
    expanded = expand_grouped_thickness(group_thickness, num_periods, num_groups)[0].tolist()

    symbols = []
    for group_idx in range(num_groups):
        symbols.extend([f"d_sio2_g{group_idx + 1}", f"d_tio2_g{group_idx + 1}"] * periods_per_group)

    print(f"num_periods = {num_periods}")
    print(f"num_groups = {num_groups}")
    print(f"periods_per_group = {periods_per_group}")
    print("group_thickness_example_nm =")
    print(dict(zip(labels, values)))
    print("expanded_thickness_example_nm =")
    print(expanded)
    print("materials =")
    print(build_grouped_material_sequence(num_periods))
    print("thickness_symbols =")
    print(symbols)


def simulate_spectra(wavelength, group_thickness, n_list, num_periods, num_groups, batch_size, device):
    """用分组厚度展开后的完整厚度调用 TMM 生成光谱。"""
    spectra_batches = []
    with torch.no_grad():
        for start in range(0, len(group_thickness), batch_size):
            grouped = torch.from_numpy(group_thickness[start : start + batch_size]).float().to(device)
            expanded = expand_grouped_thickness(grouped, num_periods, num_groups)
            spectra = coherent_multilayer_reflectance(wavelength, expanded, n_list)
            spectra_batches.append(spectra.cpu().numpy().astype(np.float32))
    return np.concatenate(spectra_batches, axis=0)


def generate_dataset(args, num_groups):
    """随机生成分组厚度标签，并用 TMM 生成仿真光谱。"""
    validate_group_config(args.num_periods, num_groups)
    set_seed(args.seed + num_groups)
    device = torch.device(args.device)
    layer_materials = build_grouped_material_sequence(args.num_periods)
    wavelength = default_wavelength(num_points=args.num_points).to(device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)

    rng = np.random.default_rng(args.seed + num_groups)
    output_dim = 2 * num_groups
    group_thickness = rng.uniform(args.d_min, args.d_max, size=(args.num_samples, output_dim)).astype(np.float32)
    if group_thickness.shape != (args.num_samples, output_dim):
        raise RuntimeError(f"group_thickness shape error: {group_thickness.shape}, expected {(args.num_samples, output_dim)}")

    expanded_check = expand_grouped_thickness(torch.from_numpy(group_thickness[:2]), args.num_periods, num_groups)
    expected_expanded_shape = (min(2, args.num_samples), 2 * args.num_periods)
    if tuple(expanded_check.shape) != expected_expanded_shape:
        raise RuntimeError(f"expanded_thickness shape error: {tuple(expanded_check.shape)}, expected {expected_expanded_shape}")

    spectra = simulate_spectra(
        wavelength,
        group_thickness,
        n_list,
        args.num_periods,
        num_groups,
        args.sim_batch_size,
        device,
    )
    if spectra.shape != (args.num_samples, args.num_points):
        raise RuntimeError(f"spectra shape error: {spectra.shape}, expected {(args.num_samples, args.num_points)}")

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "num_periods": args.num_periods,
        "num_groups": num_groups,
        "num_layers": 2 * args.num_periods,
        "output_dim": output_dim,
        "periods_per_group": args.num_periods // num_groups,
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (spectra[train_idx], group_thickness[train_idx]),
        "val": (spectra[val_idx], group_thickness[val_idx]),
        "test": (spectra[test_idx], group_thickness[test_idx]),
    }


def make_loader(spectra, thickness, batch_size, shuffle=False, seed=42):
    """把光谱和分组厚度标签包装成 DataLoader。"""
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def normalize_thickness(thickness, d_min, d_max):
    """训练时在 [0, 1] 归一化厚度上计算 MSE。"""
    return (thickness - d_min) / (d_max - d_min)


def make_model(input_dim, output_dim, d_min, d_max, device):
    """使用现有 MLP，输出维度为 2*num_groups。"""
    return MultiThicknessMLP(input_dim=input_dim, d_min=[d_min] * output_dim, d_max=[d_max] * output_dim).to(device)


def save_loss_components(history, output_dir, warmup_epochs):
    """保存 PINN 每个 epoch 的总损失、厚度损失和光谱损失。"""
    if not history:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "pinn_loss_components.csv", history, ["epoch", "loss_total", "loss_thickness", "loss_spectrum"])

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
    plt.savefig(output_dir / "pinn_loss_components.png", dpi=200)
    plt.close()


def train_model(args, data, model_path, alpha, seed, save_loss_log=False):
    """训练 NN 或 PINN；alpha=None 表示普通 NN。"""
    set_seed(seed)
    device = torch.device(args.device)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    spectra_train, thickness_train = data["train"]
    spectra_val, thickness_val = data["val"]
    input_dim = spectra_train.shape[1]
    model = make_model(input_dim, data["output_dim"], args.d_min, args.d_max, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    d_min = torch.full((1, data["output_dim"]), args.d_min, dtype=torch.float32, device=device)
    d_max = torch.full((1, data["output_dim"]), args.d_max, dtype=torch.float32, device=device)
    train_loader = make_loader(spectra_train, thickness_train, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(spectra_val, thickness_val, args.batch_size)

    is_pinn = alpha is not None
    best_val = float("inf")
    history = []
    desc = "PINN" if is_pinn else "NN"
    train_desc = f"groups={data['num_groups']} out={data['output_dim']} {desc}"
    if is_pinn:
        train_desc += f" alpha={alpha:g} warmup={args.warmup_epochs}"

    start_time = time.perf_counter()
    for epoch in tqdm(range(args.epochs), desc=train_desc):
        model.train()
        sum_total = 0.0
        sum_thickness = 0.0
        sum_spectrum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred_group = model(x)
            loss_thickness = criterion(normalize_thickness(pred_group, d_min, d_max), normalize_thickness(y, d_min, d_max))
            loss = loss_thickness
            loss_spectrum = torch.tensor(0.0, device=device)
            if is_pinn:
                expanded = expand_grouped_thickness(pred_group, data["num_periods"], data["num_groups"])
                recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
                loss_spectrum = criterion(recon, x)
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
                pred_group = model(x)
                val_loss = criterion(normalize_thickness(pred_group, d_min, d_max), normalize_thickness(y, d_min, d_max))
                if is_pinn and epoch >= args.warmup_epochs:
                    expanded = expand_grouped_thickness(pred_group, data["num_periods"], data["num_groups"])
                    recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)

    if is_pinn and save_loss_log:
        save_loss_components(history, model_path.parent.parent, args.warmup_epochs)
    return time.perf_counter() - start_time


def load_model(args, data, model_path, input_dim):
    """加载分组厚度 MLP。"""
    device = torch.device(args.device)
    model = make_model(input_dim, data["output_dim"], args.d_min, args.d_max, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_model(args, data, model_path):
    """评估分组厚度 MAE 和光谱重构 MSE。"""
    device = torch.device(args.device)
    spectra, thickness = data["test"]
    loader = make_loader(spectra.astype(np.float32), thickness.astype(np.float32), args.batch_size)
    model = load_model(args, data, model_path, spectra.shape[1])
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred_group = model(x)
            expanded = expand_grouped_thickness(pred_group, data["num_periods"], data["num_groups"])
            recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
            preds.append(pred_group.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())

    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    mae_each = np.mean(np.abs(pred - true), axis=0)
    group_pair_mae = [(mae_each[2 * i] + mae_each[2 * i + 1]) / 2.0 for i in range(data["num_groups"])]
    return {
        "mae_each": mae_each,
        "average_mae_nm": float(np.mean(mae_each)),
        "max_group_mae_nm": float(np.max(group_pair_mae)),
        "spectrum_mse": float(torch.stack(spec_losses).mean().item()),
        "pred_mean_nm": float(pred.mean()),
        "pred_std_nm": float(pred.std()),
        "true_mean_nm": float(true.mean()),
        "true_std_nm": float(true.std()),
        "pred": pred,
        "true": true,
    }


def compute_thickness_loss(args, data, model_path, split_name):
    """在指定数据划分上重新计算归一化厚度 MSE，用于诊断是否学到标签。"""
    device = torch.device(args.device)
    spectra, thickness = data[split_name]
    loader = make_loader(spectra.astype(np.float32), thickness.astype(np.float32), args.batch_size)
    model = load_model(args, data, model_path, spectra.shape[1])
    criterion = nn.MSELoss(reduction="sum")
    d_min = torch.full((1, data["output_dim"]), args.d_min, dtype=torch.float32, device=device)
    d_max = torch.full((1, data["output_dim"]), args.d_max, dtype=torch.float32, device=device)
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            total_loss += criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max)).item()
            total_items += y.numel()
    return total_loss / total_items


def make_metric_row(model_name, alpha, metrics, data, train_time, train_loss_thickness, val_loss_thickness):
    """把整体指标整理为 nn_vs_pinn.csv 的一行。"""
    row = {
        "model": model_name,
        "alpha": "" if alpha is None else alpha,
        "num_periods": data["num_periods"],
        "num_groups": data["num_groups"],
        "num_layers": data["num_layers"],
        "output_dim": data["output_dim"],
        "periods_per_group": data["periods_per_group"],
        "average_mae_nm": metrics["average_mae_nm"],
        "max_group_mae_nm": metrics["max_group_mae_nm"],
        "spectrum_mse": metrics["spectrum_mse"],
        "training_time_sec": train_time,
        "final_train_loss_thickness": train_loss_thickness,
        "final_val_loss_thickness": val_loss_thickness,
        "pred_mean_nm": metrics["pred_mean_nm"],
        "pred_std_nm": metrics["pred_std_nm"],
        "true_mean_nm": metrics["true_mean_nm"],
        "true_std_nm": metrics["true_std_nm"],
    }
    for idx in range(data["num_groups"]):
        row[f"group_{idx + 1}_sio2_mae_nm"] = float(metrics["mae_each"][2 * idx])
        row[f"group_{idx + 1}_tio2_mae_nm"] = float(metrics["mae_each"][2 * idx + 1])
    return row


def make_group_mae_rows(nn_metrics, pinn_metrics, data):
    """整理每组 SiO2/TiO2 的 MAE。"""
    rows = []
    for idx in range(data["num_groups"]):
        rows.append(
            {
                "group": idx + 1,
                "nn_sio2_mae_nm": float(nn_metrics["mae_each"][2 * idx]),
                "nn_tio2_mae_nm": float(nn_metrics["mae_each"][2 * idx + 1]),
                "pinn_sio2_mae_nm": float(pinn_metrics["mae_each"][2 * idx]),
                "pinn_tio2_mae_nm": float(pinn_metrics["mae_each"][2 * idx + 1]),
            }
        )
    return rows


def plot_group_mae(rows, output_path):
    """画每组 SiO2/TiO2 的 NN/PINN MAE 对比。"""
    groups = [row["group"] for row in rows]
    x = np.arange(len(groups))
    width = 0.2
    plt.figure(figsize=(max(8, len(groups) * 0.45), 4.5))
    plt.bar(x - 1.5 * width, [row["nn_sio2_mae_nm"] for row in rows], width, label="NN SiO2")
    plt.bar(x - 0.5 * width, [row["nn_tio2_mae_nm"] for row in rows], width, label="NN TiO2")
    plt.bar(x + 0.5 * width, [row["pinn_sio2_mae_nm"] for row in rows], width, label="PINN SiO2")
    plt.bar(x + 1.5 * width, [row["pinn_tio2_mae_nm"] for row in rows], width, label="PINN TiO2")
    plt.xlabel("group index")
    plt.ylabel("MAE (nm)")
    plt.title("分组厚度每组 MAE")
    plt.xticks(x, groups)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_scatter(nn_metrics, pinn_metrics, output_path):
    """画所有 SiO2/TiO2 group 的真实厚度 vs 预测厚度散点。"""
    true = nn_metrics["true"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for material_idx, title in [(0, "SiO2 groups"), (1, "TiO2 groups")]:
        cols = np.arange(material_idx, true.shape[1], 2)
        t = true[:, cols].reshape(-1)
        pred_nn = nn_metrics["pred"][:, cols].reshape(-1)
        pred_pinn = pinn_metrics["pred"][:, cols].reshape(-1)
        ax = axes[material_idx]
        ax.scatter(t, pred_nn, s=8, alpha=0.25, label="NN")
        ax.scatter(t, pred_pinn, s=8, alpha=0.25, label="PINN")
        low = min(t.min(), pred_nn.min(), pred_pinn.min())
        high = max(t.max(), pred_nn.max(), pred_pinn.max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_xlabel("真实厚度 (nm)")
        ax.set_ylabel("预测厚度 (nm)")
        ax.set_title(title)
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
        model = load_model(args, data, path, spectra.shape[1])
        with torch.no_grad():
            pred_group = model(x)
            expanded = expand_grouped_thickness(pred_group, data["num_periods"], data["num_groups"])
            recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"]).cpu().numpy()[0]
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


def plot_group_scaling(rows, output_path, key):
    """画 group scaling 曲线。"""
    rows = sorted(rows, key=lambda row: row["num_groups"])
    plt.figure(figsize=(7, 4))
    plt.plot([row["num_groups"] for row in rows], [row[f"nn_{key}"] for row in rows], marker="o", label="NN")
    plt.plot([row["num_groups"] for row in rows], [row[f"pinn_{key}"] for row in rows], marker="o", label="PINN")
    plt.xlabel("num_groups")
    ylabel = "平均 MAE (nm)" if key == "average_mae_nm" else "光谱 MSE"
    plt.ylabel(ylabel)
    plt.title("分组厚度 group scaling")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_period_group_grid(rows, output_path, metric_key, ylabel, title):
    """画 num_periods-num_groups 网格实验结果。"""
    periods = sorted({row["num_periods"] for row in rows})
    models = sorted({row["model"] for row in rows})
    fig, axes = plt.subplots(1, len(periods), figsize=(5 * len(periods), 4), sharey=True)
    if len(periods) == 1:
        axes = [axes]
    for ax, period in zip(axes, periods):
        sub_period = [row for row in rows if row["num_periods"] == period]
        for model in models:
            sub = sorted([row for row in sub_period if row["model"] == model], key=lambda row: row["num_groups"])
            ax.plot([row["output_dim"] for row in sub], [row[metric_key] for row in sub], marker="o", label=model)
        ax.set_title(f"num_periods={period}")
        ax.set_xlabel("output_dim = 2*num_groups")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_experiment(args, num_groups, make_detail_plots=True, return_model_rows=False):
    """运行指定 num_groups 下的 NN/PINN 对比。"""
    data = generate_dataset(args, num_groups)
    period_dir = Path(args.results_dir) / f"periods_{args.num_periods}_groups_{num_groups}"
    models_dir = period_dir / "models"
    period_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    nn_path = models_dir / "nn.pt"
    pinn_path = models_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"

    print(f"\n[grouped] periods={args.num_periods}, groups={num_groups}, output_dim={data['output_dim']}")
    nn_time = 0.0
    pinn_time = 0.0
    if args.retrain or not nn_path.exists():
        nn_time = train_model(args, data, nn_path, None, args.seed + num_groups)
    if args.retrain or not pinn_path.exists():
        pinn_time = train_model(args, data, pinn_path, args.alpha, args.seed + num_groups + 1000, save_loss_log=True)

    nn_metrics = evaluate_model(args, data, nn_path)
    pinn_metrics = evaluate_model(args, data, pinn_path)
    nn_train_loss = compute_thickness_loss(args, data, nn_path, "train")
    nn_val_loss = compute_thickness_loss(args, data, nn_path, "val")
    pinn_train_loss = compute_thickness_loss(args, data, pinn_path, "train")
    pinn_val_loss = compute_thickness_loss(args, data, pinn_path, "val")
    metric_fields = [
        "model",
        "alpha",
        "num_periods",
        "num_groups",
        "num_layers",
        "output_dim",
        "periods_per_group",
        "average_mae_nm",
        "max_group_mae_nm",
        "spectrum_mse",
        "training_time_sec",
        "final_train_loss_thickness",
        "final_val_loss_thickness",
        "pred_mean_nm",
        "pred_std_nm",
        "true_mean_nm",
        "true_std_nm",
    ]
    for idx in range(num_groups):
        metric_fields.extend([f"group_{idx + 1}_sio2_mae_nm", f"group_{idx + 1}_tio2_mae_nm"])
    metric_rows = [
        make_metric_row("NN", None, nn_metrics, data, nn_time, nn_train_loss, nn_val_loss),
        make_metric_row("PINN", args.alpha, pinn_metrics, data, pinn_time, pinn_train_loss, pinn_val_loss),
    ]
    write_csv(period_dir / "nn_vs_pinn.csv", metric_rows, metric_fields)

    group_rows = make_group_mae_rows(nn_metrics, pinn_metrics, data)
    write_csv(period_dir / "group_mae.csv", group_rows, ["group", "nn_sio2_mae_nm", "nn_tio2_mae_nm", "pinn_sio2_mae_nm", "pinn_tio2_mae_nm"])
    if make_detail_plots:
        plot_group_mae(group_rows, period_dir / "group_mae.png")
        plot_prediction_scatter(nn_metrics, pinn_metrics, period_dir / "prediction_scatter_groups.png")
        plot_reconstruction_residual(args, data, nn_path, pinn_path, period_dir / "reconstruction_with_residual.png")

    summary = {
        "num_periods": data["num_periods"],
        "num_groups": data["num_groups"],
        "num_layers": data["num_layers"],
        "output_dim": data["output_dim"],
        "periods_per_group": data["periods_per_group"],
        "nn_average_mae_nm": nn_metrics["average_mae_nm"],
        "pinn_average_mae_nm": pinn_metrics["average_mae_nm"],
        "nn_max_group_mae_nm": nn_metrics["max_group_mae_nm"],
        "pinn_max_group_mae_nm": pinn_metrics["max_group_mae_nm"],
        "nn_spectrum_mse": nn_metrics["spectrum_mse"],
        "pinn_spectrum_mse": pinn_metrics["spectrum_mse"],
        "nn_training_time_sec": nn_time,
        "pinn_training_time_sec": pinn_time,
    }
    if return_model_rows:
        return summary, metric_rows
    return summary


def run_group_scaling(args):
    """运行不同 num_groups 的分组厚度对比实验。"""
    rows = []
    for num_groups in args.group_counts:
        validate_group_config(args.num_periods, num_groups)
        rows.append(run_experiment(args, num_groups, make_detail_plots=False))

    fieldnames = [
        "num_periods",
        "num_groups",
        "num_layers",
        "output_dim",
        "periods_per_group",
        "nn_average_mae_nm",
        "pinn_average_mae_nm",
        "nn_max_group_mae_nm",
        "pinn_max_group_mae_nm",
        "nn_spectrum_mse",
        "pinn_spectrum_mse",
        "nn_training_time_sec",
        "pinn_training_time_sec",
    ]
    results_dir = Path(args.results_dir)
    write_csv(results_dir / "group_scaling_metrics.csv", rows, fieldnames)
    plot_group_scaling(rows, results_dir / "group_scaling_mae.png", "average_mae_nm")
    plot_group_scaling(rows, results_dir / "group_scaling_spectrum_mse.png", "spectrum_mse")


def run_period_group_grid(args):
    """运行低周期数定位实验：不同 num_periods 和 num_groups 的组合。"""
    rows = []
    for num_periods in args.grid_periods:
        for num_groups in args.grid_groups:
            if num_periods % num_groups != 0:
                print(f"[period-group-grid] skipped num_periods={num_periods}, num_groups={num_groups}: num_periods must be divisible by num_groups.")
                continue
            combo_args = copy.copy(args)
            combo_args.num_periods = num_periods
            _, metric_rows = run_experiment(combo_args, num_groups, make_detail_plots=False, return_model_rows=True)
            for row in metric_rows:
                rows.append(
                    {
                        "num_periods": row["num_periods"],
                        "num_layers": row["num_layers"],
                        "num_groups": row["num_groups"],
                        "output_dim": row["output_dim"],
                        "periods_per_group": row["periods_per_group"],
                        "model": row["model"],
                        "alpha": row["alpha"],
                        "average_mae_nm": row["average_mae_nm"],
                        "max_group_mae_nm": row["max_group_mae_nm"],
                        "spectrum_mse": row["spectrum_mse"],
                        "training_time_sec": row["training_time_sec"],
                        "pred_mean_nm": row["pred_mean_nm"],
                        "pred_std_nm": row["pred_std_nm"],
                        "true_mean_nm": row["true_mean_nm"],
                        "true_std_nm": row["true_std_nm"],
                        "final_train_loss_thickness": row["final_train_loss_thickness"],
                        "final_val_loss_thickness": row["final_val_loss_thickness"],
                    }
                )

    fieldnames = [
        "num_periods",
        "num_layers",
        "num_groups",
        "output_dim",
        "periods_per_group",
        "model",
        "alpha",
        "average_mae_nm",
        "max_group_mae_nm",
        "spectrum_mse",
        "training_time_sec",
        "pred_mean_nm",
        "pred_std_nm",
        "true_mean_nm",
        "true_std_nm",
        "final_train_loss_thickness",
        "final_val_loss_thickness",
    ]
    results_dir = Path(args.results_dir)
    write_csv(results_dir / "period_group_grid_metrics.csv", rows, fieldnames)
    plot_period_group_grid(rows, results_dir / "period_group_grid_mae.png", "average_mae_nm", "平均 MAE (nm)", "低周期数分组厚度定位实验：MAE")
    plot_period_group_grid(rows, results_dir / "period_group_grid_spectrum_mse.png", "spectrum_mse", "光谱 MSE", "低周期数分组厚度定位实验：光谱 MSE")


def main():
    parser = argparse.ArgumentParser(description="运行阶段 4C：周期膜分组厚度反演。")
    parser.add_argument("--results-dir", type=str, default="results/grouped_thickness")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-periods", type=int, default=50)
    parser.add_argument("--num-groups", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sim-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--run-group-scaling", action="store_true")
    parser.add_argument("--group-counts", type=parse_int_list, default=parse_int_list("1,2,5,10,25,50"))
    parser.add_argument("--run-period-group-grid", action="store_true")
    parser.add_argument("--grid-periods", type=parse_int_list, default=parse_int_list("10,20,50"))
    parser.add_argument("--grid-groups", type=parse_int_list, default=parse_int_list("1,2,5,10"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--debug-expansion-only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.debug_expansion_only:
        debug_grouped_expansion(args.num_periods, args.num_groups)
        return

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    if args.run_period_group_grid:
        run_period_group_grid(args)
    elif args.run_group_scaling:
        run_group_scaling(args)
    else:
        validate_group_config(args.num_periods, args.num_groups)
        run_experiment(args, args.num_groups, make_detail_plots=True)

    print("阶段 4C 分组厚度实验完成")
    print(f"结果目录: {args.results_dir}")


if __name__ == "__main__":
    main()
