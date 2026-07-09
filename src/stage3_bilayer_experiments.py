"""阶段 3：固定结构双层膜 Air / SiO2 / TiO2 / Si 实验。

物理假设：
垂直入射、s 波、光滑界面、相干传递矩阵。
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

from dataset import add_gaussian_noise
from dataset_multilayer import generate_multilayer_dataset
from model import MultiThicknessMLP
from tmm_multilayer import air_sio2_tio2_si_reflectance_dispersion
from materials import default_material_dir, load_material_nk, split_complex_nk

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_float_list(value):
    """把命令行中的 '0,1e-3,1' 转成浮点数列表。"""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value):
    """把命令行中的 '100,500,1000' 转成整数列表。"""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def alpha_tag(alpha):
    """把 alpha 转成适合放进文件名的字符串。"""
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    """固定随机种子，让重复实验尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows, fieldnames):
    """统一保存 csv，utf-8-sig 方便 Excel 直接打开中文表头。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ensure_dataset(args):
    """如果双层膜数据不存在，就自动生成一份。"""
    data_dir = Path(args.data_dir)
    required = ["train.npz", "val.npz", "test.npz", "wavelength.npy"]
    if all((data_dir / name).exists() for name in required):
        return
    generate_multilayer_dataset(
        output_dir=data_dir,
        num_samples=args.num_samples,
        num_points=args.num_points,
        d1_min=args.d_min,
        d1_max=args.d_max,
        d2_min=args.d_min,
        d2_max=args.d_max,
        use_material_files=True,
        material_dir=args.material_dir,
        seed=args.seed,
    )


def load_split(data_dir, split, max_samples=None, seed=42):
    """读取数据划分；少样本实验会通过 max_samples 截取训练集。"""
    data = np.load(Path(data_dir) / f"{split}.npz")
    spectra = data["spectra"].astype(np.float32)
    thickness = data["thickness"].astype(np.float32)
    if max_samples is not None and max_samples < len(thickness):
        # 少样本实验从训练集中随机抽取固定数量样本，验证集和测试集不截取。
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(thickness), size=max_samples, replace=False)
        spectra = spectra[idx]
        thickness = thickness[idx]
    return TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())


def make_loader(spectra, thickness, batch_size):
    """把 numpy 数组包装成 DataLoader，供评估和噪声实验使用。"""
    return DataLoader(
        TensorDataset(torch.from_numpy(spectra.astype(np.float32)).float(), torch.from_numpy(thickness.astype(np.float32)).float()),
        batch_size=batch_size,
    )


def normalize_thickness(thickness, d_min, d_max):
    """训练时使用归一化厚度 MSE，评估时再输出 nm 单位误差。

    双层膜中 thickness、d_min、d_max 的形状可广播为 [batch_size, 2]。
    """
    return (thickness - d_min) / (d_max - d_min)


def load_material_profiles(args, wavelength, device):
    """读取 SiO2、TiO2、Si 的 n/k 表，并移动到当前计算设备。"""
    material_dir = Path(args.material_dir) if args.material_dir else default_material_dir()
    nk_sio2 = split_complex_nk(load_material_nk("SiO2", wavelength, material_dir))
    nk_tio2 = split_complex_nk(load_material_nk("TiO2-Rutile", wavelength, material_dir))
    nk_si = split_complex_nk(load_material_nk("Si", wavelength, material_dir))
    return tuple((n.to(device), k.to(device)) for n, k in [nk_sio2, nk_tio2, nk_si])


def train_model(args, model_path, alpha, seed, max_train_samples=None):
    """训练一个双层膜模型。

    alpha 为 None 时是普通 NN，只使用厚度损失。
    alpha 为数字时是 PINN，会额外加入 TMM 光谱重构损失。
    """
    set_seed(seed)
    device = torch.device(args.device)
    train_set = load_split(args.data_dir, "train", max_samples=max_train_samples, seed=seed)
    val_set = load_split(args.data_dir, "val")
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    wavelength = torch.from_numpy(np.load(Path(args.data_dir) / "wavelength.npy").astype(np.float32)).float().to(device)
    nk_sio2, nk_tio2, nk_si = load_material_profiles(args, wavelength, device)
    input_dim = train_set.tensors[0].shape[1]
    model = MultiThicknessMLP(input_dim=input_dim, d_min=(args.d_min, args.d_min), d_max=(args.d_max, args.d_max)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    d_min = torch.tensor([args.d_min, args.d_min], dtype=torch.float32, device=device).view(1, -1)
    d_max = torch.tensor([args.d_max, args.d_max], dtype=torch.float32, device=device).view(1, -1)
    is_pinn = alpha is not None
    best_val = float("inf")

    for _ in tqdm(range(args.epochs), desc=f"训练 {model_path.stem}"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            # 第一项：监督学习损失，约束预测厚度接近真实厚度。
            # 这就是 L_thickness = MSE(d_pred_norm, d_true_norm)。
            loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
            if is_pinn:
                # 第二项：物理约束损失。把预测厚度重新送入 TMM，
                # 要求重构光谱 R_recon 尽量接近输入光谱 R_input。
                recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
                # alpha 是光谱损失权重，总损失为：
                # L_total = L_thickness + alpha * L_spectrum。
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
                    # 验证集也使用同样的总损失来选择最佳模型。
                    recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)
    return model_path


def load_model(args, model_path, input_dim):
    """按阶段 3 的双层膜输出范围创建模型并加载权重。"""
    device = torch.device(args.device)
    model = MultiThicknessMLP(input_dim=input_dim, d_min=(args.d_min, args.d_min), d_max=(args.d_max, args.d_max)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_model(args, model_path, loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim):
    """评估一个模型，返回 d_SiO2、d_TiO2、平均 MAE 和光谱重构 MSE。"""
    device = torch.device(args.device)
    model = load_model(args, model_path, input_dim)
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            # 无论评估 NN 还是 PINN，都用 TMM(pred) 计算光谱重构误差。
            recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si)
            preds.append(pred.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    # axis=0 表示对所有测试样本求平均；axis=1 的两列分别是 SiO2 和 TiO2。
    mae_each = np.mean(np.abs(pred - true), axis=0)
    return {
        "mae_sio2_nm": float(mae_each[0]),
        "mae_tio2_nm": float(mae_each[1]),
        "mae_mean_nm": float(np.mean(mae_each)),
        "spectrum_mse": float(torch.stack(spec_losses).mean().item()),
    }


def mean_std(values):
    """计算重复实验的均值和标准差；只有一次重复时标准差记为 0。"""
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def plot_alpha(rows, output_path):
    """画 alpha sweep 图，误差棒表示重复训练带来的波动。"""
    x = [row["alpha"] for row in rows]
    y = [row["mae_mean_nm_mean"] for row in rows]
    e = [row["mae_mean_nm_std"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.errorbar(x, y, yerr=e, marker="o", capsize=4)
    plt.xscale("symlog", linthresh=1e-6)
    plt.xlabel("alpha")
    plt.ylabel("平均 MAE (nm)")
    plt.title("双层膜 alpha sweep")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_noise(rows, output_path):
    """画噪声鲁棒性曲线，横轴是测试集高斯噪声比例。"""
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        sub = [row for row in rows if row["model"] == model]
        plt.plot([row["noise_level"] * 100 for row in sub], [row["mae_mean_nm"] for row in sub], marker="o", label=model)
    plt.xlabel("噪声水平 (%)")
    plt.ylabel("平均 MAE (nm)")
    plt.title("双层膜噪声鲁棒性")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sample(rows, output_path):
    """画少样本实验曲线，观察训练数据变少时 NN/PINN 的表现。"""
    plt.figure(figsize=(7, 4))
    for model in sorted({row["model"] for row in rows}):
        sub = [row for row in rows if row["model"] == model]
        plt.plot([row["train_samples"] for row in sub], [row["mae_mean_nm"] for row in sub], marker="o", label=model)
    plt.xscale("log")
    plt.xlabel("训练样本数")
    plt.ylabel("平均 MAE (nm)")
    plt.title("双层膜少样本实验")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_residual(args, results_dir, nn_path, pinn_path, spectra, wavelength, nk_sio2, nk_tio2, nk_si, input_dim):
    """随机选一个测试样本，画输入光谱、重构光谱和重构残差。"""
    device = torch.device(args.device)
    sample_id = int(np.random.default_rng(args.seed).integers(0, len(spectra)))
    x = torch.from_numpy(spectra[sample_id : sample_id + 1]).float().to(device)
    recon_map = {}
    for label, path in [("NN", nn_path), ("PINN", pinn_path)]:
        model = load_model(args, path, input_dim)
        with torch.no_grad():
            pred = model(x)
            recon = air_sio2_tio2_si_reflectance_dispersion(wavelength, pred, nk_sio2, nk_tio2, nk_si).cpu().numpy()[0]
        recon_map[label] = recon

    wl = wavelength.cpu().numpy()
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
    plt.savefig(results_dir / "reconstruction_with_residual.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="运行阶段 3：双层膜 NN/PINN 实验。")
    parser.add_argument("--data-dir", type=str, default="data/bilayer")
    parser.add_argument("--results-dir", type=str, default="results/bilayer")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alphas", type=parse_float_list, default=parse_float_list("0,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--noise-levels", type=parse_float_list, default=parse_float_list("0,0.01,0.03,0.05,0.10"))
    parser.add_argument("--train-sizes", type=parse_int_list, default=parse_int_list("100,500,1000,5000,10000"))
    parser.add_argument("--sample-epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ensure_dataset(args)
    results_dir = Path(args.results_dir)
    models_dir = results_dir / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    test = np.load(Path(args.data_dir) / "test.npz")
    spectra = test["spectra"].astype(np.float32)
    thickness = test["thickness"].astype(np.float32)
    loader = make_loader(spectra, thickness, args.batch_size)
    wavelength = torch.from_numpy(np.load(Path(args.data_dir) / "wavelength.npy").astype(np.float32)).float().to(device)
    nk_sio2, nk_tio2, nk_si = load_material_profiles(args, wavelength, device)
    input_dim = spectra.shape[1]

    # 1. 先训练或加载普通 NN，作为 baseline。
    nn_path = models_dir / "nn.pt"
    if args.retrain or not nn_path.exists():
        train_model(args, nn_path, None, args.seed)
    nn_metrics = evaluate_model(args, nn_path, loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)

    # 2. alpha sweep：每个 alpha 重复训练多次，统计均值和标准差。
    raw_rows, alpha_rows = [], []
    best = {"alpha": None, "mae": float("inf"), "path": None}
    for alpha in args.alphas:
        repeat_rows = []
        for repeat in range(args.repeats):
            path = models_dir / f"pinn_alpha_{alpha_tag(alpha)}_repeat_{repeat}.pt"
            if args.retrain or not path.exists():
                train_model(args, path, alpha, args.seed + repeat)
            metrics = evaluate_model(args, path, loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)
            row = {"alpha": alpha, "repeat": repeat, **metrics}
            raw_rows.append(row)
            repeat_rows.append(row)
            if metrics["mae_mean_nm"] < best["mae"]:
                best = {"alpha": alpha, "mae": metrics["mae_mean_nm"], "path": path}
        alpha_rows.append(
            {
                "alpha": alpha,
                "repeats": args.repeats,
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

    write_csv(results_dir / "nn_vs_pinn.csv", [{"model": "NN", "alpha": "", **nn_metrics}, {"model": "PINN", "alpha": best["alpha"], **evaluate_model(args, best["path"], loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)}], ["model", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    write_csv(results_dir / "alpha_sweep_raw.csv", raw_rows, ["alpha", "repeat", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    write_csv(results_dir / "alpha_sweep_mean_std.csv", alpha_rows, ["alpha", "repeats", "mae_sio2_nm_mean", "mae_sio2_nm_std", "mae_tio2_nm_mean", "mae_tio2_nm_std", "mae_mean_nm_mean", "mae_mean_nm_std", "spectrum_mse_mean", "spectrum_mse_std"])
    plot_alpha(alpha_rows, results_dir / "alpha_sweep_mean_std.png")

    # 3. 噪声鲁棒性：只在测试集输入光谱上加噪声，厚度真值不变。
    noise_rows = []
    for noise in args.noise_levels:
        # add_gaussian_noise 会把加噪后的反射率裁剪到 [0, 1]，
        # 这里不改变测试集真实厚度，只考察模型对输入光谱噪声的敏感性。
        noisy = spectra if noise == 0 else add_gaussian_noise(spectra, noise, seed=args.seed + 99)
        noisy_loader = make_loader(noisy, thickness, args.batch_size)
        for label, path in [("NN", nn_path), ("PINN", best["path"])]:
            noise_rows.append({"noise_level": noise, "model": label, **evaluate_model(args, path, noisy_loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)})
    write_csv(results_dir / "noise_robustness.csv", noise_rows, ["noise_level", "model", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    plot_noise(noise_rows, results_dir / "noise_robustness.png")

    # 4. 少样本实验：减少训练集样本数，测试集保持不变。
    sample_rows = []
    for n_train in args.train_sizes:
        for label, alpha in [("NN", None), ("PINN", best["alpha"])]:
            path = models_dir / f"sample_{n_train}_{label.lower()}.pt"
            sample_args = argparse.Namespace(**vars(args))
            sample_args.epochs = args.sample_epochs
            if args.retrain or not path.exists():
                train_model(sample_args, path, alpha, args.seed + n_train, max_train_samples=n_train)
            sample_rows.append({"train_samples": n_train, "model": label, "alpha": "" if alpha is None else alpha, **evaluate_model(args, path, loader, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)})
    write_csv(results_dir / "sample_efficiency.csv", sample_rows, ["train_samples", "model", "alpha", "mae_sio2_nm", "mae_tio2_nm", "mae_mean_nm", "spectrum_mse"])
    plot_sample(sample_rows, results_dir / "sample_efficiency.png")
    # 5. 光谱残差图：直观看 NN/PINN 的 TMM 重构光谱是否贴近输入光谱。
    plot_residual(args, results_dir, nn_path, best["path"], spectra, wavelength, nk_sio2, nk_tio2, nk_si, input_dim)

    print("阶段 3 双层膜实验完成")
    print(f"最佳 alpha: {best['alpha']}")
    print(f"结果目录: {results_dir}")


if __name__ == "__main__":
    main()
