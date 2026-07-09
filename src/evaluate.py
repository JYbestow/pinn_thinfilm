"""比较训练好的普通 NN 和 PINN 模型。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import add_gaussian_noise
from model import ThicknessMLP
from tmm import single_layer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_loader(spectra, thickness, batch_size=256):
    """把 numpy 数组包装成 PyTorch DataLoader。"""
    x = torch.from_numpy(spectra).float()
    y = torch.from_numpy(thickness).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def load_model(path, input_dim, device):
    """加载训练好的模型权重。"""
    model = ThicknessMLP(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def metrics(model, loader, wavelength, device):
    """计算厚度 MAE、相对误差，以及用预测厚度重构光谱的 MSE。"""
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
    mae = np.mean(np.abs(pred - true))
    rel = np.mean(np.abs(pred - true) / true) * 100.0
    spec_mse = torch.stack(spec_losses).mean().item()
    return pred, true, mae, rel, spec_mse


def plot_scatter(true, pred_nn, pred_pinn, output_path):
    """保存预测膜厚 vs 真实膜厚散点图。"""
    plt.figure(figsize=(5, 5))
    plt.scatter(true, pred_nn, s=8, alpha=0.5, label="NN")
    plt.scatter(true, pred_pinn, s=8, alpha=0.5, label="PINN")
    lims = [true.min(), true.max()]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel("真实膜厚 (nm)")
    plt.ylabel("预测膜厚 (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_spectrum(wavelength, spectrum, recon_nn, recon_pinn, output_path):
    """保存输入光谱和重构光谱对比图。"""
    plt.figure(figsize=(7, 4))
    plt.plot(wavelength, spectrum, label="输入光谱", linewidth=2)
    plt.plot(wavelength, recon_nn, "--", label="NN 重构光谱")
    plt.plot(wavelength, recon_pinn, "--", label="PINN 重构光谱")
    plt.xlabel("波长 (nm)")
    plt.ylabel("反射率")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="评估并比较 NN 和 PINN 模型。")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results/stage1")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    test = np.load(data_dir / "test.npz")
    spectra = test["spectra"].astype(np.float32)
    thickness = test["thickness"].astype(np.float32)
    wavelength_np = np.load(data_dir / "wavelength.npy").astype(np.float32)

    device = torch.device(args.device)
    wavelength = torch.from_numpy(wavelength_np).float().to(device)
    input_dim = spectra.shape[1]
    nn_model = load_model(results_dir / "nn_model.pt", input_dim, device)
    pinn_model = load_model(results_dir / "pinn_model.pt", input_dim, device)

    # 先评估无噪声测试集。
    loader = make_loader(spectra, thickness, args.batch_size)
    pred_nn, true, mae_nn, rel_nn, spec_nn = metrics(nn_model, loader, wavelength, device)
    pred_pinn, _, mae_pinn, rel_pinn, spec_pinn = metrics(pinn_model, loader, wavelength, device)

    print("无噪声测试集")
    print(f"NN   MAE: {mae_nn:.4f} nm, 相对误差: {rel_nn:.4f}%, 光谱 MSE: {spec_nn:.8f}")
    print(f"PINN MAE: {mae_pinn:.4f} nm, 相对误差: {rel_pinn:.4f}%, 光谱 MSE: {spec_pinn:.8f}")

    plot_scatter(true.ravel(), pred_nn.ravel(), pred_pinn.ravel(), results_dir / "thickness_scatter.png")

    # 选取一条测试样本，画输入光谱和两个模型的重构光谱。
    sample_id = 0
    with torch.no_grad():
        x0 = torch.from_numpy(spectra[sample_id : sample_id + 1]).float().to(device)
        d_nn = nn_model(x0)
        d_pinn = pinn_model(x0)
        recon_nn = single_layer_reflectance(wavelength, d_nn).cpu().numpy()[0]
        recon_pinn = single_layer_reflectance(wavelength, d_pinn).cpu().numpy()[0]
    plot_spectrum(wavelength_np, spectra[sample_id], recon_nn, recon_pinn, results_dir / "spectrum_reconstruction.png")

    # 在测试光谱上加入 1%、3%、5% 高斯噪声，比较两个模型的鲁棒性。
    print("\n噪声鲁棒性测试")
    for noise in [0.01, 0.03, 0.05]:
        noisy = add_gaussian_noise(spectra, noise_level=noise, seed=123)
        noisy_loader = make_loader(noisy.astype(np.float32), thickness, args.batch_size)
        _, _, mae_nn_n, rel_nn_n, _ = metrics(nn_model, noisy_loader, wavelength, device)
        _, _, mae_pinn_n, rel_pinn_n, _ = metrics(pinn_model, noisy_loader, wavelength, device)
        print(
            f"{int(noise * 100)}% 噪声 | "
            f"NN MAE {mae_nn_n:.4f} nm, 相对误差 {rel_nn_n:.4f}% | "
            f"PINN MAE {mae_pinn_n:.4f} nm, 相对误差 {rel_pinn_n:.4f}%"
        )


if __name__ == "__main__":
    main()
