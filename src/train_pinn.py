"""训练 PINN：同时使用厚度监督损失和 TMM 光谱重构损失。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import ThicknessMLP
from tmm import single_layer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_split(data_dir, split):
    """读取 train/val/test 的 npz 数据，并转换成 PyTorch 数据集。"""
    data = np.load(Path(data_dir) / f"{split}.npz")
    x = torch.from_numpy(data["spectra"]).float()
    y = torch.from_numpy(data["thickness"]).float()
    return TensorDataset(x, y)


def plot_losses(history, output_path):
    """保存 PINN 的总损失、厚度损失、光谱损失和验证损失曲线。"""
    plt.figure(figsize=(6, 4))
    label_map = {
        "total": "总损失",
        "thickness": "厚度损失",
        "spectrum": "光谱重构损失",
        "val_total": "验证集总损失",
    }
    for key, values in history.items():
        plt.plot(values, label=label_map.get(key, key))
    plt.xlabel("训练轮数 Epoch")
    plt.ylabel("损失值")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def evaluate_pinn(model, loader, wavelength, device):
    """计算 PINN 的厚度误差和光谱重构 MSE。"""
    model.eval()
    preds, trues, spec_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            recon = single_layer_reflectance(wavelength, pred)
            preds.append(pred.cpu())
            trues.append(y)
            spec_losses.append(torch.mean((recon - x) ** 2).cpu())
    pred = torch.cat(preds, dim=0)
    true = torch.cat(trues, dim=0)
    mae = torch.mean(torch.abs(pred - true)).item()
    rel = torch.mean(torch.abs(pred - true) / true).item() * 100.0
    spec_mse = torch.stack(spec_losses).mean().item()
    return mae, rel, spec_mse


def normalize_thickness(thickness, d_min=50.0, d_max=500.0):
    """把 nm 单位厚度归一化到 [0, 1]，用于训练损失。"""
    return (thickness - d_min) / (d_max - d_min)


def main():
    parser = argparse.ArgumentParser(description="训练 PINN 膜厚反演模型。")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results/stage1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(load_split(args.data_dir, "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(load_split(args.data_dir, "val"), batch_size=args.batch_size)
    test_loader = DataLoader(load_split(args.data_dir, "test"), batch_size=args.batch_size)

    device = torch.device(args.device)
    wavelength = torch.from_numpy(np.load(Path(args.data_dir) / "wavelength.npy")).float().to(device)
    input_dim = train_loader.dataset.tensors[0].shape[1]
    model = ThicknessMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    history = {"total": [], "thickness": [], "spectrum": [], "val_total": []}
    best_val = float("inf")
    for _ in tqdm(range(args.epochs), desc="训练 PINN"):
        model.train()
        sum_total = sum_thick = sum_spec = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            # 网络先根据输入光谱预测膜厚，再用 TMM 把膜厚正向重构为光谱。
            pred = model(x)
            recon = single_layer_reflectance(wavelength, pred)

            # loss_thick：厚度监督损失，在归一化厚度 [0, 1] 上计算。
            loss_thick = criterion(normalize_thickness(pred), normalize_thickness(y))
            # loss_spec：光谱重构损失，让 TMM(d_pred) 得到的 R_recon 接近输入 R_input。
            loss_spec = criterion(recon, x)
            # alpha 控制物理光谱损失的权重：
            # alpha 越大，训练越强调“预测厚度经过 TMM 后能重构输入光谱”。
            loss = loss_thick + args.alpha * loss_spec
            loss.backward()
            optimizer.step()

            sum_total += loss.item() * x.size(0)
            sum_thick += loss_thick.item() * x.size(0)
            sum_spec += loss_spec.item() * x.size(0)

        n_train = len(train_loader.dataset)
        history["total"].append(sum_total / n_train)
        history["thickness"].append(sum_thick / n_train)
        history["spectrum"].append(sum_spec / n_train)

        # 验证阶段也使用同样的总损失选择最优模型。
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                recon = single_layer_reflectance(wavelength, pred)
                val_thick = criterion(normalize_thickness(pred), normalize_thickness(y))
                # 验证集总损失和训练集保持一致，便于选择最优 PINN 权重。
                val_total += (val_thick + args.alpha * criterion(recon, x)).item() * x.size(0)
        val_total /= len(val_loader.dataset)
        history["val_total"].append(val_total)
        if val_total < best_val:
            best_val = val_total
            torch.save(model.state_dict(), results_dir / "pinn_model.pt")

    plot_losses(history, results_dir / "pinn_loss.png")
    model.load_state_dict(torch.load(results_dir / "pinn_model.pt", map_location=device))
    mae, rel, spec_mse = evaluate_pinn(model, test_loader, wavelength, device)
    print(f"PINN 测试集 MAE: {mae:.4f} nm")
    print(f"PINN 测试集相对误差: {rel:.4f}%")
    print(f"PINN 光谱重构 MSE: {spec_mse:.8f}")


if __name__ == "__main__":
    main()
