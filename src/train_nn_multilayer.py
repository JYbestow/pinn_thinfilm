"""训练 Air / SiO2 / TiO2 / Si 双层膜普通 NN。"""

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

from model import MultiThicknessMLP

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_split(data_dir, split):
    """读取 train/val/test 划分，并转成 PyTorch Dataset。"""
    data = np.load(Path(data_dir) / f"{split}.npz")
    x = torch.from_numpy(data["spectra"]).float()
    y = torch.from_numpy(data["thickness"]).float()
    return TensorDataset(x, y)


def normalize_thickness(thickness, d_min, d_max):
    """把 nm 厚度归一化到 0-1，避免厚度 MSE 数值过大。

    thickness、d_min、d_max 都按层排列，例如双层膜形状是 [batch_size, 2]。
    """
    return (thickness - d_min) / (d_max - d_min)


def evaluate(model, loader, device):
    """在测试集上计算每一层膜厚 MAE，以及两层平均 MAE。"""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).cpu()
            preds.append(pred)
            trues.append(y)
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    # 每一列对应一层膜，因此 axis=0 是对测试集样本求平均，
    # 得到 [d_SiO2_MAE, d_TiO2_MAE]。
    mae_each = np.mean(np.abs(pred - true), axis=0)
    mae_mean = float(np.mean(mae_each))
    return mae_each, mae_mean


def main():
    parser = argparse.ArgumentParser(description="训练双层膜普通 NN。")
    parser.add_argument("--data-dir", type=str, default="data/bilayer")
    parser.add_argument("--results-dir", type=str, default="results/bilayer/nn_baseline")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d1-min", type=float, default=50.0)
    parser.add_argument("--d1-max", type=float, default=500.0)
    parser.add_argument("--d2-min", type=float, default=50.0)
    parser.add_argument("--d2-max", type=float, default=500.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_loader = DataLoader(load_split(args.data_dir, "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(load_split(args.data_dir, "val"), batch_size=args.batch_size)
    test_loader = DataLoader(load_split(args.data_dir, "test"), batch_size=args.batch_size)

    # d_min/d_max 是两层膜各自的厚度范围，顺序必须和标签 [d_SiO2, d_TiO2] 一致。
    d_min = torch.tensor([args.d1_min, args.d2_min], dtype=torch.float32, device=device).view(1, -1)
    d_max = torch.tensor([args.d1_max, args.d2_max], dtype=torch.float32, device=device).view(1, -1)
    input_dim = train_loader.dataset.tensors[0].shape[1]
    # MultiThicknessMLP 输出两个厚度：[d_SiO2, d_TiO2]。
    model = MultiThicknessMLP(input_dim=input_dim, d_min=(args.d1_min, args.d2_min), d_max=(args.d1_max, args.d2_max)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []
    best_val = float("inf")

    for _ in tqdm(range(args.epochs), desc="训练双层膜 NN"):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            # 训练损失使用归一化厚度 MSE；评估时仍然看 nm 单位下的 MAE。
            # 普通 NN 只包含这一项：L = L_thickness。
            loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_losses.append(train_loss / len(train_loader.dataset))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
                val_loss += loss.item() * x.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            # 保存验证集损失最小的模型，而不是最后一个 epoch 的模型。
            torch.save(model.state_dict(), results_dir / "nn_multilayer.pt")

    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="训练集")
    plt.plot(val_losses, label="验证集")
    plt.xlabel("训练轮数 Epoch")
    plt.ylabel("归一化厚度 MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "nn_multilayer_loss.png", dpi=200)
    plt.close()

    model.load_state_dict(torch.load(results_dir / "nn_multilayer.pt", map_location=device))
    mae_each, mae_mean = evaluate(model, test_loader, device)
    print(f"d_SiO2 MAE: {mae_each[0]:.4f} nm")
    print(f"d_TiO2 MAE: {mae_each[1]:.4f} nm")
    print(f"平均 MAE: {mae_mean:.4f} nm")


if __name__ == "__main__":
    main()
