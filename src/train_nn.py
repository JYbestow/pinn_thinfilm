"""训练普通神经网络：输入反射率光谱 R(lambda)，输出膜厚。"""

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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_split(data_dir, split):
    """读取 train/val/test 的 npz 数据，并转换成 PyTorch 数据集。"""
    data = np.load(Path(data_dir) / f"{split}.npz")
    x = torch.from_numpy(data["spectra"]).float()
    y = torch.from_numpy(data["thickness"]).float()
    return TensorDataset(x, y)


def evaluate_thickness(model, loader, device):
    """计算厚度预测的 MAE 和平均相对误差。"""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).cpu()
            preds.append(pred)
            trues.append(y)
    pred = torch.cat(preds, dim=0)
    true = torch.cat(trues, dim=0)
    # MAE 是平均绝对误差，单位仍然是 nm，用来直观看厚度预测偏差。
    mae = torch.mean(torch.abs(pred - true)).item()
    # 相对误差 = |预测厚度 - 真实厚度| / 真实厚度，最后转成百分比。
    rel = torch.mean(torch.abs(pred - true) / true).item() * 100.0
    return mae, rel


def plot_losses(train_losses, val_losses, output_path):
    """保存训练集和验证集损失曲线。"""
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="训练集")
    plt.plot(val_losses, label="验证集")
    plt.xlabel("训练轮数 Epoch")
    plt.ylabel("归一化膜厚 MSE 损失")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def normalize_thickness(thickness, d_min=50.0, d_max=500.0):
    """把 nm 单位厚度归一化到 [0, 1]，用于训练损失。"""
    return (thickness - d_min) / (d_max - d_min)


def main():
    parser = argparse.ArgumentParser(description="训练普通 NN 膜厚反演模型。")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results/stage1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(load_split(args.data_dir, "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(load_split(args.data_dir, "val"), batch_size=args.batch_size)
    test_loader = DataLoader(load_split(args.data_dir, "test"), batch_size=args.batch_size)

    input_dim = train_loader.dataset.tensors[0].shape[1]
    device = torch.device(args.device)
    model = ThicknessMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val = float("inf")
    for _ in tqdm(range(args.epochs), desc="训练 NN"):
        # 训练阶段：只用厚度标签监督网络。
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            # loss_thickness：厚度监督损失。
            # 这里先把 nm 厚度归一化到 [0, 1]，避免厚度 MSE 数值过大。
            loss = criterion(normalize_thickness(pred), normalize_thickness(y))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
        train_losses.append(epoch_loss / len(train_loader.dataset))

        # 验证阶段：保存验证损失最低的模型。
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += criterion(normalize_thickness(pred), normalize_thickness(y)).item() * x.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), results_dir / "nn_model.pt")

    plot_losses(train_losses, val_losses, results_dir / "nn_loss.png")
    model.load_state_dict(torch.load(results_dir / "nn_model.pt", map_location=device))
    mae, rel = evaluate_thickness(model, test_loader, device)
    print(f"NN 测试集 MAE: {mae:.4f} nm")
    print(f"NN 测试集相对误差: {rel:.4f}%")


if __name__ == "__main__":
    main()
