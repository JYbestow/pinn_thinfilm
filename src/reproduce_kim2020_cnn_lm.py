"""Kim (2020) 两层薄膜 CNN 初值 + 有界 LM 精修流程复现。

重要说明：本文复现的是“CNN 提供非线性拟合初值”的方法流程。
原论文材料为 SiNx / a-Si / Cu。默认材料表来自项目冻结的
``materials/refractiveindex_v1`` 快照；其中 Si3N4 与 a-Si:H 的来源页是可追溯的
候选，实际沉积工艺数据到位后必须复核，不能宣称为原试样的严格材料复现。
给完全初学者的总览：

1. 给定两层膜厚，用 TMM（传输矩阵法）计算它会产生什么反射光谱；这就是训练数据。
2. CNN 学习“反射光谱 -> 两层厚度”的快速近似映射，输出只作为物理拟合的初值。
3. LM 精修不看真实厚度，而是反复调用 TMM：调整厚度，让计算光谱更接近输入光谱。
4. 真实厚度只在合成数据实验结束后用来计算 MAE，绝不传入 LM 优化目标。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from torch.utils.data import DataLoader, TensorDataset

from materials import interpolate_nk
from tmm_numpy_independent import reflectance_normal_incidence_numpy
from tmm_torch_differentiable import reflectance_normal_incidence_torch


def write_json(path: Path, value: dict) -> None:
    # JSON 是便于人和监控程序读取的小型文本状态文件，不参与训练。
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class ThicknessRange:
    """两个待反演膜层的独立合法厚度范围，单位均为 nm。"""
    top_min: float
    top_max: float
    lower_min: float
    lower_max: float

    def as_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([self.top_min, self.lower_min], dtype=np.float64),
            np.asarray([self.top_max, self.lower_max], dtype=np.float64),
        )


class PaperCNNInitialiser(nn.Module):
    """论文图3对应的紧凑 1D CNN。

    输入为 [B, 1, 300] 反射率；两次 1D 卷积和 2 倍最大池化后，
    300 个采样点会变为 75 个采样点，得到 64 x 75 = 4800 个特征。
    这里把膜厚当作连续数值，使用 MSE 回归损失。论文可读文本没有明确公开损失函数，
    因而不能断言它使用交叉熵；若将厚度先离散成类别，才可以改用交叉熵分类。
    """
    def __init__(self, num_points: int, bounds: ThicknessRange) -> None:
        super().__init__()
        if num_points % 4 != 0:
            raise ValueError("num_points 必须能被 4 整除，以保持两次池化后的展平尺寸明确。")
        self.features = nn.Sequential(
            # 第一个卷积层：从 1 个输入通道提取 32 个局部特征通道，kernel_size=3, padding=1 保持长度不变。
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            # 激活函数：ReLU 引入非线性；inplace=True 可减少内存开销。
            nn.ReLU(inplace=True),
            # 第一个下采样层：最大池化将长度缩减为一半，保留局部最强响应。
            nn.MaxPool1d(kernel_size=2, stride=2),
            # 第二个卷积层：进一步从 32 通道提取 64 个更高层次特征。
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 第二个下采样层：再次将长度缩减为一半，最终得到 64 × (num_points/4) 特征。
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        # 全连接回归层：将卷积特征展平后映射到两个连续厚度值。
        self.regressor = nn.Linear(64 * (num_points // 4), 2)
        self.register_buffer("low", torch.tensor([bounds.top_min, bounds.lower_min], dtype=torch.float32))
        self.register_buffer("span", torch.tensor([bounds.top_max - bounds.top_min, bounds.lower_max - bounds.lower_min], dtype=torch.float32))

    def forward(self, reflectance: torch.Tensor) -> torch.Tensor:
        # reflectance 的形状是 [批大小, 1, 300]：
        # 一条光谱相当于 300 个按波长排列的反射率数字，1 表示只有一个输入通道。
        raw = self.regressor(self.features(reflectance).flatten(1))
        # 卷积层输出的是许多局部光谱特征；flatten 将它们排成一长列，再由全连接层
        # 综合判断两层厚度。Sigmoid 映射保证初值落在物理允许范围内，而不是任意数字。
        return self.low + self.span * torch.sigmoid(raw)


def material_profiles(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """从正 extinction coefficient ``k`` 的材料表构造 TMM 所需复折射率。

    本项目的特征矩阵采用 ``exp(+i ωt)`` 约定；在该约定下，有吸收的
    前向波应使用 N = n - i k。材料文件仍保持常见的正 k 记录方式，转换只
    在这里发生，避免把 ``n + i k`` 直接传入而产生非物理的反射率放大。
    """
    material_dir = Path(args.material_dir)
    names = [args.top_material, args.lower_material, args.substrate_material]
    missing = [str(material_dir / name) for name in names if not (material_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "缺少论文复现所需材料文件：" + ", ".join(missing) +
            "。请补充三列 wavelength_nm, n, k 文件后再运行正式复现；"
            "--smoke 只用于现有材料的代码链路检查。"
        )
    wavelength = torch.linspace(args.wavelength_min, args.wavelength_max, args.num_points, device=device)
    profiles = [torch.ones_like(wavelength, dtype=torch.complex64)]
    for name in names:
        n, k = interpolate_nk(material_dir / name, wavelength)
        profiles.append(n.to(device).to(torch.complex64) - 1j * k.to(device).to(torch.complex64))
    profile_torch = torch.stack(profiles)
    return wavelength, profile_torch, profile_torch.detach().cpu().numpy().astype(np.complex128)


def generate_grid_dataset(args: argparse.Namespace, bounds: ThicknessRange, wavelength: torch.Tensor, profiles: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """按论文思路在二维厚度网格上生成理论反射率和对应连续厚度标签。

    例如上层 300 nm、下层 150 nm 是一条样本；每一条样本都由 TMM 算出 300 个反射率。
    这里的厚度是已知标签，仅用于教 CNN 学习，真实测量时不会知道它。
    """
    top = np.arange(bounds.top_min, bounds.top_max + 0.5 * args.grid_step, args.grid_step, dtype=np.float32)
    lower = np.arange(bounds.lower_min, bounds.lower_max + 0.5 * args.grid_step, args.grid_step, dtype=np.float32)
    d1, d2 = np.meshgrid(top, lower, indexing="ij")
    thickness = np.stack([d1.ravel(), d2.ravel()], axis=1).astype(np.float32)
    spectra = []
    for start in range(0, len(thickness), args.sim_batch_size):
        # 为避免一次把所有结构放入显存，分小批调用可微 TMM；这里不需要梯度，
        # 因为此阶段只是在“造题目”，不是训练网络。
        d = torch.from_numpy(thickness[start:start + args.sim_batch_size]).to(device)
        with torch.no_grad():
            spectra.append(reflectance_normal_incidence_torch(wavelength, d, profiles).cpu())
    return torch.cat(spectra)[:, None].float(), torch.from_numpy(thickness)


def generate_continuous_evaluation_dataset(args: argparse.Namespace, bounds: ThicknessRange, wavelength: torch.Tensor, profiles: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """生成不落在 1 nm 训练网格上的连续厚度样本，仅用于合成诊断。"""
    rng = np.random.default_rng(args.seed + 1)
    thickness = np.column_stack([
        rng.uniform(bounds.top_min + 0.13, bounds.top_max - 0.13, args.eval_samples),
        rng.uniform(bounds.lower_min + 0.17, bounds.lower_max - 0.17, args.eval_samples),
    ]).astype(np.float32)
    spectra = []
    for start in range(0, len(thickness), args.sim_batch_size):
        d = torch.from_numpy(thickness[start:start + args.sim_batch_size]).to(device)
        with torch.no_grad():
            spectra.append(reflectance_normal_incidence_torch(wavelength, d, profiles).cpu())
    return torch.cat(spectra)[:, None].float(), torch.from_numpy(thickness)


def update_runtime_status(root: Path, phase: str, epoch: int, total_epochs: int, metric: float | None = None) -> None:
    """按训练进度写入可检查状态；不参与模型计算。"""
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload = {"phase": phase, "epoch": epoch, "total_epochs": total_epochs, "time": now}
    if metric is not None:
        payload["metric"] = metric
    write_json(root / "heartbeat.json", payload)
    write_json(root / "run_state.json", payload)


def split_dataset(x: torch.Tensor, y: torch.Tensor, seed: int) -> tuple[torch.Tensor, ...]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_train = int(.8 * len(x))
    n_val = int(.1 * len(x))
    return tuple(item[order[idx]] for idx in (slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, None)) for item in (x, y))


def refine_lm(initial_nm: np.ndarray, target_r: np.ndarray, wavelength: np.ndarray, n_profiles: np.ndarray, bounds: ThicknessRange, half_width_nm: float) -> tuple[np.ndarray, float]:
    """只利用 CNN 初值和观测光谱的有界最小二乘精修；不访问真实膜厚。"""
    global_low, global_high = bounds.as_bounds()
    low = np.maximum(global_low, initial_nm - half_width_nm)
    high = np.minimum(global_high, initial_nm + half_width_nm)
    # 当初值恰在边界时，保证 least_squares 仍有一个非零可行区间。
    high = np.maximum(high, low + 1e-5)

    def residual(d: np.ndarray) -> np.ndarray:
        # least_squares 会尝试不同 d；残差就是“该 d 的 TMM 光谱 - 实际输入光谱”。
        # 它会自动朝着使整条残差更小的方向更新 d。
        return reflectance_normal_incidence_numpy(wavelength, d[None], n_profiles)[0] - target_r

    result = least_squares(residual, x0=np.clip(initial_nm, low, high), bounds=(low, high), method="trf")
    return result.x.astype(np.float32), float(np.mean(result.fun ** 2))


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    error = pred - true
    return {
        "mae_nm": float(np.mean(np.abs(error))),
        "rmse_nm": float(np.sqrt(np.mean(error ** 2))),
        "top_mae_nm": float(np.mean(np.abs(error[:, 0]))),
        "lower_mae_nm": float(np.mean(np.abs(error[:, 1]))),
        "all_within_5nm": float(np.mean(np.max(np.abs(error), axis=1) < 5)),
        "all_within_10nm": float(np.mean(np.max(np.abs(error), axis=1) < 10)),
    }


def plot_predictions(root: Path, initial: np.ndarray, refined: np.ndarray, true: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, pred, title in zip(axes, (initial, refined), ("CNN 初值", "CNN 初值 + 有界 LM 精修")):
        axis.scatter(true[:, 0], pred[:, 0], s=8, alpha=.55, label="上层")
        axis.scatter(true[:, 1], pred[:, 1], s=8, alpha=.55, label="下层")
        low, high = min(true.min(), pred.min()), max(true.max(), pred.max())
        axis.plot([low, high], [low, high], "k--", linewidth=1)
        axis.set_xlabel("真实厚度 / nm")
        axis.set_ylabel("预测厚度 / nm")
        axis.set_title(title)
        axis.legend()
    fig.tight_layout()
    fig.savefig(root / "cnn_vs_lm_scatter.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kim 2020 CNN initialisation + bounded LM reproduction")
    parser.add_argument("--results-dir", default="results/kim2020_cnn_lm_reproduction_v1")
    parser.add_argument("--material-dir", default="materials/refractiveindex_v1")
    parser.add_argument("--top-material", default="Si3N4_Luke.txt")
    parser.add_argument("--lower-material", default="aSi_Franta.txt")
    parser.add_argument("--substrate-material", default="Cu_Johnson.txt")
    parser.add_argument("--wavelength-min", type=float, default=430.0)
    parser.add_argument("--wavelength-max", type=float, default=750.0)
    parser.add_argument("--num-points", type=int, default=300)
    parser.add_argument("--top-min", type=float, default=300.0)
    parser.add_argument("--top-max", type=float, default=600.0)
    parser.add_argument("--lower-min", type=float, default=150.0)
    parser.add_argument("--lower-max", type=float, default=300.0)
    parser.add_argument("--grid-step", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lm-half-width-nm", type=float, default=40.0)
    parser.add_argument("--lm-samples", type=int, default=200)
    parser.add_argument("--eval-samples", type=int, default=200)
    parser.add_argument("--paper-protocol", action="store_true", help="采用 10000 epoch、全网格训练与100个连续厚度诊断样本")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu-resident-train", action="store_true", help="仅将训练张量常驻显存，训练语义不变")
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    if args.smoke:
        # 仅缩小数据规模；仍使用同一份冻结材料快照，避免 smoke 与正式来源不一致。
        args.top_material, args.lower_material, args.substrate_material = (
            "SiO2_Malitson.txt", "TiO2_Devore_o.txt", "Si_Green_2008.txt"
        )
        args.wavelength_min, args.wavelength_max, args.num_points = 430., 750., 300
        args.top_min, args.top_max, args.lower_min, args.lower_max = 300., 320., 150., 170.
        args.grid_step, args.epochs, args.lm_samples, args.batch_size = 5., 1, 4, 8
        args.eval_samples = 4
    if args.paper_protocol:
        # 论文训练数据使用完整 1 nm 网格并训练 10000 epoch；连续样本只用于本项目的
        # 合成诊断，不能冒充论文中的 100 个实测位置。
        if args.epochs == 200:
            args.epochs = 10000
        if args.eval_samples == 200:
            args.eval_samples = 100
        if args.lm_samples == 200:
            args.lm_samples = 100
        args.gpu_resident_train = True

    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        # 输入尺寸固定为 [batch, 1, 300]，允许 cuDNN 选择更快的等价卷积实现。
        torch.backends.cudnn.benchmark = True
    bounds = ThicknessRange(args.top_min, args.top_max, args.lower_min, args.lower_max)
    set_seed(args.seed)
    # -------- 第一步：准备“光谱题库” --------
    # wavelength 是 300 个波长；profiles 保存每种材料在这些波长上的复折射率 n + i*k。
    wavelength, profiles, profiles_np = material_profiles(args, device)
    x, y = generate_grid_dataset(args, bounds, wavelength, profiles, device)
    if args.paper_protocol:
        x_train, y_train = x, y
        x_test, y_test = generate_continuous_evaluation_dataset(args, bounds, wavelength, profiles, device)
        x_val = y_val = None
    else:
        x_train, y_train, x_val, y_val, x_test, y_test = split_dataset(x, y, args.seed)

    # -------- 第二步：建立 CNN --------
    # 参数一开始是随机的；训练就是不断微调这些参数，让预测厚度靠近已知训练标签。
    model = PaperCNNInitialiser(args.num_points, bounds).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = None
    x_train_device = y_train_device = None
    if args.gpu_resident_train and device.type == "cuda":
        # 45,451 × 300 个 float32 约 52 MiB，远小于本机显存；避免每个 batch 的主机传输。
        x_train_device = x_train.to(device)
        y_train_device = y_train.to(device)
    else:
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True, num_workers=0)
    best_state, best_val, history = None, float("inf"), []
    start_epoch = 0
    resume_path = root / "training_resume.pt"
    if args.resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val = float(checkpoint["best_metric"])
        history = checkpoint["history"]
        print(f"resume_from_epoch={start_epoch}", flush=True)
    start = time.perf_counter()
    update_runtime_status(root, "cnn_training", start_epoch, args.epochs)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        if x_train_device is not None:
            order = torch.randperm(len(x_train_device), device=device)
            batches = ((x_train_device[order[start:start + args.batch_size]], y_train_device[order[start:start + args.batch_size]])
                       for start in range(0, len(order), args.batch_size))
        else:
            batches = ((xb.to(device), yb.to(device)) for xb, yb in loader)
        for xb, yb in batches:
            # 一次训练步骤的三件事：
            # (1) CNN 根据光谱 xb 猜厚度；(2) MSE 衡量猜测与标签 yb 的平方误差；
            # (3) backward 计算每个参数该往哪个方向改，optimizer.step 真正更新参数。
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(xb) - yb) ** 2)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(xb)
            train_count += len(xb)
        model.eval()
        train_loss = train_loss_sum / train_count
        if args.paper_protocol:
            selection_metric = train_loss
            history.append({"epoch": epoch + 1, "training_mse_nm2": train_loss})
        else:
            with torch.no_grad():
                val_loss = torch.mean((model(x_val.to(device)) - y_val.to(device)) ** 2).item()
            selection_metric = val_loss
            history.append({"epoch": epoch + 1, "training_mse_nm2": train_loss, "validation_mse_nm2": val_loss})
        if selection_metric < best_val:
            best_val = selection_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % args.log_every == 0 or epoch + 1 == args.epochs:
            update_runtime_status(root, "cnn_training", epoch + 1, args.epochs, selection_metric)
            print(f"epoch={epoch + 1}/{args.epochs} mse_nm2={selection_metric:.8g}", flush=True)
        if (epoch + 1) % args.checkpoint_every == 0 or epoch + 1 == args.epochs:
            # checkpoint 保存“学到哪一步”和优化器状态。意外中断后 --resume 可以接着学，
            # 不必从第 0 个 epoch 重来。
            torch.save({
                "epoch": epoch + 1, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "best_metric": best_val,
                "history": history,
            }, resume_path)
    if not args.paper_protocol:
        model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - start

    # -------- 第三步：CNN 给出测试光谱的厚度初值 --------
    with torch.no_grad():
        initial = model(x_test.to(device)).cpu().numpy()
    true = y_test.numpy()
    test_r = x_test[:, 0].numpy()
    selected = np.arange(min(args.lm_samples, len(true)))
    refined = initial[selected].copy()
    lm_rows = []
    wavelength_np = wavelength.detach().cpu().numpy().astype(np.float64)
    for i in selected:
        # -------- 第四步：物理精修 --------
        # 注意：refine_lm 只收到 initial、test_r、材料和边界；没有收到 true[i]。
        # true 只在循环结束后用于计算“我们到底猜得准不准”。
        refined_i, spectrum_mse = refine_lm(initial[i], test_r[i], wavelength_np, profiles_np, bounds, args.lm_half_width_nm)
        refined[i] = refined_i
        lm_rows.append({"sample_id": int(i), "cnn_top_nm": float(initial[i, 0]), "cnn_lower_nm": float(initial[i, 1]), "lm_top_nm": float(refined_i[0]), "lm_lower_nm": float(refined_i[1]), "spectrum_mse": spectrum_mse})

    cnn_m = metrics(initial, true)
    lm_m = metrics(refined, true[selected])
    update_runtime_status(root, "lm_evaluation_complete", args.epochs, args.epochs)
    write_json(root / "config.json", {
        **vars(args),
        "method_flow_reproduction": not args.smoke,
        "material_strict_reproduction": False,
        "smoke_notice": "SiO2/TiO2/Si structural smoke only" if args.smoke else None,
    })
    write_csv(root / "training_history.csv", history)
    write_csv(root / "lm_refinement_samples.csv", lm_rows)
    write_csv(root / "summary_metrics.csv", [{"method": "cnn_initial", **cnn_m}, {"method": "cnn_plus_bounded_lm", **lm_m, "lm_samples": len(selected)}])
    torch.save({"state_dict": model.state_dict(), "num_points": args.num_points, "bounds": vars(bounds)}, root / "paper_cnn_initialiser.pt")
    plot_predictions(root, initial[selected], refined, true[selected])
    plt.figure(figsize=(6, 4))
    history_metric = "training_mse_nm2" if args.paper_protocol else "validation_mse_nm2"
    plt.plot([row["epoch"] for row in history], [row[history_metric] for row in history])
    plt.xlabel("训练 epoch")
    plt.ylabel("验证集 MSE / nm²")
    plt.tight_layout()
    plt.savefig(root / "training_curve.png", dpi=180)
    plt.close()
    (root / "reproduction_report.md").write_text(
        "# Kim 2020 方法流程复现\n\n"
        "本脚本复现 CNN 估计两层膜厚初值、再在 CNN 局部范围内进行有界最小二乘精修的流程。"
        "论文材料 SiNx/a-Si/Cu 与本项目材料文件必须一致后，才可称为材料体系复现。"
        "CNN 初值与 LM 精修均不使用测试样本真实膜厚；真实厚度仅用于事后评价。\n",
        encoding="utf-8",
    )
    print(json.dumps({"results_dir": str(root), "cnn": cnn_m, "cnn_plus_lm": lm_m, "train_seconds": train_seconds}, ensure_ascii=False))


if __name__ == "__main__":
    main()
