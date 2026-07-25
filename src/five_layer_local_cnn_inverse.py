"""5层 Si3N4/a-Si 薄膜：局部 CNN 与共享 CNN 的反演对照。

输入是一条 [1, 300] 的完整反射率光谱；5 个 local CNN 分别预测一层厚度。
真实厚度只用于训练标签和最终评估，绝不传给 TMM 精修器。
"""
from __future__ import annotations

import argparse, csv, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from torch.quasirandom import SobolEngine

from materials import interpolate_nk
from tmm_numpy_independent import reflectance_normal_incidence_numpy
from tmm_torch_differentiable import reflectance_normal_incidence_torch


# =============================================================================
# 固定物理任务：Air / Si3N4 / a-Si / Si3N4 / a-Si / Si3N4 / Cu
# =============================================================================
# 五个区间依次对应五个待预测薄膜层；最后的 Cu 是已知衬底，不是网络输出。
RANGES = np.asarray([[300., 600.], [150., 300.], [300., 600.], [150., 300.], [300., 600.]], np.float32)
MATERIALS = ["Si3N4_Luke.txt", "aSi_Franta.txt", "Si3N4_Luke.txt", "aSi_Franta.txt", "Si3N4_Luke.txt", "Cu_Johnson.txt"]
RANGE_SPANS = torch.tensor(RANGES[:, 1] - RANGES[:, 0], dtype=torch.float32)
# 用每层自身的厚度跨度归一化监督损失，避免 300 nm 范围的层压过 150 nm 范围的层。


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def status(root: Path, phase: str, epoch: int, epochs: int, **extra: float) -> None:
    value = {"phase": phase, "epoch": epoch, "total_epochs": epochs,
             "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
    write_json(root / "heartbeat.json", value); write_json(root / "run_state.json", value)


def write_report(root: Path, local: dict, shared: dict, refined_rows: list[dict]) -> None:
    """由最终 CSV 指标生成可审阅的中文结论；不把光谱误差当作真实厚度正确性。"""
    hardest = max(range(5), key=lambda i: local[f"layer{i + 1}_mae_nm"])
    local_mae, shared_mae = local["overall_mae_nm"], shared["overall_mae_nm"]
    refined = [r for r in refined_rows if r["model"] == "local_cnn"]
    before = float(np.mean([r["before_mae_nm"] for r in refined])) if refined else float("nan")
    after = float(np.mean([r["after_mae_nm"] for r in refined])) if refined else float("nan")
    report = f"""# Five-layer：5层局部 CNN 膜厚反演报告

## 实验范围

这是基于公开候选材料（Si3N4、a-Si、Cu）的合成数据方法流程实验，不是实测样品或实测 n/k 的严格验证。输入为 430–750 nm、300 点的单条反射率光谱；输出为 Air / Si3N4 / a-Si / Si3N4 / a-Si / Si3N4 / Cu 结构中五个独立层厚度。

## held-out external clean 结果

- 局部 CNN 总 MAE：{local_mae:.4f} nm
- 共享 CNN 总 MAE：{shared_mae:.4f} nm
- 局部 CNN 最难层：第 {hardest + 1} 层（MAE {local[f"layer{hardest + 1}_mae_nm"]:.4f} nm）
- 5 nm 目标：{'达到' if local_mae <= 5 else '未达到'}
- 局部 CNN 相对共享 CNN：{'更低' if local_mae < shared_mae else '未降低'}总 MAE（差值 {local_mae - shared_mae:+.4f} nm）。

## 物理一致性与精修

预测厚度均使用 TMM 重新生成光谱并计算 spectrum MSE。局部 TMM 精修只接触预测厚度和输入光谱，不接触真实厚度。精修子集的平均 MAE 从 {before:.4f} nm 变为 {after:.4f} nm；因此光谱残差下降并不能自动解释为真实厚度更准确，详细逐样本数值见 `tmm_refinement_comparison.csv`。

## 结论边界

五个独立网络可能降低共享表示带来的层间负迁移，但它们没有增加观测信息。若出现低 spectrum MSE 而厚度 MAE 仍较高，则只能说明单反射率光谱下仍存在弱可辨识性或近似等效解，不能据此宣称真实厚度唯一确定。

完整数值、每层对比和散点图分别见 `external_clean_metrics.csv`、`per_layer_metrics.csv`、`architecture_comparison.csv`、`prediction_scatter_per_layer.png` 与 `spectrum_mse_vs_thickness_mae.png`。
"""
    (root / "five_layer_local_cnn_report.md").write_text(report, encoding="utf-8")


class PaperBackbone(nn.Module):
    # 网络结构（卷积沿波长轴移动，不是二维图像卷积）：
    # [B,1,300] -> Conv(1→32,k=3) -> ReLU -> Pool(300→150)
    #           -> Conv(32→64,k=3) -> ReLU -> Pool(150→75)
    #           -> [B,64,75] -> Flatten -> [B,4800]。
    # B 为 batch 大小；1 代表单条反射率光谱通道；300 是波长采样点数。
    """论文同款两次 1D 卷积/池化；300 点输入会变成 64×75 特征。"""
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 第一层卷积：从原始反射率中提取 32 个局部峰/谷特征，长度保持 300。
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # 第一次池化：长度 300 -> 150。
            nn.MaxPool1d(kernel_size=2),
            # 第二层卷积：将局部谱特征整合为 64 个高层通道，长度仍为 150。
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # 第二次池化：长度 150 -> 75，最终得到 [B,64,75]。
            nn.MaxPool1d(kernel_size=2),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)


def initialise_paper_cnn(model: nn.Module) -> None:
    """保持论文的两层 Conv/ReLU/Pool 结构，但用可复现的 ReLU 友好初始化避免特征全为零。

    这不改变网络层数、输入、输出或物理任务；零偏置让刚开始训练时不会把整层 ReLU
    推到负半轴而失去梯度。最终厚度仍由 sigmoid 映射到原来的 nm 范围。
    """
    for layer in model.modules():
        if isinstance(layer, nn.Conv1d):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None: nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None: nn.init.zeros_(layer.bias)


class LocalCNN(nn.Module):
    # “局部”是指输出任务独立，不是只输入局部波段：每个网络仍看到完整 300 点光谱。
    # 五个 LocalCNN 各自拥有独立 backbone、回归头、梯度和 Adam 状态，不共享参数。
    # 回归头：Linear(4800→1)，sigmoid 再将输出限制在本层 [low, high] 厚度范围。
    """一个独立网络：完整光谱 -> 指定层的一个连续厚度。"""
    def __init__(self, low: float, high: float) -> None:
        super().__init__()
        self.backbone = PaperBackbone()
        self.head = nn.Linear(64 * 75, 1)
        self.register_buffer("low", torch.tensor(low))
        self.register_buffer("span", torch.tensor(high - low))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized_thickness = torch.sigmoid(self.head(self.backbone(x)))
        return self.low + self.span * normalized_thickness


class SharedCNN(nn.Module):
    # 共享基线只有一个 backbone：完整光谱先编码为 4800 特征，再经 4800→10→5 输出五层。
    # 10 维隐藏层令总参数量接近五个 LocalCNN，使比较聚焦“共享表示”而非参数数量差异。
    """共享光谱编码器基线；10维隐藏层使总参数量接近五个独立 local CNN。"""
    def __init__(self) -> None:
        super().__init__()
        self.backbone = PaperBackbone()
        self.head = nn.Sequential(
            nn.Linear(64 * 75, 10),
            nn.ReLU(),
            nn.Linear(10, 5),
        )
        self.register_buffer("low", torch.tensor(RANGES[:, 0]))
        self.register_buffer("span", torch.tensor(RANGES[:, 1] - RANGES[:, 0]))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized_thickness = torch.sigmoid(self.head(self.backbone(x)))
        return self.low + self.span * normalized_thickness


def profiles(material_dir: Path, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    """将材料表的正 extinction coefficient k 转为当前 TMM 约定的 n - i*k。"""
    wl = torch.linspace(430., 750., 300, device=device)
    nk = [torch.ones_like(wl, dtype=torch.complex64)]
    for name in MATERIALS:
        n, k = interpolate_nk(material_dir / name, wl)
        # 特征矩阵使用 exp(+iωt) 约定；正 k 的吸收材料必须写成 n - i*k。
        # 否则会出现非物理放大，并被反射率的 [0, 1] 裁剪掩盖。
        nk.append(n.to(device=device, dtype=torch.complex64) - 1j * k.to(device=device, dtype=torch.complex64))
    p = torch.stack(nk)
    return wl, p.detach().cpu().numpy().astype(np.complex128)


def make_data(count: int, seed: int, wl: torch.Tensor, profile: torch.Tensor, device: torch.device, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sobol 低差异采样覆盖五维厚度空间；不同 seed 的集合不重用。"""
    sobol = SobolEngine(5, scramble=True, seed=seed)
    unit = sobol.draw(count).numpy().astype(np.float32)
    d = RANGES[:, 0] + unit * (RANGES[:, 1] - RANGES[:, 0])
    spectra = []
    for start in range(0, count, batch):
        with torch.no_grad():
            spectra.append(reflectance_normal_incidence_torch(wl, torch.from_numpy(d[start:start + batch]).to(device), profile).cpu())
    return torch.cat(spectra)[:, None].float(), torch.from_numpy(d)


def mae(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(pred - truth), axis=0)


def refine(pred: np.ndarray, observed: np.ndarray, wl: np.ndarray, profile: np.ndarray) -> tuple[np.ndarray, float]:
    """仅从 CNN 初值和观测光谱最小化 TMM 残差；没有真实厚度输入。"""
    low = np.maximum(RANGES[:, 0], pred - 40.); high = np.minimum(RANGES[:, 1], pred + 40.)
    def residual(d: np.ndarray) -> np.ndarray:
        return reflectance_normal_incidence_numpy(wl, d[None], profile)[0] - observed
    out = least_squares(residual, x0=np.clip(pred, low, high), bounds=(low, high), method="trf", max_nfev=100)
    return out.x.astype(np.float32), float(np.mean(out.fun ** 2))


def evaluate(name: str, pred: np.ndarray, truth: np.ndarray, spectra: np.ndarray, wl: np.ndarray, profile: np.ndarray, refine_samples: int) -> tuple[dict, list[dict], np.ndarray]:
    reconstructed = reflectance_normal_incidence_numpy(wl, pred, profile)
    mse = np.mean((reconstructed - spectra) ** 2, axis=1)
    result = {"model": name, "overall_mae_nm": float(np.mean(np.abs(pred - truth))), "spectrum_mse": float(np.mean(mse))}
    for i, value in enumerate(mae(pred, truth), 1): result[f"layer{i}_mae_nm"] = float(value)
    rows, refined = [], pred.copy()
    for i in range(min(refine_samples, len(pred))):
        final, final_mse = refine(pred[i], spectra[i], wl, profile)
        # 精修若使光谱残差恶化则保留 CNN 初值，防止虚假“精修成功”。
        if final_mse <= mse[i]: refined[i] = final
        rows.append({"model": name, "sample_id": i, "before_spectrum_mse": float(mse[i]), "after_spectrum_mse": float(min(mse[i], final_mse)),
                     "before_mae_nm": float(np.mean(np.abs(pred[i] - truth[i]))), "after_mae_nm": float(np.mean(np.abs(refined[i] - truth[i])))})
    return result, rows, refined


def main() -> None:
    # =======================================================================
    # 主程序流程：解析配置 → TMM 合成 train/val/external → 标准化 → 训练
    #             5 个 LocalCNN 和 1 个 SharedCNN → 外部评估 → 保存报告。
    # =======================================================================
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/five_layer_local_cnn_inverse_v1"); ap.add_argument("--material-dir", default="materials/refractiveindex_v1")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--train", type=int, default=100000); ap.add_argument("--val", type=int, default=10000); ap.add_argument("--external", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--sim-batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=5101); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--refine-samples", type=int, default=200)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available(): args.device = "cpu"
    if args.smoke: args.train, args.val, args.external, args.epochs, args.refine_samples = 256, 64, 64, 2, 64
    root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True); device = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    wl, profile_np = profiles(Path(args.material_dir), device); profile = torch.from_numpy(profile_np).to(device)
    status(root, "data_generation", 0, args.epochs)
    xtr, ytr = make_data(args.train, args.seed, wl, profile, device, args.sim_batch)
    xva, yva = make_data(args.val, args.seed + 1, wl, profile, device, args.sim_batch)
    xex, yex = make_data(args.external, args.seed + 2, wl, profile, device, args.sim_batch)
    # TMM反射率的绝对值约为0.3--1，而不同厚度造成的逐波长变化常只有千分量级。
    # 只用训练集计算每个波长的均值/标准差，随后同样变换验证和external光谱；这不泄漏
    # external标签，也不丢失光谱信息，只避免CNN把细小但有用的变化当作数值噪声。
    spectrum_mean = xtr.mean(dim=0, keepdim=True)
    spectrum_std = xtr.std(dim=0, keepdim=True).clamp_min(1e-4)
    external_spectra_raw = xex[:, 0].clone()
    xtr = (xtr - spectrum_mean) / spectrum_std
    xva = (xva - spectrum_mean) / spectrum_std
    xex = (xex - spectrum_mean) / spectrum_std
    xtr, ytr, xva, yva = xtr.to(device), ytr.to(device), xva.to(device), yva.to(device)
    # 五个 local 网络完全独立；shared 是“共享一个编码器、同时输出五层”的对照基线。
    locals_ = [LocalCNN(*RANGES[i]).to(device) for i in range(5)]; shared = SharedCNN().to(device)
    for model in [*locals_, shared]: initialise_paper_cnn(model)
    opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in locals_]; shared_opt = torch.optim.Adam(shared.parameters(), lr=args.lr)
    best = [float("inf")] * 6; history = []; start_epoch = 0; resume_path = root / "training_resume.pt"
    if args.resume and resume_path.exists():
        # 恢复的是参数、Adam 动量、最佳验证误差和已写日志；数据由相同 Sobol seed 确定性重建。
        saved = torch.load(resume_path, map_location=device); start_epoch, best, history = saved["epoch"], saved["best"], saved["history"]
        for i in range(5): locals_[i].load_state_dict(saved["local_states"][i]); opts[i].load_state_dict(saved["local_opts"][i])
        shared.load_state_dict(saved["shared_state"]); shared_opt.load_state_dict(saved["shared_opt"])
        print(f"resume_from_epoch={start_epoch}", flush=True)
    # 训练时把六个损失相加后一次 backward：这只减少 GPU 调度开销，六个网络的参数
    # 和梯度仍然互不共享；每个网络只会收到属于自己的损失项梯度。
    start = time.perf_counter()
    # 仅记录本进程通过 PyTorch 分配过的峰值显存；不把整张 GPU 的共享占用误写成模型显存。
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    status(root, "cnn_training", start_epoch, args.epochs)
    epoch_seconds = []
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        order = torch.randperm(args.train, device=device); losses = np.zeros(6); seen = 0
        for s in range(0, args.train, args.batch):
            idx = order[s:s + args.batch]; xb, yb = xtr[idx], ytr[idx]; n = len(idx); seen += n
            # 五个网络的参数、损失和 Adam 状态仍完全独立；这里只将原先六次 backward
            # 合成一次，减少小网络重复调度GPU的开销，不改变任何一个网络收到的梯度。
            for opt in [*opts, shared_opt]: opt.zero_grad(set_to_none=True)
            local_batch = torch.cat([model(xb) for model in locals_], 1)
            local_loss = torch.mean(((local_batch - yb) / RANGE_SPANS.to(device)) ** 2, dim=0)
            shared_loss = torch.mean(((shared(xb) - yb) / RANGE_SPANS.to(device)) ** 2)
            (local_loss.sum() + shared_loss).backward()
            for opt in [*opts, shared_opt]: opt.step()
            losses[:5] += local_loss.detach().cpu().numpy() * n; losses[5] += shared_loss.item() * n
        with torch.no_grad():
            local_pred = torch.cat([m(xva) for m in locals_], 1); shared_pred = shared(xva)
            vals = [torch.mean(((local_pred[:, i] - yva[:, i]) / RANGE_SPANS[i].to(device)) ** 2).item() for i in range(5)] + [torch.mean(((shared_pred - yva) / RANGE_SPANS.to(device)) ** 2).item()]
        epoch_elapsed = time.perf_counter() - epoch_start
        epoch_seconds.append(epoch_elapsed)
        row = {"epoch": epoch + 1, "epoch_seconds": epoch_elapsed, **{f"local_layer{i+1}_train_normalized_mse": float(losses[i] / seen) for i in range(5)}, "shared_train_normalized_mse": float(losses[5] / seen), **{f"local_layer{i+1}_val_normalized_mse": vals[i] for i in range(5)}, "shared_val_normalized_mse": vals[5]}; history.append(row)
        for i in range(5):
            if vals[i] < best[i]: best[i] = vals[i]; torch.save({"state_dict": locals_[i].state_dict(), "epoch": epoch + 1, "validation_normalized_mse": vals[i], "spectrum_mean": spectrum_mean, "spectrum_std": spectrum_std}, root / f"local_cnn_layer{i+1}.pt")
        if vals[5] < best[5]: best[5] = vals[5]; torch.save({"state_dict": shared.state_dict(), "epoch": epoch + 1, "validation_normalized_mse": vals[5], "spectrum_mean": spectrum_mean, "spectrum_std": spectrum_std}, root / "shared_cnn_baseline.pt")
        # 每个 epoch 都保存恢复点与 heartbeat；终端输出仍保持每20个 epoch 一次，避免日志过密。
        torch.save({"epoch": epoch + 1, "best": best, "history": history,
                    "local_states": [m.state_dict() for m in locals_], "local_opts": [o.state_dict() for o in opts],
                    "shared_state": shared.state_dict(), "shared_opt": shared_opt.state_dict()}, resume_path)
        status(root, "cnn_training", epoch + 1, args.epochs, shared_val_normalized_mse=vals[5])
        if (epoch + 1) % 20 == 0 or epoch + 1 == args.epochs:
            print(f"epoch={epoch+1}/{args.epochs} shared_val_normalized_mse={vals[5]:.6g}", flush=True)
    # =======================================================================
    # 训练结束后的 external clean 评估
    # -----------------------------------------------------------------------
    # 这里先把内存中的模型参数替换为“验证集误差最低”的 checkpoint。
    # 训练最后一轮未必是最佳一轮；用最佳验证 checkpoint 才能避免把短暂
    # 过拟合后的参数当作最终结果。external 集在训练、选 checkpoint 时均未参与。
    # =======================================================================
    for i in range(5): locals_[i].load_state_dict(torch.load(root / f"local_cnn_layer{i+1}.pt", map_location=device)["state_dict"])
    shared.load_state_dict(torch.load(root / "shared_cnn_baseline.pt", map_location=device)["state_dict"])
    with torch.no_grad(): local_out = torch.cat([m(xex.to(device)) for m in locals_], 1).cpu().numpy(); shared_out = shared(xex.to(device)).cpu().numpy()
    truth, spectra, wl_np = yex.numpy(), external_spectra_raw.numpy(), wl.cpu().numpy().astype(np.float64)
    # evaluate 同时计算两类东西：
    # 1) 全部 external 样品上的逐层/总体厚度 MAE 与光谱 MSE；
    # 2) 前 refine_samples 个样品的“CNN 初值 -> 有界 TMM 最小二乘精修”对照。
    # 精修不读取真值；真值只在精修结束后用于统计 MAE，因此它是诊断而非泄漏。
    local_metrics, local_rows, _ = evaluate("local_cnn", local_out, truth, spectra, wl_np, profile_np, args.refine_samples)
    shared_metrics, shared_rows, _ = evaluate("shared_cnn", shared_out, truth, spectra, wl_np, profile_np, args.refine_samples)
    train_seconds = time.perf_counter() - start
    mean_epoch_seconds = float(np.mean(epoch_seconds)) if epoch_seconds else float("nan")
    peak_gpu_mib = float(torch.cuda.max_memory_allocated(device) / 1024 ** 2) if device.type == "cuda" else 0.0
    # 将运行代价也写进指标表，便于同时比较精度、参数量、单 epoch 时间和 PyTorch
    # 实际分配过的峰值显存（不是整张 GPU 的总占用）。
    local_metrics["train_seconds"] = train_seconds; local_metrics["mean_epoch_seconds"] = mean_epoch_seconds; local_metrics["peak_torch_gpu_memory_mib"] = peak_gpu_mib; local_metrics["parameters"] = sum(p.numel() for m in locals_ for p in m.parameters())
    shared_metrics["train_seconds"] = train_seconds; shared_metrics["mean_epoch_seconds"] = mean_epoch_seconds; shared_metrics["peak_torch_gpu_memory_mib"] = peak_gpu_mib; shared_metrics["parameters"] = sum(p.numel() for p in shared.parameters())
    # =======================================================================
    # 保存可复核的表格
    # -----------------------------------------------------------------------
    # training_history.csv：每 epoch 的训练/验证归一化 MSE 和耗时；
    # external_clean_metrics.csv：两个架构的总体外部评估；
    # tmm_refinement_comparison.csv：逐样品记录精修前后的光谱误差、厚度 MAE；
    # per_layer_metrics.csv：回答“哪一层较难”；architecture_comparison.csv：汇总表。
    # =======================================================================
    write_csv(root / "training_history.csv", history); write_csv(root / "external_clean_metrics.csv", [local_metrics, shared_metrics]); write_csv(root / "tmm_refinement_comparison.csv", local_rows + shared_rows)
    per_layer = [{"model": name, "layer": i + 1, "mae_nm": metric[f"layer{i+1}_mae_nm"]} for name, metric in [("local_cnn", local_metrics), ("shared_cnn", shared_metrics)] for i in range(5)]
    write_csv(root / "per_layer_metrics.csv", per_layer); write_csv(root / "architecture_comparison.csv", [local_metrics, shared_metrics])
    # 图 1：五个子图分别画“真实厚度 vs 局部 CNN 预测厚度”。虚线 y=x 是理想预测，
    # 点越靠近虚线代表该层预测越准确；它不是训练曲线，也不是 TMM 精修后的结果。
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for i, ax in enumerate(axes):
        ax.scatter(truth[:, i], local_out[:, i], s=4, alpha=.35); lo, hi = RANGES[i]; ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(f"layer {i+1}"); ax.set_xlabel("true nm"); ax.set_ylabel("local CNN nm")
    fig.tight_layout(); fig.savefig(root / "prediction_scatter_per_layer.png", dpi=160); plt.close(fig)
    # 图 2：每个样品的“光谱拟合误差 vs 厚度 MAE”。若存在光谱 MSE 很低、厚度 MAE
    # 却很高的点，说明单反射率光谱下可能有弱可辨识性/近似等效解，不能把低残差直接
    # 解读为真实厚度唯一且准确。
    plt.figure(figsize=(6, 5)); plt.scatter(np.mean((reflectance_normal_incidence_numpy(wl_np, local_out, profile_np)-spectra)**2, 1), np.mean(np.abs(local_out-truth), 1), s=5, alpha=.45); plt.xlabel("spectrum MSE"); plt.ylabel("thickness MAE / nm"); plt.tight_layout(); plt.savefig(root / "spectrum_mse_vs_thickness_mae.png", dpi=160); plt.close()
    # machine-readable 的结论文件便于后续脚本读取；Markdown 报告则面向人工审阅。
    # target_met 仅表示本实验预设的 5 nm external MAE 门槛是否达到，不能外推为实测
    # 样品准确度，也不能据此声称反演具有唯一解。
    decision = {"external_target_mae_nm": 5.0, "local_overall_mae_nm": local_metrics["overall_mae_nm"], "shared_overall_mae_nm": shared_metrics["overall_mae_nm"], "target_met": local_metrics["overall_mae_nm"] <= 5.0, "scope": "公开候选材料的5层合成反演；低光谱残差不等于真实厚度唯一正确。"}
    write_json(root / "five_layer_local_cnn_decision.json", decision)
    write_report(root, local_metrics, shared_metrics, local_rows + shared_rows)
    # 最后把状态设为 complete，供外部监控程序判断；同时在终端打印简短最终结论。
    status(root, "complete", args.epochs, args.epochs); print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    # 只有以 `python five_layer_local_cnn_inverse.py ...` 直接运行时才启动 main；
    # 被其他脚本 import（例如只复用网络定义或 TMM 函数）时不会自动开始训练。
    main()
