"""Five-layer：局部 CNN 初值的多候选、有界 TMM 精修诊断。

本脚本不训练新网络，也不改动 Five-layer 的 checkpoint。它在 CPU 上读取已经完成的
局部/共享 CNN，并为每条 external 合成光谱构造多个不依赖真实厚度的初值，随后用
TMM 最小二乘精修。真实厚度只在最后计算诊断指标，绝不参与候选选择。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from pathlib import Path

# 在用户同时运行其它任务时，避免 NumPy/SciPy 占满 CPU；也能减少额外工作内存。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import least_squares
from torch.quasirandom import SobolEngine

from five_layer_local_cnn_inverse import (
    LocalCNN,
    RANGES,
    SharedCNN,
    initialise_paper_cnn,
    make_data,
    profiles,
)
from tmm_numpy_independent import reflectance_normal_incidence_numpy


def atomic_write(path: Path, text: str) -> None:
    """先写临时文件再替换，监控时不会读到半截 JSON/CSV。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, value: dict) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        atomic_write(path, "")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def vector_text(value: np.ndarray) -> str:
    return json.dumps([round(float(x), 5) for x in value], ensure_ascii=False)


def status(root: Path, phase: str, completed: int, total: int, **extra: object) -> None:
    value = {
        "phase": phase,
        "completed_samples": completed,
        "total_samples": total,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **extra,
    }
    write_json(root / "heartbeat.json", value)
    write_json(root / "run_state.json", value)


def load_models(checkpoint_dir: Path, device: torch.device) -> tuple[list[LocalCNN], SharedCNN, torch.Tensor, torch.Tensor]:
    # 第 2 步只读取第 1 步保存的模型；不会创建训练优化器或更新 checkpoint。
    # mean/std 与 checkpoint 一起恢复，保证推理光谱使用和训练时完全相同的标准化。
    """载入 Five-layer 保存的最佳 checkpoint 及训练集光谱标准化参数。"""
    locals_: list[LocalCNN] = []
    mean = std = None
    for layer in range(5):
        saved = torch.load(checkpoint_dir / f"local_cnn_layer{layer + 1}.pt", map_location=device)
        model = LocalCNN(*RANGES[layer]).to(device)
        initialise_paper_cnn(model)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        locals_.append(model)
        if mean is None:
            mean, std = saved["spectrum_mean"].to(device), saved["spectrum_std"].to(device)
    saved = torch.load(checkpoint_dir / "shared_cnn_baseline.pt", map_location=device)
    shared = SharedCNN().to(device)
    initialise_paper_cnn(shared)
    shared.load_state_dict(saved["state_dict"])
    shared.eval()
    assert mean is not None and std is not None
    return locals_, shared, mean, std


def predict_initials(
    local_models: list[LocalCNN], shared: SharedCNN, raw_spectra: torch.Tensor,
    mean: torch.Tensor, std: torch.Tensor, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """使用同一套标准化方式得到 local CNN 与共享 CNN 的厚度初值。"""
    x = ((raw_spectra - mean.cpu()) / std.cpu()).to(device)
    with torch.no_grad():
        local = torch.cat([model(x) for model in local_models], dim=1)
        shared_out = shared(x)
    return local.cpu().numpy(), shared_out.cpu().numpy()


def build_starts(local: np.ndarray, shared: np.ndarray, sample_id: int, args: argparse.Namespace) -> list[tuple[str, np.ndarray]]:
    # 所有初值都不访问真值：网络输出、区间中点、局部扰动、Sobol 全局覆盖。
    # 这一步的目的不是选对真值，而是给 TMM 优化提供多个可能的吸引域。
    """候选只使用模型输出、合法范围和固定随机种子，不接触真实厚度。"""
    rng = np.random.default_rng(args.seed + 1009 * sample_id)
    starts: list[tuple[str, np.ndarray]] = [
        ("local_cnn", local),
        ("shared_cnn", shared),
        ("midpoint", RANGES.mean(axis=1)),
    ]
    for idx in range(args.local_perturbations):
        perturbed = np.clip(local + rng.uniform(-40.0, 40.0, size=5), RANGES[:, 0], RANGES[:, 1])
        starts.append((f"local_perturb_{idx + 1}", perturbed))
    # Sobol 比纯伪随机更均匀；每个样品仍用独立 scramble，避免候选完全相同。
    if args.global_starts:
        sobol = SobolEngine(5, scramble=True, seed=args.seed + 2003 * sample_id)
        unit = sobol.draw(args.global_starts).numpy()
        for idx, values in enumerate(unit):
            starts.append((f"global_sobol_{idx + 1}", RANGES[:, 0] + values * (RANGES[:, 1] - RANGES[:, 0])))
    return starts


def spectrum_mse(thickness: np.ndarray, observed: np.ndarray, wavelength: np.ndarray, profile: np.ndarray) -> float:
    reconstructed = reflectance_normal_incidence_numpy(wavelength, thickness[None], profile)[0]
    return float(np.mean((reconstructed - observed) ** 2))


def refine(initial: np.ndarray, observed: np.ndarray, wavelength: np.ndarray, profile: np.ndarray, max_nfev: int) -> tuple[np.ndarray, float, int]:
    # 优化变量为 5 个厚度。唯一目标是“重建反射谱接近观测谱”；真值不在此处出现。
    # bounds 是任务定义的物理厚度范围，而不是围绕真值设置的人工窗口。
    """精修只最小化光谱残差；边界是物理厚度范围，不是真实标签附近的人工边界。"""
    def residual(thickness: np.ndarray) -> np.ndarray:
        return reflectance_normal_incidence_numpy(wavelength, thickness[None], profile)[0] - observed

    result = least_squares(
        residual, x0=np.clip(initial, RANGES[:, 0], RANGES[:, 1]),
        bounds=(RANGES[:, 0], RANGES[:, 1]), method="trf", max_nfev=max_nfev,
    )
    return result.x.astype(np.float32), float(np.mean(result.fun ** 2)), int(result.nfev)


def distinct_low_residual_count(rows: list[dict], tolerance: float = 1e-6) -> int:
    # 将“谱误差几乎相同但平均厚度差 > 5 nm”的候选计为不同近似等效候选。
    """计数谱 MSE 接近最优且平均绝对厚度差超过 5 nm 的候选。"""
    best = min(float(row["final_spectrum_mse"]) for row in rows)
    kept: list[np.ndarray] = []
    for row in sorted(rows, key=lambda x: float(x["final_spectrum_mse"])):
        if float(row["final_spectrum_mse"]) > best + tolerance:
            continue
        thickness = np.asarray(json.loads(row["final_thickness_nm"]), dtype=float)
        if all(np.mean(np.abs(thickness - old)) > 5.0 for old in kept):
            kept.append(thickness)
    return len(kept)


def make_plots(root: Path, summary: list[dict]) -> None:
    oracle = np.asarray([float(row["oracle_best_mae_nm"]) for row in summary])
    selected = np.asarray([float(row["spectrum_selected_mae_nm"]) for row in summary])
    local = np.asarray([float(row["local_cnn_mae_nm"]) for row in summary])
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.scatter(local, oracle, s=20, alpha=0.7, label="best-of-K oracle")
    ax.scatter(local, selected, s=20, alpha=0.7, marker="x", label="spectrum-selected")
    limit = max(local.max(), selected.max(), oracle.max()) * 1.05
    ax.plot([0, limit], [0, limit], "k--", lw=1, label="unchanged")
    ax.set(xlabel="Local CNN MAE (nm)", ylabel="Candidate-set MAE (nm)", title="Candidate diagnostics on external clean samples")
    ax.grid(alpha=0.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(root / "local_vs_candidate_mae.png", dpi=170); plt.close(fig)

    thresholds = np.asarray([5, 10, 20, 30], dtype=float)
    coverage = [100.0 * np.mean(oracle <= threshold) for threshold in thresholds]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bars = ax.bar([str(int(x)) for x in thresholds], coverage, color="#1f77b4")
    ax.set(ylim=(0, 100), xlabel="Oracle candidate MAE threshold (nm)", ylabel="Coverage among samples (%)", title="Candidate-set oracle coverage")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
    fig.savefig(root / "candidate_oracle_coverage.png", dpi=170); plt.close(fig)


def write_report(root: Path, args: argparse.Namespace, summary: list[dict], all_rows: list[dict]) -> None:
    local = np.asarray([float(row["local_cnn_mae_nm"]) for row in summary])
    oracle = np.asarray([float(row["oracle_best_mae_nm"]) for row in summary])
    selected = np.asarray([float(row["spectrum_selected_mae_nm"]) for row in summary])
    diversity = np.asarray([int(row["distinct_low_residual_candidates"]) for row in summary])
    lines = [
        "# Five-layer 多候选 TMM 精修诊断报告", "",
        "## 结论", "",
        f"本次在 {len(summary)} 个独立 external clean 合成样品上，用 {args.candidates} 个不访问真实厚度的初值进行有界 TMM 精修。",
        f"局部 CNN 单点 MAE 为 **{local.mean():.2f} nm**；候选集的 best-of-{args.candidates} oracle MAE 为 **{oracle.mean():.2f} nm**；仅按最终光谱 MSE 选择一个候选时 MAE 为 **{selected.mean():.2f} nm**。",
        "oracle 仅用于判断真实厚度是否被候选集合覆盖，不能在真实部署中使用；spectrum-selected 才是没有真实标签时可执行的选择规则。", "",
        "## 候选覆盖", "",
        "| Oracle MAE 阈值 | 覆盖率 |", "|---:|---:|",
    ]
    for threshold in (5, 10, 20, 30):
        lines.append(f"| ≤ {threshold} nm | {100 * np.mean(oracle <= threshold):.1f}% |")
    lines += ["", "![候选集诊断](local_vs_candidate_mae.png)", "",
              "![候选覆盖率](candidate_oracle_coverage.png)", "",
              "## 方法边界", "",
              "每个样品的候选包括 local CNN、shared CNN、中点、局部扰动和 Sobol 全局初值；TMM 只最小化反射光谱 MSE，厚度始终受原始合法范围约束。",
              f"平均每个样品有 {diversity.mean():.2f} 个谱残差接近最优、但彼此平均厚度差超过 5 nm 的候选。这是近似等效候选的诊断量，不构成严格数学多解证明。",
              "", "## 解释", "",
              "若 oracle 明显优于 spectrum-selected，说明候选集合可能含有更接近真实厚度的解，但单反射率光谱残差不足以可靠选中它。若两者均未显著优于局部 CNN，则当前初值集合尚未覆盖关键解，需要条件生成模型而不是继续堆叠单点回归网络。",
              "", "真实厚度仅用于本报告的后验 MAE/覆盖率计算，未参与 initial construction、TMM objective 或 spectrum-selected 决策。",
    ]
    atomic_write(root / "five_layer_multistart_candidate_report.md", "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> None:
    # =======================================================================
    # 运行顺序：读取主程序 checkpoint → 重建 external 光谱 → 多初值 TMM
    #         → 保存全部候选 → 仅离线计算 oracle/谱残差选择诊断。
    # =======================================================================
    root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")  # 明确禁止占用正在被其它任务使用的 CUDA。
    status(root, "loading_checkpoints", 0, args.samples, device="cpu", candidates=args.candidates)
    ckpt_dir = Path(args.five_layer_results_dir)
    local_models, shared_model, mean, std = load_models(ckpt_dir, device)
    wavelength_t, profile_np = profiles(Path(args.material_dir), device)
    # 与 Five-layer external 使用相同的 seed；只取其 Sobol 序列的前 args.samples 条。
    raw_x, truth_t = make_data(args.samples, args.seed + 2, wavelength_t, torch.from_numpy(profile_np), device, args.sim_batch)
    raw_spectra = raw_x[:, 0].clone()
    local_pred, shared_pred = predict_initials(local_models, shared_model, raw_x, mean, std, device)
    truth = truth_t.numpy().astype(np.float32)
    wavelength = wavelength_t.numpy().astype(np.float64)
    # 每条光谱的每个候选都完整写入 all_rows，避免只保留“最好一个”而丢失多解证据。
    all_rows: list[dict] = []
    summary: list[dict] = []
    started = time.perf_counter()
    status(root, "multistart_tmm", 0, args.samples, device="cpu", candidates=args.candidates)
    for sample_id in range(args.samples):
        observed = raw_spectra[sample_id].numpy().astype(np.float64)
        sample_rows: list[dict] = []
        for candidate_id, (kind, initial) in enumerate(build_starts(local_pred[sample_id], shared_pred[sample_id], sample_id, args)):
            before = spectrum_mse(initial, observed, wavelength, profile_np)
            final, final_mse, nfev = refine(initial, observed, wavelength, profile_np, args.max_nfev)
            row = {
                "sample_id": sample_id, "candidate_id": candidate_id, "initial_type": kind,
                "initial_thickness_nm": vector_text(initial), "final_thickness_nm": vector_text(final),
                "initial_spectrum_mse": before, "final_spectrum_mse": final_mse,
                "final_thickness_mae_nm": float(np.mean(np.abs(final - truth[sample_id]))), "nfev": nfev,
            }
            sample_rows.append(row); all_rows.append(row)
        spectrum_selected = min(sample_rows, key=lambda row: float(row["final_spectrum_mse"]))
        oracle = min(sample_rows, key=lambda row: float(row["final_thickness_mae_nm"]))
        summary.append({
            "sample_id": sample_id,
            "local_cnn_mae_nm": float(np.mean(np.abs(local_pred[sample_id] - truth[sample_id]))),
            "oracle_best_mae_nm": oracle["final_thickness_mae_nm"],
            "spectrum_selected_mae_nm": spectrum_selected["final_thickness_mae_nm"],
            "spectrum_selected_mse": spectrum_selected["final_spectrum_mse"],
            "oracle_initial_type": oracle["initial_type"],
            "spectrum_selected_initial_type": spectrum_selected["initial_type"],
            "distinct_low_residual_candidates": distinct_low_residual_count(sample_rows),
        })
        if (sample_id + 1) % 5 == 0 or sample_id + 1 == args.samples:
            elapsed = time.perf_counter() - started
            status(root, "multistart_tmm", sample_id + 1, args.samples, device="cpu", candidates=args.candidates,
                   elapsed_seconds=round(elapsed, 1), estimated_seconds=round(elapsed / (sample_id + 1) * args.samples, 1))
            print(f"sample={sample_id + 1}/{args.samples} elapsed_s={elapsed:.1f}", flush=True)
    # oracle 使用真值，只是衡量候选集是否包含好解；spectrum-selected 才可部署。
    write_csv(root / "candidate_all_results.csv", all_rows)
    write_csv(root / "candidate_summary.csv", summary)
    make_plots(root, summary)
    write_report(root, args, summary, all_rows)
    decision = {
        "samples": args.samples, "candidates_per_sample": args.candidates,
        "local_cnn_mae_nm": float(np.mean([float(row["local_cnn_mae_nm"]) for row in summary])),
        "oracle_best_of_k_mae_nm": float(np.mean([float(row["oracle_best_mae_nm"]) for row in summary])),
        "spectrum_selected_mae_nm": float(np.mean([float(row["spectrum_selected_mae_nm"]) for row in summary])),
        "scope": "CPU-only candidate diagnostic; oracle metrics use true thickness after the fact and are not deployable.",
    }
    write_json(root / "five_layer_multistart_decision.json", decision)
    status(root, "complete", args.samples, args.samples, device="cpu", candidates=args.candidates, **decision)
    print(json.dumps(decision, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/five_layer_multistart_tmm_candidates_v1")
    parser.add_argument("--five-layer-results-dir", default="results/five_layer_local_cnn_inverse_v2")
    parser.add_argument("--material-dir", default="materials/refractiveindex_v1")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--local-perturbations", type=int, default=4)
    parser.add_argument("--global-starts", type=int, default=5)
    parser.add_argument("--max-nfev", type=int, default=60)
    parser.add_argument("--sim-batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=5101)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.candidates = 3 + args.local_perturbations + args.global_starts
    if args.smoke:
        args.samples, args.local_perturbations, args.global_starts, args.max_nfev = 2, 1, 0, 5
        args.candidates = 3 + args.local_perturbations + args.global_starts
    try:
        run(args)
    except Exception as exc:
        root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
        with (root / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.strftime("%FT%T%z"), "error": repr(exc), "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
        status(root, "failed", 0, args.samples, device="cpu", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
