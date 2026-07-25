"""Five-layer：基于候选稳定性的单解/多解门控诊断。

不训练新网络；读取 Five-layer 多起点 TMM 已生成的候选。GPU 仅用于批量 TMM 重建和
波长重采样稳定性计算。真实厚度只在校准子集选择阈值、及测试子集做后验评价时使用。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from five_layer_local_cnn_inverse import make_data, profiles
from tmm_torch_differentiable import reflectance_normal_incidence_torch


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(temp, path)


def status(root: Path, phase: str, **extra: object) -> None:
    value = {"phase": phase, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
    atomic_json(root / "heartbeat.json", value)
    atomic_json(root / "run_state.json", value)


def parse_candidates(path: Path, samples: int) -> tuple[np.ndarray, list[list[dict]]]:
    # 第 3 步只读取第 2 步的 CSV：恢复后的数组形状为 [样本数, 候选数, 5 层]。
    grouped: list[list[dict]] = [[] for _ in range(samples)]
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sample_id = int(row["sample_id"])
            if sample_id < samples:
                grouped[sample_id].append(row)
    if any(not group for group in grouped):
        raise ValueError("candidate_all_results.csv 缺少指定样品的候选")
    for group in grouped:
        group.sort(key=lambda item: int(item["candidate_id"]))
    count = len(grouped[0])
    if any(len(group) != count for group in grouped):
        raise ValueError("每个样品的候选数不一致")
    values = np.asarray(
        [[json.loads(row["final_thickness_nm"]) for row in group] for group in grouped], dtype=np.float32,
    )
    return values, grouped


def reconstruct_gpu(
    candidates: np.ndarray, wavelength: torch.Tensor, profile: torch.Tensor, device: torch.device, batch: int,
) -> np.ndarray:
    # GPU 在这里仅加速批量 TMM 正向重建；no_grad 表示不训练也不再优化候选。
    flat = candidates.reshape(-1, candidates.shape[-1])
    output = []
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            thickness = torch.from_numpy(flat[start:start + batch]).to(device)
            output.append(reflectance_normal_incidence_torch(wavelength, thickness, profile).cpu())
    return torch.cat(output).numpy().reshape(candidates.shape[0], candidates.shape[1], -1)


def candidate_features(reconstructed: np.ndarray, observed: np.ndarray, candidates: np.ndarray, bootstrap: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 特征完全来自观测光谱、TMM 重建谱和候选之间的差异；不读取真实厚度。
    # stability 是删去约 10% 波长点后原赢家仍获胜的比例，不等同于厚度正确概率。
    """特征均不使用真实厚度：全谱 MSE 间隔、重采样胜者稳定率、前两候选厚度差和胜者索引。"""
    mse = ((reconstructed - observed[:, None, :]) ** 2).mean(axis=2)
    order = np.argsort(mse, axis=1)
    winner, second = order[:, 0], order[:, 1]
    best = mse[np.arange(len(mse)), winner]
    gap_ratio = (mse[np.arange(len(mse)), second] - best) / np.maximum(best, 1e-12)
    top_distance = np.mean(np.abs(candidates[np.arange(len(mse)), winner] - candidates[np.arange(len(mse)), second]), axis=1)
    rng = np.random.default_rng(seed)
    votes = np.zeros(len(mse), dtype=np.int32)
    points = reconstructed.shape[2]
    for _ in range(bootstrap):
        mask = rng.random(points) < 0.9
        masked = ((reconstructed[:, :, mask] - observed[:, None, mask]) ** 2).mean(axis=2)
        votes += np.argmin(masked, axis=1) == winner
    stability = votes / bootstrap
    return winner, gap_ratio, top_distance, stability


def select_thresholds(gap: np.ndarray, stability: np.ndarray, selected_mae: np.ndarray, calibration: np.ndarray) -> tuple[float, float, dict]:
    # 真值仅在 calibration 子集选择开发期阈值；test 子集不再回看真值调阈值。
    """只在校准半区选阈值：保证至少 40% 可输出单解，再最小化该部分的真实 MAE。"""
    best_choice = None
    for stable in (0.70, 0.80, 0.90, 0.95, 1.00):
        for relative_gap in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0):
            selected = calibration & (stability >= stable) & (gap >= relative_gap)
            coverage = selected[calibration].mean()
            if coverage < 0.40:
                continue
            mae = selected_mae[selected].mean()
            choice = (mae, -coverage, stable, relative_gap, int(selected.sum()))
            if best_choice is None or choice < best_choice:
                best_choice = choice
    if best_choice is None:
        # 极端情况下退化为稳定率门控，仍只依据校准集做出选择。
        stable, relative_gap = 0.70, 0.0
    else:
        _, _, stable, relative_gap, _ = best_choice
    selected = calibration & (stability >= stable) & (gap >= relative_gap)
    return stable, relative_gap, {"calibration_single_count": int(selected.sum()), "calibration_single_rate": float(selected[calibration].mean())}


def diverse_top3(candidates: np.ndarray, mse: np.ndarray, minimum_distance: float = 5.0) -> list[int]:
    # 多候选输出优先保留谱残差低且彼此厚度不同的 3 个解，避免返回三个近乎重复的向量。
    """按谱误差从小到大取最多三个厚度彼此有差异的候选；不足时按排名补足。"""
    ranking = list(np.argsort(mse))
    kept: list[int] = []
    for index in ranking:
        if all(np.mean(np.abs(candidates[index] - candidates[old])) > minimum_distance for old in kept):
            kept.append(int(index))
        if len(kept) == 3:
            return kept
    for index in ranking:
        if int(index) not in kept:
            kept.append(int(index))
        if len(kept) == 3:
            break
    return kept


def plot(root: Path, rows: list[dict]) -> None:
    high = [row for row in rows if row["decision"] == "single"]
    low = [row for row in rows if row["decision"] == "multiple"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist([float(row["selected_mae_nm"]) for row in high], bins=12, alpha=0.75, label="single-output test subset")
    ax.hist([float(row["selected_mae_nm"]) for row in low], bins=12, alpha=0.60, label="multiple-output test subset")
    ax.set(xlabel="Spectrum-selected MAE (nm)", ylabel="Number of samples", title="Calibration-gated selection error")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(root / "gated_selection_mae_distribution.png", dpi=170); plt.close(fig)


def report(root: Path, decision: dict, rows: list[dict]) -> None:
    test = [row for row in rows if row["split"] == "test"]
    high = [row for row in test if row["decision"] == "single"]
    low = [row for row in test if row["decision"] == "multiple"]
    avg = lambda values: float(np.mean(values)) if values else float("nan")
    high_mae = avg([float(row["selected_mae_nm"]) for row in high])
    low_best3 = avg([float(row["best_of_three_mae_nm"]) for row in low])
    test_selected = avg([float(row["selected_mae_nm"]) for row in test])
    test_best3 = avg([float(row["best_of_three_mae_nm"]) for row in test])
    text = f"""# Five-layer 候选可信度门控诊断报告

## 结果

候选生成器保持冻结：每个样品有 12 个经过有界 TMM 精修的候选。使用前 50 个合成样品做阈值校准、后 50 个样品做独立测试；校准只学习“何时输出一个候选”，没有把真实厚度输入选择规则。

- 阈值：波长重采样稳定率 ≥ **{decision['stability_threshold']:.2f}**，第一与第二候选的相对光谱 MSE 间隔 ≥ **{decision['gap_threshold']:.2f}**。
- 测试集中输出单解的比例：**{100 * len(high) / len(test):.1f}%**；其 spectrum-selected MAE：**{high_mae:.2f} nm**。
- 测试集中输出三候选的比例：**{100 * len(low) / len(test):.1f}%**；其 best-of-3 oracle MAE：**{low_best3:.2f} nm**。
- 不经门控的测试集 spectrum-selected MAE：**{test_selected:.2f} nm**；测试集 best-of-3 oracle MAE：**{test_best3:.2f} nm**。

![门控后单解误差分布](gated_selection_mae_distribution.png)

## 解释与边界

“稳定率”来自 20 次随机保留 90% 波长点后的候选胜者一致性；“MSE 间隔”衡量第一名是否明显优于第二名。二者都只来自输入光谱、TMM 和候选本身。

真实厚度只用于校准子集的阈值选择与测试子集的后验评估。因此，此结果衡量的是在本合成材料/范围分布上可迁移的先验，而不是对任意实测膜系的保证。对于被判为低可信的样品，系统应返回 3 个候选而不应伪装成唯一厚度。

本轮的负结果同样重要：低可信测试子集的 best-of-3 MAE 仍为 {low_best3:.2f} nm，未显示出“只要返回三个候选就能可靠覆盖真实值”。因此，稳定性门控目前只能作为保守的单解输出标记，不能替代更强的候选生成器；下一步应改进候选覆盖，而不是继续调高或调低门控阈值。
"""
    (root / "five_layer_candidate_confidence_report.md").write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    # =======================================================================
    # 运行顺序：读取候选 → GPU 重建光谱 → 无真值稳定性特征 → calibration 阈值
    #         → test 单解/多候选门控 → 保存决策。不会修改前两个程序的结果。
    # =======================================================================
    root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求使用 CUDA，但当前 PyTorch 无可用 CUDA")
    status(root, "loading_candidates", device=str(device), samples=args.samples, bootstrap=args.bootstrap)
    candidates, source_rows = parse_candidates(Path(args.candidates_dir) / "candidate_all_results.csv", args.samples)
    wavelength, profile_np = profiles(Path(args.material_dir), device)
    profile = torch.from_numpy(profile_np).to(device)
    # 复现候选实验相同 external Sobol 序列；真实标签不会进入特征或选择流程。
    raw_x, truth_t = make_data(args.samples, args.seed + 2, wavelength, profile, device, args.sim_batch)
    observed = raw_x[:, 0].cpu().numpy()
    truth = truth_t.numpy()
    status(root, "gpu_reconstruction", device=str(device), samples=args.samples)
    reconstructed = reconstruct_gpu(candidates, wavelength, profile, device, args.tmm_batch)
    mse = ((reconstructed - observed[:, None, :]) ** 2).mean(axis=2)
    winner, gap, top_distance, stability = candidate_features(reconstructed, observed, candidates, args.bootstrap, args.seed + 71)
    selected_mae = np.mean(np.abs(candidates[np.arange(args.samples), winner] - truth), axis=1)
    # 前半样本用于一次性校准阈值，后半样本用于独立评估门控是否有实际作用。
    calibration = np.arange(args.samples) < args.calibration_samples
    test = ~calibration
    stable_threshold, gap_threshold, calibration_info = select_thresholds(gap, stability, selected_mae, calibration)
    single = (stability >= stable_threshold) & (gap >= gap_threshold)
    rows: list[dict] = []
    for sample_id in range(args.samples):
        top3 = diverse_top3(candidates[sample_id], mse[sample_id])
        rows.append({
            "sample_id": sample_id, "split": "calibration" if calibration[sample_id] else "test",
            "decision": "single" if single[sample_id] else "multiple",
            "winner_candidate_id": int(winner[sample_id]),
            "winner_initial_type": source_rows[sample_id][winner[sample_id]]["initial_type"],
            "resampling_stability": float(stability[sample_id]), "relative_mse_gap": float(gap[sample_id]),
            "top_two_thickness_distance_nm": float(top_distance[sample_id]),
            "selected_mae_nm": float(selected_mae[sample_id]),
            "best_of_three_mae_nm": float(min(np.mean(np.abs(candidates[sample_id, index] - truth[sample_id])) for index in top3)),
            "top3_candidate_ids": json.dumps(top3),
        })
    decision = {
        "samples": args.samples, "calibration_samples": args.calibration_samples, "test_samples": int(test.sum()),
        "bootstrap_repeats": args.bootstrap, "stability_threshold": stable_threshold, "gap_threshold": gap_threshold,
        **calibration_info,
        "scope": "Thresholds selected on calibration subset only; true thickness is not used at inference.",
    }
    # 输出只记录决策与候选索引；源候选仍保存在第 2 步目录，保持可追溯。
    write_csv(root / "candidate_confidence_results.csv", rows)
    atomic_json(root / "five_layer_candidate_confidence_decision.json", decision)
    plot(root, rows); report(root, decision, rows)
    status(root, "complete", device=str(device), **decision)
    print(json.dumps(decision, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/five_layer_candidate_confidence_gating_v1")
    parser.add_argument("--candidates-dir", default="results/five_layer_multistart_tmm_candidates_v1")
    parser.add_argument("--material-dir", default="materials/refractiveindex_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--calibration-samples", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=20)
    parser.add_argument("--sim-batch", type=int, default=64)
    parser.add_argument("--tmm-batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=5101)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.samples, args.calibration_samples, args.bootstrap = 20, 10, 3
    if not 0 < args.calibration_samples < args.samples:
        raise ValueError("calibration-samples 必须大于 0 且小于 samples")
    try:
        run(args)
    except Exception as exc:
        root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
        with (root / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"error": repr(exc), "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
        status(root, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
