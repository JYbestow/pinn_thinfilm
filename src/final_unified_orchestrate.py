"""Run unified v2 physics pilots and formal fits serially on one GPU.

Formal hyperparameters are selected only from validation MAE in the pilot
files.  A failure is recorded and the next independent job continues.
"""
from __future__ import annotations

import argparse, csv, json, time, traceback
from pathlib import Path

import torch

from final_unified_train_physics import ROOT, run, write_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/final_unified_40_160_v2.yaml")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-pilots", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing silent CPU fallback")
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    root = ROOT / config["results_dir"]
    (root / "pilots").mkdir(exist_ok=True); (root / "main").mkdir(exist_ok=True)
    models = ["pinn_mse", "pinn_mse_d1", "pinn_multiscale", "tandem"]
    candidates = {m: ([0.0] if m == "tandem" else config["beta_candidates"]) for m in models}
    priors = {m: ([1e-4, 1e-3, 1e-2] if m == "tandem" else [0.0]) for m in models}
    pilots: list[dict] = []
    if not args.skip_pilots:
        for model in models:
            for beta in candidates[model]:
                for prior in priors[model]:
                    try:
                        existing = root / "pilots" / f"{model}_pilot_seed0_b{beta:g}_d10.001_p{prior:g}.json"
                        if args.resume and existing.exists():
                            pilots.append(json.loads(existing.read_text(encoding="utf-8")))
                            continue
                        write_json(root / "run_state.json", {"status": "running", "phase": "pilot", "model": model,
                                                              "beta": beta, "prior": prior, "time": time.strftime("%FT%T")})
                        pilots.append(run(config, model, beta, 0.001, prior, 0, True, args.resume))
                    except Exception as exc:
                        failure = {"time": time.strftime("%FT%T"), "phase": "pilot", "model": model,
                                   "beta": beta, "prior": prior, "error": repr(exc), "traceback": traceback.format_exc()}
                        with (root / "failure_log.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    finally:
                        torch.cuda.empty_cache()
    else:
        for path in (root / "pilots").glob("*.json"):
            pilots.append(json.loads(path.read_text(encoding="utf-8")))
    if not pilots:
        raise RuntimeError("no usable pilot result; formal training is unsafe")
    selected: list[dict] = []
    for model in models:
        rows = [r for r in pilots if r["model"] == model]
        if not rows:
            continue
        selected.append(min(rows, key=lambda r: r["best_validation_mae_nm"]))
    with (root / "tables" / "04_pilot_selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=selected[0].keys()); writer.writeheader(); writer.writerows(selected)
    for choice in selected:
        seeds = [0] if choice["model"] == "tandem" else config["model_seeds"]
        for seed in seeds:
            try:
                formal = root / "main" / f"{choice['model']}_formal_seed{seed}_b{choice['beta']:g}_d1{choice['d1_weight']:g}_p{choice['prior']:g}.json"
                if args.resume and formal.exists():
                    continue
                write_json(root / "run_state.json", {"status": "running", "phase": "main", "model": choice["model"],
                                                      "seed": seed, "selected_from_validation": choice, "time": time.strftime("%FT%T")})
                run(config, choice["model"], choice["beta"], choice["d1_weight"], choice["prior"], seed, False, args.resume)
            except Exception as exc:
                failure = {"time": time.strftime("%FT%T"), "phase": "main", "model": choice["model"], "seed": seed,
                           "error": repr(exc), "traceback": traceback.format_exc()}
                with (root / "failure_log.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(failure, ensure_ascii=False) + "\n")
            finally:
                torch.cuda.empty_cache()
    write_json(root / "run_state.json", {"status": "main_physics_complete", "next_required_phase": "external_evaluation",
                                          "time": time.strftime("%FT%T")})


if __name__ == "__main__":
    main()
