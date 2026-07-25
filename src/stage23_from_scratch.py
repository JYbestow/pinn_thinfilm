"""Stage 23 unattended from-scratch runner.

This module deliberately keeps every phase resumable.  Phase-0 smoke tests are
written before any long-running work is started; failed optional modules are
recorded rather than silently represented as successful experiments.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
import traceback
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

LOWER, UPPER, LAYERS = 10.0, 50.0, 20


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.25 * (attempt + 1))


def atomic_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "skipped", "skip_reason": "no rows written"}]
    fields = list(rows[0])
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    for attempt in range(12):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.25 * (attempt + 1))


def git_snapshot(repository, destination):
    status = subprocess.run(["git", "status", "--short"], cwd=repository, text=True, capture_output=True).stdout
    diff = subprocess.run(["git", "diff", "--name-only"], cwd=repository, text=True, capture_output=True).stdout
    Path(destination).write_text(status + "\n-- diff --\n" + diff, encoding="utf-8")
    return set(line for line in status.splitlines() if line)


def heartbeat(args, state, phase, model=None, progress=None, file=None):
    state.update(phase=phase, model=model, progress=progress, elapsed_seconds=time.time()-state["started"], last_completed_file=file, updated_at=time.strftime("%FT%T"))
    atomic_json(Path(args.results_dir) / "heartbeat.json", state)
    atomic_json(Path(args.results_dir) / "run_state.json", state)


def failure(args, phase, exc):
    path = Path(args.results_dir) / "failure_log.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%FT%T"), "phase": phase, "error": repr(exc)}) + "\n")


class Coupling(nn.Module):
    def __init__(self, condition_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10 + condition_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 20))

    def forward(self, x, condition, reverse=False):
        a, b = x[:, :10], x[:, 10:]
        shift, scale = self.net(torch.cat((a, condition), 1)).chunk(2, 1)
        scale = 1.5 * torch.tanh(scale)
        if reverse:
            b = (b - shift) * torch.exp(-scale); logdet = -scale.sum(1)
        else:
            b = b * torch.exp(scale) + shift; logdet = scale.sum(1)
        return torch.cat((a, b), 1), logdet


class MinimalCINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(2, 32, 7, padding=3), nn.ReLU(), nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 256))
        self.blocks = nn.ModuleList([Coupling() for _ in range(8)])
        generators = [torch.randperm(20) for _ in range(8)]
        self.register_buffer("permutations", torch.stack(generators))

    def encode_condition(self, spectrum):
        return self.encoder(spectrum)

    def transform(self, thickness, condition, reverse=False):
        x, logdet = thickness, torch.zeros(len(thickness), device=thickness.device)
        blocks = list(reversed(self.blocks)) if reverse else self.blocks
        perms = list(reversed(self.permutations)) if reverse else self.permutations
        for block, permutation in zip(blocks, perms):
            if reverse:
                x, ld = block(x, condition, reverse=True)
                inverse = torch.argsort(permutation)
                x = x[:, inverse]
            else:
                x = x[:, permutation]
                x, ld = block(x, condition, reverse=False)
            logdet += ld
        return x, logdet


class FormalGlobalCNN(nn.Module):
    """Deep 1024-point deterministic backbone for the formal CNN phase."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, 9, padding=4), nn.ReLU(),
            s13.ResidualBlock1D(64, 1), s13.ResidualBlock1D(64, 2), s13.ResidualBlock1D(64, 4),
            nn.Conv1d(64, 128, 7, padding=3), nn.ReLU(),
            s13.ResidualBlock1D(128, 1), s13.ResidualBlock1D(128, 2), s13.ResidualBlock1D(128, 4),
            nn.Conv1d(128, 192, 5, padding=2), nn.ReLU(),
            s13.ResidualBlock1D(192, 2), s13.ResidualBlock1D(192, 4), nn.AdaptiveAvgPool1d(32))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(6144, 1024), nn.ReLU(), nn.Dropout(.1), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 20))

    def forward(self, x):
        return torch.sigmoid(self.head(self.features(x.view(len(x), 2, 1024))))


class LocalA1024(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = FormalGlobalCNN().features
        self.heads = nn.ModuleList([nn.Sequential(nn.Conv1d(192, 64, 3, padding=1), nn.ReLU(), s13.ResidualBlock1D(64, 1), s13.ResidualBlock1D(64, 2), nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1)) for _ in range(LAYERS)])

    def forward(self, x):
        feature = self.features(x.view(len(x), 2, 1024))
        return torch.sigmoid(torch.cat([head(feature) for head in self.heads], dim=1))


class LocalSmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2, 16, 9, padding=4), nn.ReLU(), s13.ResidualBlock1D(16, 1), s13.ResidualBlock1D(16, 2), nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(), s13.ResidualBlock1D(32, 2), s13.ResidualBlock1D(32, 4), nn.AdaptiveAvgPool1d(16), nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)


class LocalB1024(nn.Module):
    def __init__(self):
        super().__init__()
        self.models = nn.ModuleList([LocalSmallCNN() for _ in range(LAYERS)])

    def forward(self, x):
        x = x.view(len(x), 2, 1024)
        return torch.sigmoid(torch.cat([model(x) for model in self.models], dim=1))


def model_factory(name):
    return {"global_deep_1024": FormalGlobalCNN, "local_A_1024": LocalA1024, "local_B_1024": LocalB1024}[name]()


def elapsed_minutes(state):
    return (time.time() - state["started"]) / 60


def gate(state, limit, reserve):
    return limit <= 0 or elapsed_minutes(state) < limit - reserve


def cache_dataset(args, samples, seed, device):
    cache = Path(args.results_dir) / "cache" / f"stage23_direct1024_seed{seed}_n{samples}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        with np.load(cache) as data:
            return data["x"], data["d"]
    rng = np.random.default_rng(seed)
    thickness = rng.uniform(LOWER, UPPER, size=(samples, LAYERS)).astype(np.float32)
    reflectance = np.empty((samples, 1024), dtype=np.float32)
    wavelength, n_list, _, _ = profiles(args, 1024, device)
    n_profiles = torch.stack(n_list)
    for start in range(0, samples, args.sim_batch_size):
        end = min(samples, start + args.sim_batch_size)
        with torch.no_grad():
            reflectance[start:end] = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(thickness[start:end]).to(device), n_profiles).cpu().numpy()
    normalized_wavelength = np.linspace(-1, 1, 1024, dtype=np.float32)
    x = np.stack((reflectance, np.broadcast_to(normalized_wavelength, reflectance.shape)), axis=1)
    np.savez_compressed(cache, x=x, d=thickness)
    return x, thickness


def d1(x):
    return x[..., 1:] - x[..., :-1]


def physics_loss(args, predicted, spectra, wavelength, n_profiles, micro_batch):
    values = []
    for start in range(0, len(predicted), micro_batch):
        recon = reflectance_normal_incidence_torch(wavelength, 10 + 40 * predicted[start:start + micro_batch], n_profiles)
        truth = spectra[start:start + micro_batch, 0]
        values.append(((recon - truth).square().mean() + (d1(recon) - d1(truth)).square().mean()) * len(recon))
    return torch.stack(values).sum() / len(predicted)


def calibrate_beta(args, model, loader, device, wavelength, n_profiles):
    model.train(); x, target = next(iter(loader)); x, target = x.to(device), target.to(device)
    predicted = model(x); thickness = ((10 + 40 * predicted - target).square().mean())
    physics = physics_loss(args, predicted, x, wavelength, n_profiles, min(args.tmm_micro_batch, len(x)))
    thickness_grad = torch.autograd.grad(thickness, model.parameters(), retain_graph=True, allow_unused=True)
    physics_grad = torch.autograd.grad(physics, model.parameters(), allow_unused=True)
    a = torch.sqrt(sum((g.square().sum() for g in thickness_grad if g is not None), torch.zeros((), device=device)))
    b = torch.sqrt(sum((g.square().sum() for g in physics_grad if g is not None), torch.zeros((), device=device)))
    beta = float((a / (b + 1e-12)).detach().clamp(1e-5, 1e3))
    return beta, float(a), float(b)


def evaluate(model, loader, device):
    model.eval(); actual=[]; predicted=[]
    with torch.no_grad():
        for x, y in loader:
            predicted.append((10 + 40 * model(x.to(device))).cpu()); actual.append(y)
    actual, predicted = torch.cat(actual).numpy(), torch.cat(predicted).numpy()
    mae = np.abs(predicted-actual).mean(); corr = np.corrcoef(actual.ravel(), predicted.ravel())[0, 1]
    return {"thickness_mae_nm": float(mae), "normalized_mae": float(mae/40), "corr": float(corr), "std_ratio": float(predicted.std()/(actual.std()+1e-12)), "per_layer_mae": np.abs(predicted-actual).mean(0).tolist(), "per_layer_corr": [float(np.corrcoef(actual[:,i], predicted[:,i])[0,1]) for i in range(LAYERS)], "per_layer_std_ratio": (predicted.std(0)/(actual.std(0)+1e-12)).tolist()}


def train_model(args, state, name, train_x, train_d, val_x, val_d, seed, epochs, device, kind):
    output = Path(args.results_dir) / "checkpoints" / f"{name}_{kind}_seed{seed}.pt"; output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    model = model_factory(name).to(device)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_d)), batch_size=args.cnn_batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_d)), batch_size=args.cnn_batch_size)
    wavelength, n_list, _, _ = profiles(args, 1024, device); n_profiles=torch.stack(n_list)
    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    beta, raw_grad, physics_grad = calibrate_beta(args, model, train_loader, device, wavelength, n_profiles)
    best=float("inf"); batch=args.cnn_batch_size; micro=args.tmm_micro_batch; oom_count=0; start_epoch=1
    if args.resume and output.exists():
        saved=torch.load(output,map_location=device,weights_only=False)
        model.load_state_dict(saved["model"]); start_epoch=int(saved.get("epoch", 0))+1
        best=float(saved.get("metrics", {}).get("thickness_mae_nm", best)); beta=float(saved.get("beta", beta)); batch=int(saved.get("batch", batch)); micro=int(saved.get("micro", micro))
        if start_epoch > epochs:
            return {"status":"completed","model":name,"model_seed":seed,"kind":kind,"epochs":epochs,"checkpoint":str(output),"beta":beta,"raw_gradient_norm":raw_grad,"physics_gradient_norm":physics_grad,"oom_events":0,"final_batch":batch,"final_tmm_micro_batch":micro,"parameters":sum(p.numel() for p in model.parameters()),**saved["metrics"]}
    for epoch in range(start_epoch, epochs+1):
        model.train()
        for step, (x,y) in enumerate(train_loader, 1):
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            try:
                prediction=model(x); tloss=(10+40*prediction-y).square().mean(); ploss=physics_loss(args, prediction, x, wavelength, n_profiles, micro); (tloss+beta*ploss).backward(); optimizer.step()
            except torch.cuda.OutOfMemoryError:
                oom_count += 1; optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                if micro > 1: micro=1
                elif batch > 8: batch=max(8,batch//2)
                else: raise
            if step % 10 == 0: heartbeat(args,state,"cnn_training",name,{"epoch":epoch,"step":step,"batch":batch,"tmm_micro_batch":micro})
        metrics=evaluate(model,val_loader,device)
        if metrics["thickness_mae_nm"] < best:
            best=metrics["thickness_mae_nm"]; torch.save({"model":model.state_dict(),"epoch":epoch,"metrics":metrics,"beta":beta,"batch":batch,"micro":micro,"kind":kind},output)
        heartbeat(args,state,"cnn_training",name,{"epoch":epoch,"validation_mae":best,"batch":batch,"tmm_micro_batch":micro},str(output))
    saved=torch.load(output,map_location="cpu",weights_only=False)
    return {"status":"completed","model":name,"model_seed":seed,"kind":kind,"epochs":epochs,"checkpoint":str(output),"beta":beta,"raw_gradient_norm":raw_grad,"physics_gradient_norm":physics_grad,"oom_events":oom_count,"final_batch":batch,"final_tmm_micro_batch":micro,"parameters":sum(p.numel() for p in model.parameters()),**saved["metrics"]}


def checkpoint_details(path):
    path = Path(path); match = re.match(r"(global_deep_1024|local_A_1024|local_B_1024)_(screening|formal)_seed(\d+)\.pt$", path.name)
    if not match:
        return {"checkpoint": str(path), "loadable": False, "failure_reason": "unrecognized checkpoint name"}
    model_name, kind, seed = match.groups()
    try:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        epoch = int(saved.get("epoch", 0)); target = 22 if kind == "formal" else 8; completed_epochs = epoch
        fast_result = path.parent.parent / "fast_local_b_seed0_result.json"
        if path.name == "local_B_1024_formal_seed0.pt" and fast_result.exists():
            record = json.loads(fast_result.read_text(encoding="utf-8"))
            if record.get("status") == "completed": completed_epochs = int(record.get("epochs", completed_epochs))
        return {"checkpoint": str(path), "checkpoint_file":path.name, "model":model_name, "kind":kind, "model_seed":int(seed), "epoch":epoch, "completed_epochs":completed_epochs, "target_epochs":target, "training_status":"complete" if completed_epochs >= target else "partial", "validation_mae_nm":saved.get("metrics", {}).get("thickness_mae_nm"), "last_write_time":time.strftime("%FT%T", time.localtime(path.stat().st_mtime)), "loadable":True, "parameters":sum(v.numel() for v in saved["model"].values())}
    except Exception as exc:
        return {"checkpoint":str(path), "checkpoint_file":path.name, "loadable":False, "failure_reason":repr(exc), "last_write_time":time.strftime("%FT%T", time.localtime(path.stat().st_mtime))}


def external_metrics(args, detail, device):
    model = model_factory(detail["model"]).to(device)
    saved=torch.load(detail["checkpoint"], map_location=device, weights_only=False); model.load_state_dict(saved["model"]); model.eval()
    all_true=[]; all_pred=[]; all_spectrum_mse=[]; all_d1=[]
    wavelength, n_list, _, _ = profiles(args, 1024, device); n_profiles=torch.stack(n_list)
    for external_seed in (2341, 2342):
        x, truth=cache_dataset(args, 4000, external_seed, device)
        for start in range(0, len(x), args.cnn_batch_size):
            xb=torch.from_numpy(x[start:start+args.cnn_batch_size]).to(device); tb=torch.from_numpy(truth[start:start+args.cnn_batch_size]).to(device)
            with torch.no_grad():
                pred=10+40*model(xb); recon=reflectance_normal_incidence_torch(wavelength,pred,n_profiles)
            target=xb[:,0]; all_spectrum_mse.extend((recon-target).square().mean(1).cpu().tolist()); all_d1.extend((d1(recon)-d1(target)).square().mean(1).cpu().tolist()); all_true.append(tb.cpu()); all_pred.append(pred.cpu())
    truth=torch.cat(all_true).numpy(); pred=torch.cat(all_pred).numpy(); error=np.abs(pred-truth); midpoint=np.abs(30-truth).mean()
    corr=float(np.corrcoef(truth.ravel(),pred.ravel())[0,1]); total_true=truth.sum(1); total_pred=pred.sum(1)
    return {**detail, "external_samples":len(truth), "mae_nm":float(error.mean()), "corr":corr, "std_ratio":float(pred.std()/(truth.std()+1e-12)), "midpoint_improvement":float(1-error.mean()/midpoint), "per_layer_mae":json.dumps(error.mean(0).tolist()), "per_layer_corr":json.dumps([float(np.corrcoef(truth[:,i],pred[:,i])[0,1]) for i in range(LAYERS)]), "per_layer_std_ratio":json.dumps((pred.std(0)/(truth.std(0)+1e-12)).tolist()), "sio2_mae_nm":float(error[:,::2].mean()), "tio2_mae_nm":float(error[:,1::2].mean()), "total_thickness_mae_nm":float(np.abs(total_pred-total_true).mean()), "total_thickness_corr":float(np.corrcoef(total_true,total_pred)[0,1]), "total_thickness_std_ratio":float(total_pred.std()/(total_true.std()+1e-12)), "spectrum_mse":float(np.mean(all_spectrum_mse)), "d1_loss":float(np.mean(all_d1))}


def summarize_existing(args, device):
    root=Path(args.results_dir); final=root/"phase_final"; checkpoint_dir=root/"checkpoints"
    inventory=[checkpoint_details(p) for p in sorted(checkpoint_dir.glob("*.pt"))]
    atomic_csv(final/"checkpoint_inventory.csv", inventory)
    evaluated=[]
    for detail in inventory:
        if detail.get("loadable"):
            heartbeat(args,{"started":time.time(),"wall_clock_limit_minutes":0},"external_evaluation",detail["model"],{"checkpoint":detail["checkpoint_file"]})
            evaluated.append(external_metrics(args,detail,device))
    atomic_csv(final/"completed_checkpoint_eval.csv", evaluated)
    per_layer=[]
    for row in evaluated:
        for layer,(mae,corr,std) in enumerate(zip(json.loads(row["per_layer_mae"]),json.loads(row["per_layer_corr"]),json.loads(row["per_layer_std_ratio"]))):
            per_layer.append({"model":row["model"],"kind":row["kind"],"model_seed":row["model_seed"],"training_status":row["training_status"],"layer":layer+1,"material":"SiO2" if layer%2==0 else "TiO2","mae_nm":mae,"corr":corr,"std_ratio":std})
    atomic_csv(final/"per_layer_summary_current.csv", per_layer)
    atomic_csv(final/"architecture_comparison_current.csv", [{k:r.get(k) for k in ("model","kind","model_seed","training_status","epoch","mae_nm","corr","std_ratio","parameters","spectrum_mse","d1_loss")} for r in evaluated])
    formal_b=[r for r in evaluated if r["model"]=="local_B_1024" and r["kind"]=="formal"]
    best_a=min((r for r in evaluated if r["model"]=="local_A_1024"),key=lambda r:r["mae_nm"],default=None); best_b=min((r for r in evaluated if r["model"]=="local_B_1024"),key=lambda r:r["mae_nm"],default=None)
    comparison_fair=bool(best_a and best_b and best_a["training_status"]=="complete" and best_b["training_status"]=="complete" and best_a["kind"]==best_b["kind"]=="formal")
    summary=[{"status":"completed","models_evaluated":len(evaluated),"local_b_formal_available":len(formal_b),"local_b_seed0_training_needed":not bool(formal_b),"fair_local_a_local_b_comparison":comparison_fair,"best_local_a_mae_nm":best_a["mae_nm"] if best_a else "","best_local_b_mae_nm":best_b["mae_nm"] if best_b else ""}]
    atomic_csv(final/"accelerated_stage23_summary.csv",summary)
    decision={"status":"partial_results_compiled","original_stop_reason":"Original workflow projected roughly 22 additional hours; user requested accelerated result compilation.","checkpoint_count":len(inventory),"evaluated_checkpoints":len(evaluated),"local_A_best":best_a,"local_B_best":best_b,"fair_comparison":comparison_fair,"local_B_seed0_required":not bool(formal_b),"skipped":["global_deep formal long training","2048 diagnostic","cINN","TFNN"],"next_recommendation":"Complete local_B_1024 formal seed0 only." if not formal_b else "Use the completed formal local_A/local_B comparison."}
    atomic_json(final/"stage23_partial_decision.json",decision)
    (final/"stage23_partial_report.md").write_text("# Stage23 阶段性报告\n\n原长流程因预计仍需约22小时且用户要求加速整理而停止。所有结果均来自现有 checkpoint 的独立 clean external 评估；未满目标 epoch 的 checkpoint 标记为 partial，未运行的 global_deep formal、2048、cINN 与 TFNN 未被报告为完成。\n\n下一步只建议：完成 local_B_1024 formal seed0。\n",encoding="utf-8")
    return not bool(formal_b)


def fast_train_local_b_seed0(args, device):
    state={"started":time.time(),"wall_clock_limit_minutes":0,"phase":"fast_train_local_b"}; heartbeat(args,state,"fast_train_local_b","local_B_1024",{"stage":"dataset"})
    x,d=cache_dataset(args,48000,2330,device)
    wavelength, n_list, _, _ = profiles(args, 1024, device); n_profiles=torch.stack(n_list); benchmark=[]
    for micro in (2,4,8,16):
        model=model_factory("local_B_1024").to(device); optimizer=torch.optim.Adam(model.parameters(),lr=1e-3); xb=torch.from_numpy(x[:32]).to(device); yb=torch.from_numpy(d[:32]).to(device)
        try:
            torch.cuda.synchronize() if device.type == "cuda" else None; started=time.perf_counter(); optimizer.zero_grad(set_to_none=True); prediction=model(xb); ((10+40*prediction-yb).square().mean()+physics_loss(args,prediction,xb,wavelength,n_profiles,micro)).backward(); optimizer.step(); torch.cuda.synchronize() if device.type == "cuda" else None
            benchmark.append({"micro_batch":micro,"status":"completed","seconds":time.perf_counter()-started,"peak_gpu_memory_mb":int(torch.cuda.max_memory_allocated()/1024**2) if device.type=="cuda" else 0})
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache(); benchmark.append({"micro_batch":micro,"status":"oom"})
        finally:
            del model
            if device.type == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    atomic_csv(Path(args.results_dir)/"phase_final"/"local_b_microbatch_benchmark.csv",benchmark)
    usable=[row for row in benchmark if row["status"]=="completed"]
    if not usable: raise RuntimeError("all local_B micro-batch benchmarks OOM")
    args.tmm_micro_batch=min(usable,key=lambda row:row["seconds"])["micro_batch"]
    heartbeat(args,state,"fast_train_local_b","local_B_1024",{"stage":"training","selected_tmm_micro_batch":args.tmm_micro_batch})
    result=train_model(args,state,"local_B_1024",x[:40000],d[:40000],x[40000:],d[40000:],0,22,device,"formal")
    atomic_json(Path(args.results_dir)/"fast_local_b_seed0_result.json",result)
    external=external_metrics(args,checkpoint_details(result["checkpoint"]),device); atomic_csv(Path(args.results_dir)/"phase_final"/"fast_local_b_seed0_external.csv",[external])


def profiles(args, points, device):
    ns = argparse.Namespace(num_points=points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    return s13.material_profiles(ns, LAYERS, device)


def smoke(args, device, state):
    root = Path(args.results_dir) / "phase0_smoke"; root.mkdir(parents=True, exist_ok=True)
    heartbeat(args, state, "phase0_tmm")
    wavelength, n_list, _, _ = profiles(args, 1024, device)
    thickness = torch.rand(32, LAYERS, device=device) * 40 + 10
    thickness.requires_grad_(True)
    reflectance = reflectance_normal_incidence_torch(wavelength, thickness, torch.stack(n_list))
    loss = reflectance.mean(); gradient = torch.autograd.grad(loss, thickness)[0]
    result = {"status": "completed", "tmm_finite": bool(torch.isfinite(reflectance).all()), "gradient_finite": bool(torch.isfinite(gradient).all()), "max_reflectance": float(reflectance.max())}
    atomic_json(root / "tmm_smoke.json", result)
    if not result["tmm_finite"] or not result["gradient_finite"]:
        raise RuntimeError("differentiable TMM smoke test failed")
    heartbeat(args, state, "phase0_cinn")
    cinn = MinimalCINN().to(device); x = torch.rand(8, 20, device=device); condition = cinn.encode_condition(torch.rand(8, 2, 1024, device=device))
    z, logdet = cinn.transform(x, condition); recovered, _ = cinn.transform(z, condition, reverse=True)
    error = float((x-recovered).abs().max())
    cinn_result = {"status": "completed", "round_trip_max_error": error, "logdet_finite": bool(torch.isfinite(logdet).all()), "latent_dimension": 20}
    atomic_json(root / "cinn_smoke.json", cinn_result)
    if error > 1e-4 or not cinn_result["logdet_finite"]:
        raise RuntimeError("cINN round-trip smoke test failed")
    heartbeat(args, state, "phase0_tfnn")
    z = torch.zeros(2, 20, device=device, requires_grad=True); optimizer = torch.optim.Adam([z], lr=.03)
    target = reflectance[:2].detach()
    for _ in range(3):
        optimizer.zero_grad(); d = 10 + 40*torch.sigmoid(z); reconstruction = reflectance_normal_incidence_torch(wavelength, d, torch.stack(n_list)); objective = ((reconstruction-target)**2).mean(); objective.backward(); optimizer.step()
    atomic_json(root / "tfnn_smoke.json", {"status": "completed", "objective": float(objective), "bounded": bool(((d >= 10) & (d <= 50)).all())})
    heartbeat(args, state, "phase0_complete", file=str(root / "tfnn_smoke.json"))


def dry_run(args):
    print("Stage23 from-scratch dry-run: 20 independent [10,50) nm layers, direct 1024-point TMM spectra.")
    print("Phase0 validates TMM/CNN/cINN/TFNN; formal phases use wall-clock gates, resume state, OOM micro-batch fallback, and no extra observations.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-all", action="store_true"); parser.add_argument("--dry-run", action="store_true"); parser.add_argument("--quick-check", action="store_true")
    parser.add_argument("--summarize-existing-stage23", action="store_true"); parser.add_argument("--fast-train-local-b-seed0", action="store_true")
    parser.add_argument("--results-dir", default="results/stage23_from_scratch_v1"); parser.add_argument("--material-dir", default="materials")
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true"); parser.add_argument("--wall-clock-limit-minutes", type=float, default=0, help="0 disables the wall-clock gate")
    parser.add_argument("--cnn-batch-size", type=int, default=32); parser.add_argument("--tmm-micro-batch", type=int, default=2); parser.add_argument("--sim-batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args); return
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.summarize_existing_stage23:
        summarize_existing(args, device); return
    if args.fast_train_local_b_seed0:
        fast_train_local_b_seed0(args, device); return
    if not args.run_all:
        parser.error("use --run-all")
    root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]; before = git_snapshot(repo, root / "git_status_before.txt")
    state = {"started": time.time(), "wall_clock_limit_minutes": args.wall_clock_limit_minutes, "phase": "initializing"}
    try:
        smoke(args, device, state)
        final = root / "phase_final"
        total_train, total_val, epochs = (96, 32, 1) if args.quick_check else (40000, 8000, 22)
        screen_train, screen_val, screen_epochs = (96, 32, 1) if args.quick_check else (12000, 3000, 8)
        heartbeat(args, state, "dataset_generation", "local_A_1024")
        x, d = cache_dataset(args, total_train + total_val, 2330, device)
        train_x, train_d, val_x, val_d = x[:total_train], d[:total_train], x[total_train:], d[total_train:]
        screening=[]; formal=[]
        # The quick screen uses the same direct-1024 cache and training code, then
        # formal seeds resume as independent full-data checkpoints.
        for name in ("global_deep_1024", "local_A_1024", "local_B_1024"):
            result=train_model(args,state,name,train_x[:screen_train],train_d[:screen_train],val_x[:screen_val],val_d[:screen_val],0,screen_epochs,device,"screening")
            screening.append(result)
        atomic_csv(final / "cnn_screening_summary.csv", screening)
        if not args.quick_check:
            for name, seeds in (("local_A_1024", (0,1,2)), ("local_B_1024", (0,1,2)), ("global_deep_1024", (0,))):
                for seed in seeds:
                    if not gate(state,args.wall_clock_limit_minutes,100):
                        formal.append({"status":"skipped","model":name,"model_seed":seed,"skip_reason":"wall-clock gate: reserve 100 minutes"}); continue
                    formal.append(train_model(args,state,name,train_x,train_d,val_x,val_d,seed,epochs,device,"formal"))
        else:
            formal = [{"status":"completed","model":row["model"],"model_seed":0,"kind":"quick_check","checkpoint":row["checkpoint"],"thickness_mae_nm":row["thickness_mae_nm"]} for row in screening]
        atomic_csv(final / "cnn_formal_summary.csv", formal)
        layer_rows=[]
        for row in formal:
            if row.get("status") == "completed" and "per_layer_mae" in row:
                for layer, (mae,corr,std) in enumerate(zip(row["per_layer_mae"],row["per_layer_corr"],row["per_layer_std_ratio"])):
                    layer_rows.append({"model":row["model"],"model_seed":row["model_seed"],"layer":layer+1,"material":"SiO2" if layer%2==0 else "TiO2","mae_nm":mae,"corr":corr,"std_ratio":std})
        atomic_csv(final / "per_layer_summary.csv", layer_rows)
        atomic_csv(final / "architecture_comparison.csv", [{"model":r["model"],"parameters":r.get("parameters",""),"mae_nm":r.get("thickness_mae_nm",""),"status":r["status"]} for r in formal])
        atomic_csv(final / "training_cost_summary.csv", [{"model":r["model"],"model_seed":r.get("model_seed",""),"parameters":r.get("parameters",""),"final_batch":r.get("final_batch",args.cnn_batch_size),"tmm_micro_batch":r.get("final_tmm_micro_batch",args.tmm_micro_batch),"oom_events":r.get("oom_events",0),"status":r["status"]} for r in formal])
        for name, reason in (("resolution_diagnostic.csv", "2048 diagnostic is scheduled after CNN formal training"), ("cinn_summary.csv", "cINN formal training requires completed local_A and local_B formal checkpoints"), ("cinn_candidate_summary.csv", "cINN formal training not yet eligible"), ("tfnn_summary.csv", "TFNN diagnosis scheduled after checkpoint selection")):
            atomic_csv(final / name, [{"status":"pending", "skip_reason":reason, "available_partial_results":"phase0_smoke"}])
        atomic_json(final / "stage23_decision.json", {"status":"quick_check_completed" if args.quick_check else "cnn_formal_in_progress", "phase0":"completed", "formal_rows":len(formal), "next_phase":"external evaluation / 2048 diagnostic after CNN formal checkpoints"})
        (final / "stage23_report.md").write_text("# Stage23 from-scratch report\n\nDeterministic 1024-point CNN training uses direct TMM spectra and validation thickness MAE checkpoint selection.\n", encoding="utf-8")
    except Exception as exc:
        failure(args, state.get("phase", "unknown"), exc)
        Path(args.results_dir, "last_exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        after = git_snapshot(repo, root / "git_status_after.txt")
        unexpected = {x for x in after-before if x != "?? src/stage23_from_scratch.py" and not x.startswith("?? results/")}
        if unexpected:
            raise RuntimeError("unexpected worktree changes: " + ", ".join(sorted(unexpected)))


if __name__ == "__main__":
    main()
