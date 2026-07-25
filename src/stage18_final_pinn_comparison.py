"""Stage 18: formal CNN-NN versus strict CNN-PINN comparison for one R(lambda)."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


METHODS = ("cnn_nn", "cnn_pinn_mse", "cnn_pinn_mse_d1", "cnn_pinn_multiscale")
SCRIPT = "stage18_final_pinn_comparison.py"


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_csv(text, cast=str):
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def material_hashes(directory):
    return {p.name: sha256(p) for p in sorted(Path(directory).glob("*.txt"))}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nm_to_norm(y, args):
    return (y - args.thickness_min) / (args.thickness_max - args.thickness_min)


def norm_to_nm(y, args):
    return args.thickness_min + (args.thickness_max - args.thickness_min) * y


def git_state(repo, destination):
    status = subprocess.run(["git", "status", "--short"], cwd=repo, text=True, capture_output=True).stdout
    diff = subprocess.run(["git", "diff", "--name-only"], cwd=repo, text=True, capture_output=True).stdout
    Path(destination).write_text("git status --short\n" + status + "\ngit diff --name-only\n" + diff, encoding="utf-8")
    return set(x.strip() for x in status.splitlines() if x.strip()), set(x.strip() for x in diff.splitlines() if x.strip())


def device_for(value):
    if value == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(value)


def build_dataset(args, external, device):
    phase = Path(args.results_dir) / "phase_data"
    phase.mkdir(parents=True, exist_ok=True)
    base = {"seed": args.external_seed if external else args.dataset_seed, "samples": args.external_samples if external else args.num_samples,
            "points": args.num_points, "layers": 20, "range": [args.thickness_min, args.thickness_max], "wavelength": [400.0,900.0],
            "material_hashes": material_hashes(args.material_dir), "external": external}
    filename = "external_dataset" if external else "dataset"
    data_path, manifest_path = phase / f"{filename}.npz", phase / f"{filename}_manifest.json"
    if args.resume and data_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == base:
            with np.load(data_path) as z:
                return {key: z[key] for key in z.files}, manifest
    ns = argparse.Namespace(num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    wavelength, n_list, _, _ = s13.material_profiles(ns, 20, device)
    rng = np.random.default_rng(base["seed"])
    y = rng.uniform(args.thickness_min, args.thickness_max, (base["samples"], 20)).astype(np.float32)
    r = np.empty((len(y), args.num_points), dtype=np.float32)
    profiles = torch.stack(n_list, dim=0)
    for start in range(0, len(y), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(y))
        with torch.no_grad():
            r[start:end] = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(y[start:end]).to(device), profiles).cpu().numpy()
    wl = wavelength.cpu().numpy().astype(np.float32)
    wl_norm = (2.0 * (wl - 400.0) / 500.0 - 1.0).astype(np.float32)
    x = np.stack((r, np.broadcast_to(wl_norm, r.shape)), axis=1).astype(np.float32)
    data = {"x": x, "y": y, "r": r, "wavelength": wl}
    if not external:
        idx = rng.permutation(len(y)); n_train, n_val = int(.70*len(y)), int(.15*len(y))
        data.update(train_idx=idx[:n_train], val_idx=idx[n_train:n_train+n_val], test_idx=idx[n_train+n_val:])
        np.savez_compressed(phase / "split_indices.npz", train_idx=data["train_idx"], val_idx=data["val_idx"], test_idx=data["test_idx"])
    np.savez_compressed(data_path, **data)
    manifest = {"script": SCRIPT, "created": datetime.now().isoformat(timespec="seconds"), "config": base,
                "single_reflection_only": True, "external_not_used_for_selection": external, "spectrum_generation_count": 1}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data, manifest


def attach_tmm(data, args, device):
    ns = argparse.Namespace(num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    wavelength, n_list, _, _ = s13.material_profiles(ns, 20, device)
    data["wavelength_torch"] = wavelength
    data["n_profiles"] = torch.stack(n_list, dim=0)
    return data


def loader(data, idx, args, seed, shuffle):
    ds = TensorDataset(torch.from_numpy(data["x"][idx]), torch.from_numpy(data["y"][idx]))
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, generator=generator if shuffle else None, num_workers=args.num_workers)


def physical_variant(method):
    return {"cnn_pinn_mse": "mse", "cnn_pinn_mse_d1": "mse_d1", "cnn_pinn_multiscale": "multiscale"}.get(method)


def component_loss(method, recon, target, references):
    raw = s13.raw_physics_components(recon, target)
    variant = physical_variant(method)
    if variant is None:
        return torch.zeros((), device=recon.device), raw
    loss, _ = s13.normalized_physics_loss(variant, raw, references)
    return loss, raw


def grad_norm(grads, device):
    parts = [g.detach().reshape(-1) for g in grads if g is not None]
    v = torch.cat(parts) if parts else torch.zeros(1, device=device)
    return float(torch.linalg.vector_norm(v).cpu()), bool(torch.isfinite(v).all())


def calibrate_beta(model, method, batch, data, args, device):
    xb, yb = (v.to(device) for v in batch)
    pred = model(xb.view(len(xb), -1))
    thickness = F.mse_loss(pred, nm_to_norm(yb, args))
    recon = reflectance_normal_incidence_torch(data["wavelength_torch"], norm_to_nm(pred,args), data["n_profiles"])
    references = s13.make_component_references(s13.raw_physics_components(recon, xb[:,0]))
    physics, _ = component_loss(method, recon, xb[:,0], references)
    params = [p for p in model.parameters() if p.requires_grad]
    gt = torch.autograd.grad(thickness, params, retain_graph=True, allow_unused=True)
    gp = torch.autograd.grad(physics, params, allow_unused=True)
    nt, ft = grad_norm(gt,device); np_, fp = grad_norm(gp,device)
    if not (ft and fp and np_ > 0):
        raise RuntimeError(f"Invalid strict-TMM gradient for {method}: thickness={nt}, physics={np_}")
    beta_raw = args.physics_gradient_target*nt/(np_+1e-12)
    beta = float(np.clip(beta_raw, 1e-4, .5))
    return beta, references, {"method":method,"grad_norm_thickness":nt,"grad_norm_physics":np_,"calibrated_beta":beta,
                               "calibrated_weighted_gradient_ratio":beta*np_/(nt+1e-12),"beta_clipped":bool(beta!=beta_raw)}


def predict(model, data, indices, args, device):
    model.eval(); output=[]; start=time.time()
    with torch.no_grad():
        for begin in range(0,len(indices),args.batch_size):
            sl=indices[begin:begin+args.batch_size]; xb=torch.from_numpy(data["x"][sl]).to(device)
            output.append(norm_to_nm(model(xb.view(len(xb),-1)),args).cpu().numpy())
    return np.concatenate(output).astype(np.float32), (time.time()-start)/max(len(indices),1)


def spectrum_metrics(pred, true, spectra, data, args, device):
    rec=[]
    for begin in range(0,len(pred),args.sim_batch_size):
        with torch.no_grad(): rec.append(reflectance_normal_incidence_torch(data["wavelength_torch"],torch.from_numpy(pred[begin:begin+args.sim_batch_size]).to(device),data["n_profiles"]).cpu().numpy())
    rec=np.concatenate(rec); diff=rec-spectra
    d1=(rec[:,1:]-rec[:,:-1])-(spectra[:,1:]-spectra[:,:-1])
    raw=s13.raw_physics_components(torch.from_numpy(rec),torch.from_numpy(spectra))
    corrs=[];ratios=[];layer=[]
    for i in range(20):
        corr=s8.safe_pearson_corr(true[:,i],pred[:,i]);ratio=float(np.std(pred[:,i])/(np.std(true[:,i])+1e-12));corrs.append(corr);ratios.append(ratio)
        layer.append({"layer_index":i+1,"material":"SiO2" if i%2==0 else "TiO2","layer_mae_nm":float(np.mean(np.abs(pred[:,i]-true[:,i]))),"layer_corr":corr,"layer_std_ratio":ratio})
    fc=np.asarray([x for x in corrs if np.isfinite(x)]);fr=np.asarray([x for x in ratios if np.isfinite(x)])
    even=np.arange(20)%2==0
    return {"mae_nm":float(np.mean(np.abs(pred-true))),"median_sample_mae_nm":float(np.median(np.mean(np.abs(pred-true),axis=1))),"normalized_mae":float(np.mean(np.abs(pred-true))/40),
            "mean_layer_corr":float(fc.mean()) if len(fc) else 0.,"median_layer_corr":float(np.median(fc)) if len(fc) else 0.,"mean_std_ratio":float(fr.mean()) if len(fr) else 0.,"median_std_ratio":float(np.median(fr)) if len(fr) else 0.,
            "spectrum_mse":float(np.mean(diff*diff)),"first_derivative_spectrum_mse":float(np.mean(d1*d1)),"multiscale_spectrum_loss":float(raw["multiscale"]),"SiO2_mae_nm":float(np.mean(np.abs(pred[:,even]-true[:,even]))),"TiO2_mae_nm":float(np.mean(np.abs(pred[:,~even]-true[:,~even]))),"per_layer":layer,"recon":rec}


def train_method(method, seed, data, args, output, device, started):
    output=Path(output); output.mkdir(parents=True,exist_ok=True); checkpoint=Path(args.results_dir)/"checkpoints"/f"{method}_seed{seed}.pt";checkpoint.parent.mkdir(exist_ok=True)
    summary_path,manifest_path=output/"summary.csv",output/"manifest.json"
    config={"method":method,"seed":seed,"samples":args.num_samples,"points":args.num_points,"epochs":args.epochs,"batch":args.batch_size,"dataset_seed":args.dataset_seed,"target_beta_mode":"auto_calibrated","materials":material_hashes(args.material_dir)}
    h=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if args.resume and checkpoint.exists() and summary_path.exists() and manifest_path.exists() and json.loads(manifest_path.read_text()).get("config_hash")==h:
        return next(csv.DictReader(summary_path.open(encoding="utf-8"))), checkpoint
    if time.time()-started>args.max_runtime_seconds:
        raise TimeoutError("30 minute cap reached before starting a new model.")
    set_seed(seed); model=s13.Stage13CNN(2,args.num_points,20).to(device); params=sum(p.numel() for p in model.parameters())
    train_loader=loader(data,data["train_idx"],args,seed,True);val_loader=loader(data,data["val_idx"],args,seed,False)
    variant=physical_variant(method); beta=0.;refs=None;calibration={"method":method,"grad_norm_thickness":np.nan,"grad_norm_physics":np.nan,"calibrated_beta":0.,"calibrated_weighted_gradient_ratio":0.,"beta_clipped":False}
    if variant: beta,refs,calibration=calibrate_beta(model,method,next(iter(train_loader)),data,args,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay);best=float("inf");best_epoch=0;history=[];runtime=time.time();peak=0
    diagnostic=next(iter(val_loader))
    for epoch in range(1,args.epochs+1):
        active=0. if not variant or epoch==1 else (.5*beta if epoch in (2,3) else beta)
        model.train();total=[];thick=[];phys=[]
        for xb,yb in train_loader:
            xb,yb=xb.to(device),yb.to(device); pred=model(xb.view(len(xb),-1));lt=F.mse_loss(pred,nm_to_norm(yb,args));lp=None
            if active>0:
                recon=reflectance_normal_incidence_torch(data["wavelength_torch"],norm_to_nm(pred,args),data["n_profiles"]);lp,_=component_loss(method,recon,xb[:,0],refs)
            loss=lt if lp is None else lt+active*lp;optimizer.zero_grad();loss.backward();optimizer.step();total.append(float(loss.detach().cpu()));thick.append(float(lt.detach().cpu()));phys.append(float(lp.detach().cpu()) if lp is not None else np.nan)
        model.eval();vp=[]
        with torch.no_grad():
            for xb,_ in val_loader: vp.append(norm_to_nm(model(xb.to(device).view(len(xb),-1)),args).cpu().numpy())
        vp=np.concatenate(vp);vm=spectrum_metrics(vp,data["y"][data["val_idx"]],data["r"][data["val_idx"]],data,args,device);val_mae=vm["mae_nm"]
        ratio=np.nan
        if active>0:
            xb,yb=(x.to(device) for x in diagnostic);pp=model(xb.view(len(xb),-1));lt=F.mse_loss(pp,nm_to_norm(yb,args));recon=reflectance_normal_incidence_torch(data["wavelength_torch"],norm_to_nm(pp,args),data["n_profiles"]);lp,_=component_loss(method,recon,xb[:,0],refs);g1=torch.autograd.grad(lt,[p for p in model.parameters() if p.requires_grad],retain_graph=True,allow_unused=True);g2=torch.autograd.grad(lp,[p for p in model.parameters() if p.requires_grad],allow_unused=True);n1,_=grad_norm(g1,device);n2,finite=grad_norm(g2,device);ratio=active*n2/(n1+1e-12)
            if not finite or n2<=0: raise RuntimeError(f"Non-finite/nonzero physics gradient: {method} seed={seed} epoch={epoch}")
        if device.type=="cuda": peak=max(peak,torch.cuda.max_memory_allocated(device))
        history.append({"method":method,"seed":seed,"epoch":epoch,"active_beta":active,"train_total_loss":np.mean(total),"train_thickness_loss":np.mean(thick),"train_physics_loss":np.nanmean(phys) if active>0 else np.nan,"validation_mae_nm":val_mae,"validation_spectrum_mse":vm["spectrum_mse"],"weighted_gradient_ratio":ratio})
        print(f"{method} seed={seed} epoch={epoch}/{args.epochs} beta={active:.5g} val_mae={val_mae:.4f}")
        if val_mae<best: best,best_epoch=val_mae,epoch;torch.save(model.state_dict(),checkpoint)
    model.load_state_dict(torch.load(checkpoint,map_location=device));pred_test,infer=predict(model,data,data["test_idx"],args,device);tm=spectrum_metrics(pred_test,data["y"][data["test_idx"]],data["r"][data["test_idx"]],data,args,device)
    summary={"method":method,"seed":seed,"best_epoch":best_epoch,"best_val_mae_nm":best,"calibrated_beta":beta,"target_beta_mode":"auto_calibrated" if variant else "none","final_weighted_gradient_ratio":next((x["weighted_gradient_ratio"] for x in reversed(history) if np.isfinite(x["weighted_gradient_ratio"])),np.nan),"training_time_seconds":time.time()-runtime,"inference_seconds_per_sample":infer,"gpu_peak_memory_bytes":peak,"parameter_count":params,**{k:v for k,v in tm.items() if k not in {"per_layer","recon"}}}
    write_csv(summary_path,[summary]);write_csv(output/"training_history.csv",history);write_csv(output/"per_layer.csv",[dict(method=method,seed=seed,**r) for r in tm["per_layer"]]);np.savez_compressed(output/"test_predictions.npz",prediction=pred_test,true=data["y"][data["test_idx"]])
    manifest_path.write_text(json.dumps({"script":SCRIPT,"config":config,"config_hash":h,"calibrated_beta":beta,"target_beta_mode":summary["target_beta_mode"],"selected_from_test":False},indent=2),encoding="utf-8")
    return summary,checkpoint


def aggregate(rows):
    out=[]
    fields=("mae_nm","mean_layer_corr","mean_std_ratio","spectrum_mse","multiscale_spectrum_loss","first_derivative_spectrum_mse","SiO2_mae_nm","TiO2_mae_nm","training_time_seconds")
    for method in METHODS:
        group=[r for r in rows if r["method"]==method]; row={"method":method,"num_seeds":len(group)}
        for key in fields:
            if key not in group[0]:
                continue
            x=np.asarray([float(r[key]) for r in group],float);row[f"{key}_mean"]=float(x.mean());row[f"{key}_std"]=float(x.std(ddof=1)) if len(x)>1 else 0.
        if "calibrated_beta" in group[0]:
            row["calibrated_beta_mean"]=float(np.nanmean([float(r["calibrated_beta"]) for r in group]))
        out.append(row)
    base=next(r for r in out if r["method"]=="cnn_nn")
    for row in out:
        row["mae_improvement_vs_nn_nm"]=base["mae_nm_mean"]-row["mae_nm_mean"];row["mae_improvement_vs_nn_percent"]=100*row["mae_improvement_vs_nn_nm"]/(base["mae_nm_mean"]+1e-12);row["seed_std_reduction_percent"]=100*(1-row["mae_nm_std"]/(base["mae_nm_std"]+1e-12))
    return out


def bootstrap_difference(pinn, nn, rng, draws=10000):
    values=pinn-nn;n=len(values);samples=rng.integers(0,n,(draws,n));means=values[samples].mean(1);return float(means.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))


def external_evaluation(data, checkpoints, args, device):
    phase=Path(args.results_dir)/"phase_external_test";phase.mkdir(exist_ok=True);rows=[];per_layer=[];preds={};per_sample=[]
    all_idx=np.arange(len(data["y"]))
    for method in METHODS:
        pieces=[]
        for seed in parse_csv(args.model_seeds,int):
            model=s13.Stage13CNN(2,args.num_points,20).to(device);model.load_state_dict(torch.load(checkpoints[(method,seed)],map_location=device));pred,infer=predict(model,data,all_idx,args,device);metrics=spectrum_metrics(pred,data["y"],data["r"],data,args,device);rows.append({"method":method,"seed":seed,"inference_seconds_per_sample":infer,**{k:v for k,v in metrics.items() if k not in {"per_layer","recon"}}});per_layer.extend([dict(method=method,seed=seed,**x) for x in metrics["per_layer"]]);pieces.append(pred)
        ensemble=np.mean(pieces,axis=0);preds[method]=ensemble
        for i,value in enumerate(np.mean(np.abs(ensemble-data["y"]),axis=1)): per_sample.append({"method":method,"sample_index":i,"sample_mae_nm":float(value)})
    write_csv(phase/"external_seed_summary.csv",rows);write_csv(phase/"external_per_layer.csv",per_layer);write_csv(phase/"external_per_sample.csv",per_sample)
    agg=aggregate(rows);write_csv(phase/"external_method_aggregate.csv",agg)
    nn_mae=np.mean(np.abs(preds["cnn_nn"]-data["y"]),axis=1);rng=np.random.default_rng(1818);paired=[]
    for method in METHODS[1:]:
        method_mae=np.mean(np.abs(preds[method]-data["y"]),axis=1);mean,low,high=bootstrap_difference(method_mae-nn_mae,np.zeros_like(nn_mae),rng)
        # spectrum-improved but thickness-worse uses ensemble reconstructions.
        nn_spec=spectrum_metrics(preds["cnn_nn"],data["y"],data["r"],data,args,device)["spectrum_mse"]
        # Per-sample physical spectra are expensive but bounded at 3000 x 3 variants.
        pinn_spec=[];base_spec=[]
        for start in range(0,len(data["y"]),args.sim_batch_size):
            target=data["r"][start:start+args.sim_batch_size]
            with torch.no_grad():
                a=reflectance_normal_incidence_torch(data["wavelength_torch"],torch.from_numpy(preds[method][start:start+args.sim_batch_size]).to(device),data["n_profiles"]).cpu().numpy();b=reflectance_normal_incidence_torch(data["wavelength_torch"],torch.from_numpy(preds["cnn_nn"][start:start+args.sim_batch_size]).to(device),data["n_profiles"]).cpu().numpy()
            pinn_spec.append(np.mean((a-target)**2,axis=1));base_spec.append(np.mean((b-target)**2,axis=1))
        pinn_spec=np.concatenate(pinn_spec);base_spec=np.concatenate(base_spec)
        paired.append({"comparison":f"{method}_vs_cnn_nn","paired_mae_difference_nm":float(method_mae.mean()-nn_mae.mean()),"bootstrap_ci_low_nm":low,"bootstrap_ci_high_nm":high,"pinn_better_ratio":float(np.mean(method_mae<nn_mae)),"spectrum_improved_thickness_worsened_ratio":float(np.mean((pinn_spec<base_spec)&(method_mae>nn_mae))),"ensemble_nn_spectrum_mse":nn_spec})
    write_csv(phase/"paired_bootstrap.csv",paired);return rows,agg,per_layer,paired,preds


def plots(training_rows, external_agg, external_layers, output):
    output=Path(output);names=[r["method"] for r in external_agg]
    def chart(key,file,label):
        plt.figure(figsize=(8,4));plt.bar(names,[float(r[f"{key}_mean"]) for r in external_agg],yerr=[float(r[f"{key}_std"]) for r in external_agg]);plt.xticks(rotation=18,ha="right");plt.ylabel(label);plt.tight_layout();plt.savefig(output/file,dpi=200);plt.close()
    chart("mae_nm","method_mae_comparison.png","External thickness MAE (nm)");chart("mean_layer_corr","method_corr_comparison.png","Mean layer correlation");chart("mean_std_ratio","method_std_ratio_comparison.png","Mean std ratio");chart("spectrum_mse","method_spectrum_mse_comparison.png","Spectrum MSE")
    plt.figure(figsize=(10,4))
    for m in METHODS:
        x=[r for r in external_layers if r["method"]==m];by={int(r["layer_index"]):[] for r in x}
        for r in x:by[int(r["layer_index"])].append(float(r["layer_mae_nm"]))
        plt.plot(range(1,21),[np.mean(by[i]) for i in range(1,21)],marker="o",label=m)
    plt.xlabel("Layer");plt.ylabel("MAE (nm)");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(output/"per_layer_mae_comparison.png",dpi=200);plt.close()
    plt.figure(figsize=(9,4))
    for m in METHODS:
        x=[r for r in training_rows if r["method"]==m];plt.plot([int(r["epoch"]) for r in x],[float(r["validation_mae_nm"]) for r in x],label=m)
    plt.xlabel("Epoch");plt.ylabel("Validation MAE (nm)");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(output/"training_history.png",dpi=200);plt.close()
    plt.figure(figsize=(9,4))
    for m in METHODS[1:]:
        x=[r for r in training_rows if r["method"]==m and np.isfinite(float(r["weighted_gradient_ratio"]))];plt.plot([int(r["epoch"]) for r in x],[float(r["weighted_gradient_ratio"]) for r in x],marker="o",label=m)
    plt.xlabel("Epoch");plt.ylabel("Weighted physics gradient ratio");plt.legend();plt.tight_layout();plt.savefig(output/"gradient_ratio_history.png",dpi=200);plt.close()
    # Required compact stability/tradeoff figures.
    chart("mae_nm","seed_stability_comparison.png","External MAE, mean +/- std")


def report(args, aggregate_rows, paired, output):
    nn=next(r for r in aggregate_rows if r["method"]=="cnn_nn");best=min(aggregate_rows[1:],key=lambda r:r["mae_nm_mean"]);comparison=next(p for p in paired if p["comparison"].startswith(best["method"]))
    improvement=nn["mae_nm_mean"]-best["mae_nm_mean"];ci_cross=comparison["bootstrap_ci_low_nm"]<=0<=comparison["bootstrap_ci_high_nm"]
    if improvement>=.15 and not ci_cross and best["mean_layer_corr_mean"]>=nn["mean_layer_corr_mean"] and best["mean_std_ratio_mean"]>=nn["mean_std_ratio_mean"]: case="A"
    elif improvement<.15 and (best["seed_std_reduction_percent"]>=25 or (best["spectrum_mse_mean"]<nn["spectrum_mse_mean"] and best["mae_nm_mean"]<=nn["mae_nm_mean"]+.05)): case="B"
    else: case="C" if best["spectrum_mse_mean"]<nn["spectrum_mse_mean"] and best["mae_nm_mean"]>nn["mae_nm_mean"]+.05 else "inconclusive"
    lines=["# Stage 18 final PINN comparison", "", "Task: one normal-incidence reflection spectrum to one direct 20-layer thickness output.", "", f"Best PINN: {best['method']}; external MAE={best['mae_nm_mean']:.4f} +/- {best['mae_nm_std']:.4f} nm.", f"CNN-NN external MAE={nn['mae_nm_mean']:.4f} +/- {nn['mae_nm_std']:.4f} nm.", f"Bootstrap CI for best PINN minus NN: [{comparison['bootstrap_ci_low_nm']:.4f}, {comparison['bootstrap_ci_high_nm']:.4f}] nm.", f"Interpretation category: {case}.", "", "Physics losses are real differentiable-TMM losses. Spectrum consistency and true thickness accuracy are reported separately; lower spectrum error is not interpreted as a unique thickness solution."]
    (Path(output)/"stage18_final_pinn_comparison_report.md").write_text("\n".join(lines),encoding="utf-8")
    return case,best,comparison


def dry_run(args):
    print("Stage 18 dry run")
    print("single normal-incidence R(lambda) + normalized wavelength -> one Stage13CNN -> 20 thicknesses")
    print(f"methods={args.methods}; seeds={args.model_seeds}; expected models={len(parse_csv(args.methods))*len(parse_csv(args.model_seeds,int))}")
    print("No Stage14-17 method, no TFNN, no multi-candidate, no extra observation, no night expansion.")
    print(f"dataset_seed={args.dataset_seed}, external_seed={args.external_seed}; output={args.results_dir}")


def main():
    p=argparse.ArgumentParser(description="Stage 18 final direct CNN-NN/PINN comparison")
    p.add_argument("--run-stage18-quick",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--results-dir",default="results_smoke/stage18_final_pinn_comparison_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--num-samples",type=int,default=15000);p.add_argument("--external-samples",type=int,default=3000);p.add_argument("--num-points",type=int,default=256);p.add_argument("--epochs",type=int,default=15);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--dataset-seed",type=int,default=1810);p.add_argument("--external-seed",type=int,default=1811);p.add_argument("--model-seeds",default="0,1,2");p.add_argument("--methods",default=",".join(METHODS));p.add_argument("--physics-gradient-target",type=float,default=.03);p.add_argument("--learning-rate",type=float,default=1e-3);p.add_argument("--weight-decay",type=float,default=0.0);p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu");p.add_argument("--num-workers",type=int,default=0);p.add_argument("--sim-batch-size",type=int,default=256);p.add_argument("--thickness-min",type=float,default=30.0);p.add_argument("--thickness-max",type=float,default=70.0);p.add_argument("--max-runtime-seconds",type=float,default=1800.)
    args=p.parse_args()
    if args.dry_run: dry_run(args);return
    if not args.run_stage18_quick:p.error("Use --run-stage18-quick or --dry-run.")
    if tuple(parse_csv(args.methods))!=METHODS:raise ValueError("Stage 18 quick requires exactly cnn_nn,cnn_pinn_mse,cnn_pinn_mse_d1,cnn_pinn_multiscale.")
    if args.num_points!=256:raise ValueError("Stage 18 is fixed at 256 wavelength points.")
    repo=Path(__file__).resolve().parents[1];out=Path(args.results_dir);out.mkdir(parents=True,exist_ok=True);before,_=git_state(repo,out/"git_status_start.txt");started=time.time();device=device_for(args.device)
    data,_=build_dataset(args,False,device);data=attach_tmm(data,args,device);print("dataset_generated_once=True spectrum_generation_count=1")
    # Stage13CNN structural identity check in eval mode.
    set_seed(999);a=s13.Stage13CNN(2,256,20).eval();b=s13.Stage13CNN(2,256,20).eval();b.load_state_dict(a.state_dict());probe=torch.randn(3,2,256)
    if (a(probe.view(3,-1))-b(probe.view(3,-1))).abs().max().item()>=1e-6:raise RuntimeError("Stage13CNN structure identity check failed.")
    summaries=[];histories=[];calibrations=[];seeds=parse_csv(args.model_seeds,int);checkpoints={};total=len(METHODS)*len(seeds);done=0
    try:
        for seed in seeds:
            for method in METHODS:
                done+=1;print(f"Stage 18 {done}/{total}: {method}, seed={seed}");run=out/"phase_training"/f"{method}_seed{seed}";summary,checkpoint=train_method(method,seed,data,args,run,device,started);summaries.append(summary);checkpoints[(method,seed)]=checkpoint
                history_file=run/"training_history.csv";histories.extend(csv.DictReader(history_file.open(encoding="utf-8")))
                if physical_variant(method):calibrations.append({"method":method,"seed":seed,"calibrated_beta":summary["calibrated_beta"],"final_weighted_gradient_ratio":summary["final_weighted_gradient_ratio"]})
    except TimeoutError as exc:
        write_csv(out/"phase_training"/"model_seed_summary.csv",summaries);(out/"unfinished_tasks.txt").write_text(str(exc)+f"\nCompleted {len(summaries)}/{total} models.",encoding="utf-8");print(str(exc));return
    phase=out/"phase_training";write_csv(phase/"model_seed_summary.csv",summaries);write_csv(phase/"training_history.csv",histories);write_csv(phase/"beta_calibration.csv",calibrations);write_csv(phase/"checkpoint_selection.csv",[{"method":r["method"],"seed":r["seed"],"best_epoch":r["best_epoch"],"validation_metric":"thickness_mae","selected_from_test":False} for r in summaries]);training_agg=aggregate(summaries);write_csv(phase/"method_aggregate_summary.csv",training_agg)
    if len(checkpoints)!=total or not all(p.exists() for p in checkpoints.values()):raise RuntimeError("Not all 12 Stage 18 checkpoints exist.")
    external,_=build_dataset(args,True,device);external=attach_tmm(external,args,device);ext_rows,ext_agg,ext_layers,paired,preds=external_evaluation(external,checkpoints,args,device)
    plots(histories,ext_agg,ext_layers,out);case,best,comparison=report(args,ext_agg,paired,out)
    # Extra required plots kept intentionally small.
    plt.figure(figsize=(7,4));
    for method,pred in preds.items():plt.hist(pred.reshape(-1),bins=40,histtype="step",label=method)
    plt.legend(fontsize=7);plt.xlabel("Predicted thickness (nm)");plt.tight_layout();plt.savefig(out/"prediction_distribution_comparison.png",dpi=200);plt.close()
    plt.figure(figsize=(6,4));plt.scatter([r["spectrum_mse_mean"] for r in ext_agg],[r["mae_nm_mean"] for r in ext_agg]);
    for r in ext_agg:plt.annotate(r["method"],(r["spectrum_mse_mean"],r["mae_nm_mean"]),fontsize=7)
    plt.xlabel("Spectrum MSE");plt.ylabel("Thickness MAE (nm)");plt.tight_layout();plt.savefig(out/"thickness_vs_spectrum_tradeoff.png",dpi=200);plt.close()
    after,_=git_state(repo,out/"git_status_end.txt");unexpected={x for x in after-before if x!="?? src/stage18_final_pinn_comparison.py" and not x.startswith("?? results_smoke/")}
    if unexpected:raise RuntimeError(f"Unexpected modifications outside Stage 18: {sorted(unexpected)}")
    print(json.dumps({"completed_models":total,"best_pinn":best["method"],"case":case,"elapsed_seconds":time.time()-started},ensure_ascii=False))


if __name__=="__main__":main()
