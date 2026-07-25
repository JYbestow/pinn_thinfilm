"""Stage 20: wide independent-thickness-range identifiability suite.

Only one normal-incidence R(lambda) plus its fixed wavelength coordinate is
ever passed to Stage13CNN.  No test-time optimizer or auxiliary observation is
used anywhere in this file.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import stage13_single_spectrum_pinn as s13
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


SCRIPT = "stage20_wide_thickness_range_suite.py"
RANGES = ((30.0, 70.0), (50.0, 150.0), (50.0, 300.0), (50.0, 500.0))
METHODS = ("cnn_nn", "cnn_pinn_multiscale")


def log(args, message):
    path = Path(args.results_dir) / "run.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}\n"
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    except PermissionError:
        # PowerShell may already own run.log when stdout is redirected there.
        print(line, end="", flush=True)


def parse_csv(value, cast=str): return [cast(x.strip()) for x in str(value).split(",") if x.strip()]


def token(value): return str(value).replace(".", "p").replace("-", "m")


def write_csv(path, rows):
    rows = list(rows)
    if not rows: return
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def read_csv(path):
    path = Path(path)
    return list(csv.DictReader(path.open(encoding="utf-8-sig", newline=""))) if path.exists() else []


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def material_hashes(directory): return {p.name: sha256(p) for p in sorted(Path(directory).glob("*.txt"))}


def git_state(repo, path):
    status = subprocess.run(["git", "status", "--short"], cwd=repo, text=True, capture_output=True).stdout
    diff = subprocess.run(["git", "diff", "--name-only"], cwd=repo, text=True, capture_output=True).stdout
    Path(path).write_text("git status --short\n" + status + "\ngit diff --name-only\n" + diff, encoding="utf-8")
    return set(x.strip() for x in status.splitlines() if x.strip())


def device_for(value):
    if value == "cuda" and not torch.cuda.is_available(): return torch.device("cpu")
    return torch.device(value)


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def elapsed(ctx): return time.time() - ctx["started"]


def may_train(ctx): return elapsed(ctx) < 10.5 * 3600


def may_optional_seed(ctx): return elapsed(ctx) < 9.5 * 3600


def hard_deadline(ctx): return elapsed(ctx) >= ctx["limit_seconds"]


def norm(y, lower, upper): return (y - lower) / (upper - lower)


def denorm(y, lower, upper): return lower + (upper - lower) * y


def tmm_numpy(wavelength, thickness, profiles):
    """Independent complex128 normal-incidence coherent TMM for Phase A only."""
    wavelength = np.asarray(wavelength, np.float64)[None, :]
    thickness = np.asarray(thickness, np.float64)
    b, layers = thickness.shape; p = wavelength.shape[1]
    one = np.ones((b, p), np.complex128); zero = np.zeros((b, p), np.complex128)
    m11, m12, m21, m22 = one, zero, zero, one
    for i in range(layers):
        n = profiles[i + 1][None, :]
        delta = 2 * np.pi * n * thickness[:, i:i+1] / wavelength
        c, s = np.cos(delta), np.sin(delta)
        a11, a12, a21, a22 = c, 1j*s/n, 1j*n*s, c
        m11, m12, m21, m22 = m11*a11+m12*a21, m11*a12+m12*a22, m21*a11+m22*a21, m21*a12+m22*a22
    n0, ns = profiles[0][None, :], profiles[-1][None, :]
    num = n0*m11+n0*ns*m12-m21-ns*m22; den = n0*m11+n0*ns*m12+m21+ns*m22
    return np.abs(num/den)**2


def material_profiles(args, points, device):
    ns = argparse.Namespace(num_points=points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    return s13.material_profiles(ns, 20, device)


def extrema_indices(row, prominence=0.005):
    mid = row[1:-1]; peaks = np.where(((mid-row[:-2])*(mid-row[2:]) > 0) & (np.maximum(np.abs(mid-row[:-2]), np.abs(mid-row[2:])) > prominence))[0] + 1
    return peaks


def phase_a(args, ctx, device):
    phase = Path(args.results_dir) / "phase_a_sampling"; phase.mkdir(parents=True, exist_ok=True)
    selected_path = phase / "selected_resolution.json"
    if args.resume and selected_path.exists(): return json.loads(selected_path.read_text())["selected_num_points"]
    points_ref, samples = 4096, 1000
    wl, _, n_np, _ = material_profiles(args, points_ref, device)
    wl_np = wl.cpu().numpy().astype(np.float64); rng = np.random.default_rng(2001)
    thickness = rng.uniform(50, 500, (samples, 20)).astype(np.float64); ref = np.empty((samples, points_ref), np.float64)
    for start in range(0, samples, 16): ref[start:start+16] = tmm_numpy(wl_np, thickness[start:start+16], n_np)
    rows, summary = [], []
    definition = {"extrema_prominence": 0.005, "narrow_peak": "reference extrema whose nearest reference-extremum spacing is <= 8 points", "miss": "no interpolated extremum within +/- 4 reference points"}
    for points in (256, 512, 1024, 2048):
        index = np.linspace(0, points_ref-1, points).round().astype(int); low = ref[:, index]; back = np.stack([np.interp(wl_np, wl_np[index], row) for row in low])
        rms = np.sqrt(np.mean((back-ref)**2, axis=1)); mx = np.max(np.abs(back-ref), axis=1); retains=[]; fringes=[]; misses=[]
        for original, reconstructed in zip(ref, back):
            a, b = extrema_indices(original), extrema_indices(reconstructed); retains.append(min(len(b), len(a))/max(len(a),1)); fringes.append(abs(len(a)-len(b)))
            narrow = [q for j,q in enumerate(a) if (j and q-a[j-1] <= 8) or (j+1<len(a) and a[j+1]-q <= 8)]
            misses.append(np.mean([np.min(np.abs(b-q)) > 4 for q in narrow]) if narrow else 0.0)
        for i in range(samples): rows.append({"num_points":points,"sample_index":i,"interpolation_rmse":rms[i],"max_abs_error":mx[i],"extrema_retention":retains[i],"fringe_count_abs_error":fringes[i],"narrow_peak_miss":misses[i]})
        summary.append({"num_points":points,"mean_interpolation_rmse":float(rms.mean()),"median_rmse":float(np.median(rms)),"p95_rmse":float(np.quantile(rms,.95)),"average_max_abs_error":float(mx.mean()),"p95_max_abs_error":float(np.quantile(mx,.95)),"extrema_retention":float(np.mean(retains)),"fringe_count_abs_error":float(np.mean(fringes)),"narrow_peak_miss_ratio":float(np.mean(misses)),"worst20_mean_rmse":float(np.mean(np.sort(rms)[-20:]) )})
    write_csv(phase/"sampling_per_sample.csv", rows); write_csv(phase/"sampling_summary.csv", summary)
    passing = [r for r in summary if r["mean_interpolation_rmse"] < .015 and r["extrema_retention"] > .985 and r["narrow_peak_miss_ratio"] < .05]
    chosen = int(passing[0]["num_points"]) if passing else 2048
    manifest = {"reference_points":4096,"reference_dtype":"complex128 numpy independent TMM","range_nm":[50,500],"samples":samples,"definition":definition,"thresholds":{"rmse":.015,"extrema_retention":.985,"narrow_peak_miss":.05},"selected_num_points":chosen,"threshold_reached":bool(passing)}
    (phase/"sampling_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8"); selected_path.write_text(json.dumps({"selected_num_points":chosen,"threshold_reached":bool(passing)},indent=2),encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8,4)); ax.plot(wl_np,ref[0],label="4096 reference")
    for p in (256,512,1024,2048): ax.plot(wl_np,np.interp(wl_np,wl_np[np.linspace(0,4095,p).round().astype(int)],ref[0,np.linspace(0,4095,p).round().astype(int)]),label=str(p),alpha=.7)
    ax.legend();ax.set(xlabel="Wavelength (nm)",ylabel="Reflectance");fig.tight_layout();fig.savefig(phase/"sampling_examples.png",dpi=180);plt.close(fig)
    plt.figure(figsize=(7,4));plt.boxplot([[r["interpolation_rmse"] for r in rows if r["num_points"]==p] for p in (256,512,1024,2048)],labels=(256,512,1024,2048));plt.ylabel("Interpolation RMSE");plt.xlabel("Sampled points");plt.tight_layout();plt.savefig(phase/"sampling_error_distribution.png",dpi=180);plt.close()
    log(args, f"Phase A complete: selected_num_points={chosen}"); return chosen


class FilmDataset(Dataset):
    def __init__(self, r_path, y_path, indices, points, lower, upper):
        samples = Path(r_path).stat().st_size // (np.dtype("float32").itemsize * points)
        self.r=np.memmap(r_path,dtype="float32",mode="r",shape=(samples,points));self.y=np.memmap(y_path,dtype="float32",mode="r",shape=(samples,20));self.indices=np.asarray(indices);self.wl=(2*np.linspace(400,900,points,dtype=np.float32)/500-2);self.lower=lower;self.upper=upper
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        j=self.indices[i];x=np.stack((self.r[j],self.wl));return torch.from_numpy(x.copy()),torch.from_numpy(self.y[j].copy())


def data_paths(phase, name):
    root=Path(phase)/"cache"/name;root.mkdir(parents=True,exist_ok=True);return root,root/"r.dat",root/"y.dat",root/"indices.npz",root/"manifest.json"


def make_data(args, phase, name, lower, upper, samples, seed, points, device, split=True):
    root,rpath,ypath,ipath,mpath=data_paths(phase,name);config={"lower":lower,"upper":upper,"samples":samples,"seed":seed,"points":points,"layers":20,"material_hashes":material_hashes(args.material_dir),"split":split}
    if args.resume and mpath.exists() and rpath.exists() and ypath.exists() and (not split or ipath.exists()):
        meta=json.loads(mpath.read_text());
        if meta.get("config")==config:return {"root":root,"rpath":rpath,"ypath":ypath,"indices":dict(np.load(ipath)) if split else {"all":np.arange(samples)},"config":config}
    wl,n_list,_,_=material_profiles(args,points,device);profiles=torch.stack(n_list,dim=0);rng=np.random.default_rng(seed);y=rng.uniform(lower,upper,(samples,20)).astype(np.float32)
    rmm=np.memmap(rpath,dtype="float32",mode="w+",shape=(samples,points));ymm=np.memmap(ypath,dtype="float32",mode="w+",shape=(samples,20));ymm[:]=y
    for start in range(0,samples,args.sim_batch_size):
        end=min(start+args.sim_batch_size,samples)
        with torch.no_grad(): rmm[start:end]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[start:end]).to(device),profiles).cpu().numpy()
    rmm.flush();ymm.flush();indices={"all":np.arange(samples)}
    if split:
        p=rng.permutation(samples);ntr=int(.7*samples);nval=int(.15*samples);indices={"train":p[:ntr],"val":p[ntr:ntr+nval],"test":p[ntr+nval:]};np.savez(ipath,**indices)
    mpath.write_text(json.dumps({"config":config,"created":datetime.now().isoformat(timespec="seconds")},indent=2),encoding="utf-8")
    return {"root":root,"rpath":rpath,"ypath":ypath,"indices":indices,"config":config}


def profiles_for(args, points, device):
    wl,n_list,_,_=material_profiles(args,points,device);return wl,torch.stack(n_list,dim=0)


def predict(model, dataset, args, device, lower, upper):
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False);out=[];t=time.time()
    with torch.no_grad():
        for x,_ in loader:out.append(denorm(model(x.to(device).reshape(len(x),-1)),lower,upper).cpu().numpy())
    return np.concatenate(out).astype(np.float32),(time.time()-t)/len(dataset)


def reconstruction(pred, wl, profiles, args, device):
    parts=[]
    for start in range(0,len(pred),args.sim_batch_size):
        with torch.no_grad():parts.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(pred[start:start+args.sim_batch_size]).to(device),profiles).cpu().numpy())
    return np.concatenate(parts)


def evaluate(pred, dataset, wl, profiles, args, device, lower, upper):
    idx=dataset.indices;y=np.asarray(dataset.y[idx]);r=np.asarray(dataset.r[idx]);rec=reconstruction(pred,wl,profiles,args,device);err=np.abs(pred-y);range_nm=upper-lower
    raw=s13.raw_physics_components(torch.from_numpy(rec),torch.from_numpy(r));layer=[];corr=[];ratio=[]
    for i in range(20):
        c=s8.safe_pearson_corr(y[:,i],pred[:,i]);q=float(np.std(pred[:,i])/(np.std(y[:,i])+1e-12));corr.append(c);ratio.append(q);layer.append({"layer_index":i+1,"material":"SiO2" if i%2==0 else "TiO2","absolute_mae_nm":float(err[:,i].mean()),"normalized_mae":float(err[:,i].mean()/range_nm),"corr":c,"std_ratio":q})
    fc=[x for x in corr if np.isfinite(x)];fr=[x for x in ratio if np.isfinite(x)];even=np.arange(20)%2==0;sample=err.mean(1)
    return {"absolute_mae_nm":float(err.mean()),"normalized_mae":float(err.mean()/range_nm),"relative_midpoint_improvement":float(1-err.mean()/(range_nm/4)),"median_sample_normalized_mae":float(np.median(sample/range_nm)),"mean_corr":float(np.mean(fc)) if fc else 0.,"median_corr":float(np.median(fc)) if fc else 0.,"mean_std_ratio":float(np.mean(fr)) if fr else 0.,"median_std_ratio":float(np.median(fr)) if fr else 0.,"spectrum_mse":float(np.mean((rec-r)**2)),"multiscale_loss":float(raw["multiscale"]),"SiO2_mae_nm":float(err[:,even].mean()),"TiO2_mae_nm":float(err[:,~even].mean()),"error_le_5pct_ratio":float(np.mean(sample<=.05*range_nm)),"error_le_10pct_ratio":float(np.mean(sample<=.10*range_nm)),"per_layer":layer,"per_sample":sample,"recon":rec}


def grad_norm(grads,device):
    vals=[g.detach().reshape(-1) for g in grads if g is not None];v=torch.cat(vals) if vals else torch.zeros(1,device=device);return float(torch.linalg.vector_norm(v).cpu()),bool(torch.isfinite(v).all())


def train_model(args, ctx, phase, tag, train_data, lower, upper, points, seed, method, epochs, device, curriculum=None):
    out=Path(phase)/tag;out.mkdir(parents=True,exist_ok=True);cp=out/"best_model.pt";sp=out/"summary.csv";mp=out/"manifest.json";config={"tag":tag,"method":method,"seed":seed,"lower":lower,"upper":upper,"points":points,"epochs":epochs,"samples":train_data["config"]["samples"],"curriculum":curriculum,"architecture":"Stage13CNN","physics":"multiscale" if method=="cnn_pinn_multiscale" else "none"}
    if curriculum is not None:
        config["curriculum"] = [{"lower": stage["config"]["lower"], "upper": stage["config"]["upper"], "seed": stage["config"]["seed"], "samples": stage["config"]["samples"], "epochs": stage_epochs} for stage, stage_epochs in curriculum]
    h=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if args.resume and cp.exists() and sp.exists() and mp.exists() and json.loads(mp.read_text()).get("hash")==h:return read_csv(sp)[0],cp
    if not may_train(ctx):raise TimeoutError("training cutoff reached")
    set_seed(seed);model=s13.Stage13CNN(2,points,20).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-3);wl,profiles=profiles_for(args,points,device);beta=0.;refs=None;history=[];best=float("inf");best_epoch=0;peak=0
    stages=curriculum or [(train_data,epochs)]
    global_epoch=0
    for stage_data,stage_epochs in stages:
        tr=FilmDataset(stage_data["rpath"],stage_data["ypath"],stage_data["indices"]["train"],points,lower,upper);va=FilmDataset(stage_data["rpath"],stage_data["ypath"],stage_data["indices"]["val"],points,lower,upper)
        loader=DataLoader(tr,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed+global_epoch));diag=next(iter(loader))
        if method=="cnn_pinn_multiscale" and refs is None:
            x,y=(v.to(device) for v in diag);p=model(x.reshape(len(x),-1));lt=F.mse_loss(p,norm(y,lower,upper));re=reflectance_normal_incidence_torch(wl,denorm(p,lower,upper),profiles);raw=s13.raw_physics_components(re,x[:,0]);refs=s13.make_component_references(raw);lp,_=s13.normalized_physics_loss("multiscale",raw,refs);params=[q for q in model.parameters() if q.requires_grad];a,_=grad_norm(torch.autograd.grad(lt,params,retain_graph=True,allow_unused=True),device);b,ok=grad_norm(torch.autograd.grad(lp,params,allow_unused=True),device)
            if not ok or b<=0:raise RuntimeError("non-finite strict-TMM physics gradient")
            beta=float(np.clip(.03*a/(b+1e-12),1e-4,.5))
        for _ in range(stage_epochs):
            global_epoch+=1;active=0. if method=="cnn_nn" or global_epoch==1 else (.5*beta if global_epoch in (2,3) else beta);model.train();losses=[]
            for x,y in loader:
                x,y=x.to(device),y.to(device);p=model(x.reshape(len(x),-1));lt=F.mse_loss(p,norm(y,lower,upper));lp=None
                if active>0:
                    re=reflectance_normal_incidence_torch(wl,denorm(p,lower,upper),profiles);raw=s13.raw_physics_components(re,x[:,0]);lp,_=s13.normalized_physics_loss("multiscale",raw,refs)
                total=lt if lp is None else lt+active*lp;opt.zero_grad();total.backward();opt.step();losses.append(float(total.detach().cpu()))
            vp,_=predict(model,va,args,device,lower,upper);vm=float(np.mean(np.abs(vp-np.asarray(va.y[va.indices])))/(upper-lower));ratio=np.nan
            if active>0:
                x,y=(v.to(device) for v in diag);p=model(x.reshape(len(x),-1));lt=F.mse_loss(p,norm(y,lower,upper));re=reflectance_normal_incidence_torch(wl,denorm(p,lower,upper),profiles);raw=s13.raw_physics_components(re,x[:,0]);lp,_=s13.normalized_physics_loss("multiscale",raw,refs);a,_=grad_norm(torch.autograd.grad(lt,[q for q in model.parameters() if q.requires_grad],retain_graph=True,allow_unused=True),device);b,ok=grad_norm(torch.autograd.grad(lp,[q for q in model.parameters() if q.requires_grad],allow_unused=True),device);ratio=active*b/(a+1e-12)
                if not ok:raise RuntimeError("non-finite epoch physics gradient")
            if device.type=="cuda":peak=max(peak,torch.cuda.max_memory_allocated(device))
            history.append({"epoch":global_epoch,"active_beta":active,"validation_normalized_mae":vm,"weighted_gradient_ratio":ratio,"train_total_loss":np.mean(losses),"stage_lower":stage_data["config"]["lower"],"stage_upper":stage_data["config"]["upper"]})
            if vm<best:best,best_epoch=vm,global_epoch;torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"config":config,"calibrated_beta":beta},cp)
            if hard_deadline(ctx):break
    state=torch.load(cp,map_location=device);model.load_state_dict(state["model"]);validation=FilmDataset(train_data["rpath"],train_data["ypath"],train_data["indices"]["val"],points,lower,upper);vp,_=predict(model,validation,args,device,lower,upper);vmet=evaluate(vp,validation,wl,profiles,args,device,lower,upper);test=FilmDataset(train_data["rpath"],train_data["ypath"],train_data["indices"]["test"],points,lower,upper);pred,infer=predict(model,test,args,device,lower,upper);met=evaluate(pred,test,wl,profiles,args,device,lower,upper)
    summary={"tag":tag,"method":method,"model_seed":seed,"lower":lower,"upper":upper,"num_points":points,"best_epoch":best_epoch,"best_validation_normalized_mae":best,"validation_mean_corr":vmet["mean_corr"],"validation_mean_std_ratio":vmet["mean_std_ratio"],"calibrated_beta":beta,"final_weighted_gradient_ratio":next((x["weighted_gradient_ratio"] for x in reversed(history) if np.isfinite(x["weighted_gradient_ratio"])),np.nan),"gpu_peak_memory_bytes":peak,"inference_seconds_per_sample":infer,**{k:v for k,v in met.items() if k not in {"per_layer","per_sample","recon"}}}
    write_csv(sp,[summary]);write_csv(out/"training_history.csv",history);write_csv(out/"per_layer.csv",met["per_layer"]);mp.write_text(json.dumps({"hash":h,"config":config,"calibrated_beta":beta,"selected_from_external":False},indent=2),encoding="utf-8");return summary,cp


def eval_external(args, phase, tag, cp, lower, upper, points, seed, samples, device):
    data=make_data(args,phase,f"external_{tag}_{seed}",lower,upper,samples,seed,points,device,False);ds=FilmDataset(data["rpath"],data["ypath"],data["indices"]["all"],points,lower,upper);state=torch.load(cp,map_location=device);model=s13.Stage13CNN(2,points,20).to(device);model.load_state_dict(state["model"]);wl,profiles=profiles_for(args,points,device);pred,infer=predict(model,ds,args,device,lower,upper);m=evaluate(pred,ds,wl,profiles,args,device,lower,upper);return {"external_seed":seed,"inference_seconds_per_sample":infer,**{k:v for k,v in m.items() if k not in {"per_layer","per_sample","recon"}}},m,pred


def phase_b(args,ctx,points,device):
    phase=Path(args.results_dir)/"phase_b_range_boundary";phase.mkdir(parents=True,exist_ok=True);results=[];layers=[];samples=[];hist=[]
    completed=read_csv(phase/"range_model_results.csv")
    if args.resume and len(completed)>=len(RANGES)*len(METHODS):
        numeric={"lower","upper","external_normalized_mae","external_mean_corr","external_mean_std_ratio","external_absolute_mae_nm"}
        for row in completed:
            for key in numeric:
                if key in row:
                    row[key]=float(row[key])
        log(args,"Phase B resume hit: complete aggregate reused")
        return completed
    for low,up in RANGES:
        if not may_train(ctx):break
        data=make_data(args,phase,f"train_{token(low)}_{token(up)}",low,up,30000,2020,points,device,True)
        for method in METHODS:
            tag=f"{method}_{token(low)}_{token(up)}_seed0";summary,cp=train_model(args,ctx,phase/"checkpoints",tag,data,low,up,points,0,method,15,device);external,m,pred=eval_external(args,phase,tag,cp,low,up,points,2021,3000,device);row={**summary,**{f"external_{k}":v for k,v in external.items() if k!="external_seed"},"external_seed":2021};results.append(row);layers.extend([{"tag":tag,**x} for x in m["per_layer"]]);samples.extend([{"tag":tag,"sample_index":i,"normalized_sample_mae":float(v/(up-low))} for i,v in enumerate(m["per_sample"])]);hist.extend(read_csv(phase/"checkpoints"/tag/"training_history.csv"));write_csv(phase/"range_model_results.csv",results);write_csv(phase/"range_per_layer.csv",layers);write_csv(phase/"range_per_sample.csv",samples);write_csv(phase/"training_history.csv",hist)
    decisions=[]
    for row in results:
        m=row["external_normalized_mae"];c=row["external_mean_corr"];s=row["external_mean_std_ratio"];status="recoverable" if m<.23 and c>=.2 and s>=.2 else ("near_midpoint" if m>=.245 or c<.12 or s<.12 else "intermediate");decisions.append({"tag":row["tag"],"status":status,"normalized_mae":m,"corr":c,"std_ratio":s})
    write_csv(phase/"range_aggregate.csv",results);write_csv(phase/"range_boundary_decision.csv",decisions);log(args,"Phase B complete");return results


def phase_c(args,ctx,points,device,b_results):
    phase=Path(args.results_dir)/"phase_c_wide_range_rescue";phase.mkdir(parents=True,exist_ok=True)
    completed_rows=read_csv(phase/"rescue_model_results.csv");completed_external=read_csv(phase/"rescue_external_results.csv")
    if args.resume and len(completed_rows)>=3 and len(completed_external)>=9:
        aggregate=[]
        for tag in sorted({r["tag"] for r in completed_external}):
            values=np.asarray([float(r["normalized_mae"]) for r in completed_external if r["tag"]==tag],dtype=float)
            aggregate.append({"tag":tag,"num_external_seeds":len(values),"normalized_mae_mean":float(values.mean()),"normalized_mae_std":float(values.std(ddof=1)) if len(values)>1 else 0.0})
        gate=any(float(r["best_validation_normalized_mae"])<.242 and float(r["validation_mean_corr"])>=.12 and float(r["validation_mean_std_ratio"])>=.12 for r in completed_rows)
        extra_done={int(r.get("model_seed", 0)) for r in completed_rows}
        if not (gate and may_optional_seed(ctx) and elapsed(ctx)<=8.5*3600 and not {1,2}.issubset(extra_done)):
            write_csv(phase/"rescue_aggregate.csv",aggregate)
            write_csv(phase/"rescue_decision.csv",[{"additional_model_seeds_run":bool({1,2}.issubset(extra_done)),"gate_met":gate,"reason":"resume state"}])
            log(args,"Phase C resume hit: completed seed-0 results reused")
            return completed_rows,completed_external
        # The predefined seed-0 validation gate passed. Add only the required
        # model seeds 1 and 2; no new method, data range, or hyperparameter is introduced.
        base=make_data(args,phase,"scratch_50_500",50,500,100000,2030,points,device,True)
        curriculum=[]
        for lo,hi,se in ((50,150,2031),(50,300,2032),(50,500,2033)):
            curriculum.append((make_data(args,phase,f"curr_{token(lo)}_{token(hi)}",lo,hi,100000,se,points,device,True),5 if hi<500 else 20))
        existing_layers=read_csv(phase/"rescue_per_layer.csv")
        for model_seed in (1,2):
            if not may_optional_seed(ctx) or elapsed(ctx)>8.5*3600:
                break
            for run_tag,method,stages in (("nn_scratch","cnn_nn",None),("pinn_scratch","cnn_pinn_multiscale",None),("pinn_curriculum","cnn_pinn_multiscale",curriculum)):
                if not may_optional_seed(ctx) or elapsed(ctx)>8.5*3600:
                    break
                tag=f"{run_tag}_seed{model_seed}"
                summary,cp=train_model(args,ctx,phase/"checkpoints",tag,base,50,500,points,model_seed,method,30,device,stages)
                completed_rows.append(summary)
                for se in (2031,2032,2033):
                    ex,m,_=eval_external(args,phase,tag,cp,50,500,points,se,5000,device)
                    completed_external.append({"tag":run_tag,"model_seed":model_seed,**ex})
                    existing_layers.extend({"tag":run_tag,"model_seed":model_seed,"external_seed":se,**x} for x in m["per_layer"])
                write_csv(phase/"rescue_model_results.csv",completed_rows)
                write_csv(phase/"rescue_external_results.csv",completed_external)
                write_csv(phase/"rescue_per_layer.csv",existing_layers)
        aggregate=[]
        for tag in sorted({r["tag"] for r in completed_external}):
            values=np.asarray([float(r["normalized_mae"]) for r in completed_external if r["tag"]==tag],dtype=float)
            aggregate.append({"tag":tag,"num_external_seeds":len(values),"normalized_mae_mean":float(values.mean()),"normalized_mae_std":float(values.std(ddof=1)) if len(values)>1 else 0.0})
        write_csv(phase/"rescue_aggregate.csv",aggregate)
        write_csv(phase/"rescue_decision.csv",[{"additional_model_seeds_run":bool({1,2}.issubset({int(r.get("model_seed",0)) for r in completed_rows})),"gate_met":gate,"reason":"seed-0 validation gate"}])
        log(args,"Phase C complete: conditional model seeds processed")
        return completed_rows,completed_external
    base=make_data(args,phase,"scratch_50_500",50,500,100000,2030,points,device,True);rows=[];external_rows=[];layers=[];curr_hist=[]
    configs=(("nn_scratch","cnn_nn",None),("pinn_scratch","cnn_pinn_multiscale",None))
    curriculum=[]
    for lo,hi,se in ((50,150,2031),(50,300,2032),(50,500,2033)): curriculum.append((make_data(args,phase,f"curr_{token(lo)}_{token(hi)}",lo,hi,100000,se,points,device,True),5 if hi<500 else 20))
    configs += (("pinn_curriculum","cnn_pinn_multiscale",curriculum),)
    for tag,method,stages in configs:
        if not may_train(ctx):break
        summary,cp=train_model(args,ctx,phase/"checkpoints",f"{tag}_seed0",base,50,500,points,0,method,30 if stages is None else 30,device,stages);rows.append(summary);curr_hist.extend(read_csv(phase/"checkpoints"/f"{tag}_seed0"/"training_history.csv"))
        for se in (2031,2032,2033):
            ex,m,pred=eval_external(args,phase,f"{tag}_seed0",cp,50,500,points,se,5000,device);external_rows.append({"tag":tag,"model_seed":0,**ex});layers.extend([{"tag":tag,"model_seed":0,"external_seed":se,**x} for x in m["per_layer"]])
        write_csv(phase/"rescue_model_results.csv",rows);write_csv(phase/"rescue_external_results.csv",external_rows);write_csv(phase/"rescue_per_layer.csv",layers);write_csv(phase/"curriculum_history.csv",curr_hist)
    extend=any(float(r["best_validation_normalized_mae"])<.242 and float(r["validation_mean_corr"])>=.12 and float(r["validation_mean_std_ratio"])>=.12 for r in rows) and may_optional_seed(ctx) and elapsed(ctx)<=8.5*3600
    # Additional seeds are conditionally omitted unless the seed-0 validation gate is met.
    decision={"additional_model_seeds_run":False,"gate_met":bool(extend),"reason":"validation gate and remaining-time gate"}
    agg=[]
    for tag in sorted(set(r["tag"].replace("_seed0","") for r in rows)):
        group=[r for r in external_rows if r["tag"]==tag];vals=np.asarray([r["normalized_mae"] for r in group],float);agg.append({"tag":tag,"num_external_seeds":len(group),"normalized_mae_mean":float(vals.mean()),"normalized_mae_std":float(vals.std(ddof=1)) if len(vals)>1 else 0.})
    write_csv(phase/"rescue_aggregate.csv",agg);write_csv(phase/"rescue_decision.csv",[decision]);log(args,"Phase C complete");return rows,external_rows


def jacobian_one(wl,profiles,d,device):
    x=torch.tensor(d[None],dtype=torch.float32,device=device,requires_grad=True)
    def forward(thickness):
        return reflectance_normal_incidence_torch(wl,thickness,profiles)[0]
    # Vectorized reverse-mode keeps the independent thickness Jacobian practical
    # at the sampling resolution selected by Phase A.
    jac=torch.autograd.functional.jacobian(forward,x,vectorize=True)
    return jac[:,0,:].detach().cpu().numpy()


def collision_pairs(r,y,points):
    norms=np.sum(r*r,axis=1);best=np.full(len(r),np.inf);idx=np.full(len(r),-1)
    for start in range(0,len(r),64):
        d=(norms[start:start+64,None]+norms[None,:]-2*r[start:start+64]@r.T)/points
        for i in range(len(d)):d[i,start+i]=np.inf
        j=np.argmin(d,axis=1);best[start:start+len(j)]=d[np.arange(len(j)),j];idx[start:start+len(j)]=j
    thick=np.mean(np.abs(y-y[idx]),axis=1);return best,idx,thick


def phase_d(args,ctx,points,device):
    phase=Path(args.results_dir)/"phase_d_identifiability";phase.mkdir(parents=True,exist_ok=True);jrows=[];svrows=[];nullrows=[];crows=[];pairs=[]
    wl,profiles=profiles_for(args,points,device)
    for ri,(low,up) in enumerate(RANGES):
        jd=make_data(args,phase,f"jac_{token(low)}_{token(up)}",low,up,20,2040+ri,points,device,False);y=np.memmap(jd["ypath"],dtype="float32",mode="r",shape=(20,20))
        for i,d in enumerate(y):
            j=jacobian_one(wl,profiles,d,device);u,s,vh=np.linalg.svd(j,full_matrices=False);rank=int(np.sum(s>1e-3*s[0]));stable=float((s*s).sum()/(s[0]**2+1e-12));p=s/s.sum();entropy=float(np.exp(-np.sum(p*np.log(p+1e-12))));jrows.append({"lower":low,"upper":up,"sample_index":i,"max_singular":s[0],"min_singular":s[-1],"condition_number":s[0]/max(s[-1],1e-12),"threshold_rank":rank,"stable_rank":stable,"entropy_rank":entropy});svrows.extend({"lower":low,"upper":up,"sample_index":i,"singular_index":k+1,"singular_value":z} for k,z in enumerate(s))
            for target in (2.,5.,10.):
                v=vh[-1];scale=target/(np.mean(np.abs(v))+1e-12);dp=np.clip(d+scale*v,low,up);actual=float(np.mean(np.abs(dp-d)));r0=reconstruction(d[None],wl,profiles,args,device)[0];r1=reconstruction(dp[None],wl,profiles,args,device)[0];nullrows.append({"lower":low,"upper":up,"sample_index":i,"target_thickness_mae_nm":target,"actual_thickness_mae_nm":actual,"spectrum_mse":float(np.mean((r0-r1)**2)),"spectrum_max_abs_difference":float(np.max(np.abs(r0-r1)) )})
        cd=make_data(args,phase,f"collision_{token(low)}_{token(up)}",low,up,2000,2050+ri,points,device,False);r=np.memmap(cd["rpath"],dtype="float32",mode="r",shape=(2000,points));y=np.memmap(cd["ypath"],dtype="float32",mode="r",shape=(2000,20));dist,neigh,td=collision_pairs(np.asarray(r),np.asarray(y),points);crows.append({"lower":low,"upper":up,"nearest_spectrum_mse_mean":float(dist.mean()),"nearest_thickness_mae_mean":float(td.mean()),"spectrum_neighbor_thickness_corr":s8.safe_pearson_corr(dist,td),"low1pct_thickness_mae":float(np.mean(td[dist<=np.quantile(dist,.01)])),"low5pct_thickness_mae":float(np.mean(td[dist<=np.quantile(dist,.05)])),**{f"collision_gt5_below_{t:g}":float(np.mean((td>5)&(dist<t))) for t in (1e-5,1e-4,1e-3)},**{f"collision_gt10_below_{t:g}":float(np.mean((td>10)&(dist<t))) for t in (1e-5,1e-4,1e-3)}})
        for i in np.argsort(dist)[:10]:pairs.append({"lower":low,"upper":up,"sample_index":int(i),"neighbor_index":int(neigh[i]),"spectrum_mse":float(dist[i]),"thickness_mae_nm":float(td[i]),"thickness_a":json.dumps(np.asarray(y[i]).round(3).tolist()),"thickness_b":json.dumps(np.asarray(y[neigh[i]]).round(3).tolist())})
    write_csv(phase/"jacobian_per_sample.csv",jrows);write_csv(phase/"singular_values.csv",svrows);write_csv(phase/"null_direction_perturbation.csv",nullrows);write_csv(phase/"collision_summary.csv",crows);write_csv(phase/"collision_pairs.csv",pairs)
    write_csv(phase/"jacobian_range_summary.csv",[{"lower":lo,"upper":up,"condition_mean":float(np.mean([x["condition_number"] for x in jrows if x["lower"]==lo])),"rank_mean":float(np.mean([x["threshold_rank"] for x in jrows if x["lower"]==lo]))} for lo,up in RANGES])
    plt.figure(figsize=(8,4));
    for lo,up in RANGES:
        vals=[x for x in svrows if x["lower"]==lo];plt.semilogy(range(1,21),[np.mean([v["singular_value"] for v in vals if v["singular_index"]==k]) for k in range(1,21)],label=f"{lo:g}-{up:g}")
    plt.legend();plt.xlabel("Singular value index");plt.ylabel("Mean singular value");plt.tight_layout();plt.savefig(phase/"singular_value_comparison.png",dpi=180);plt.close()
    plt.figure(figsize=(8,4));plt.bar([f"{a:g}-{b:g}" for a,b in RANGES],[np.mean([x["condition_number"] for x in jrows if x["lower"]==a]) for a,b in RANGES]);plt.yscale("log");plt.ylabel("Condition number");plt.tight_layout();plt.savefig(phase/"condition_rank_comparison.png",dpi=180);plt.close();log(args,"Phase D complete");return jrows,crows,pairs


def final_outputs(args, points, b, c, j, collisions):
    phase=Path(args.results_dir)/"phase_final";phase.mkdir(parents=True,exist_ok=True);write_csv(phase/"publication_summary.csv",b+c);write_csv(phase/"range_boundary_summary.csv",b);write_csv(phase/"sampling_conclusion.csv",[{"selected_num_points":points}]);write_csv(phase/"rescue_conclusion.csv",c);write_csv(phase/"identifiability_summary.csv",collisions)
    best30=[r for r in b if r["lower"]==30];near=[r for r in b if r["external_normalized_mae"]>=.245 or r["external_mean_corr"]<.12 or r["external_mean_std_ratio"]<.12]
    text=["# Stage 20 recommendation","",f"Selected sampling resolution: {points}.","",f"Main-range candidate: 30-70 nm; wide-range boundary begins at: {near[0]['lower']}-{near[0]['upper']} nm." if near else "No scanned range reached the predefined midpoint-like criterion.","", "Single-spectrum results are not interpreted as unique layer-thickness recovery. Jacobian and collision diagnostics are descriptive and were not used to retune any model."]
    (phase/"final_recommendation.md").write_text("\n".join(text),encoding="utf-8")
    root=Path(args.results_dir);report=root/"stage20_wide_thickness_range_report.md";report.write_text("# Stage 20 wide thickness range report\n\nSee phase_final CSV files for sampling, range, rescue, and identifiability summaries.\n",encoding="utf-8")
    # Required high-level figures from aggregate results.
    plt.figure(figsize=(8,4));
    for m in METHODS:
        x=sorted([r for r in b if r["method"]==m],key=lambda z:z["upper"]);plt.plot([r["upper"]-r["lower"] for r in x],[r["external_absolute_mae_nm"] for r in x],marker="o",label=m)
    plt.legend();plt.xlabel("Thickness range width (nm)");plt.ylabel("Absolute MAE (nm)");plt.tight_layout();plt.savefig(root/"range_vs_absolute_mae.png",dpi=180);plt.close()
    for key,file,label in (("external_normalized_mae","range_vs_normalized_mae.png","Normalized MAE"),("external_mean_corr","range_vs_corr.png","Mean correlation"),("external_mean_std_ratio","range_vs_std_ratio.png","Mean std ratio")):
        plt.figure(figsize=(8,4));
        for m in METHODS:
            x=sorted([r for r in b if r["method"]==m],key=lambda z:z["upper"]);plt.plot([f"{r['lower']:g}-{r['upper']:g}" for r in x],[r[key] for r in x],marker="o",label=m)
        plt.legend();plt.ylabel(label);plt.xticks(rotation=20);plt.tight_layout();plt.savefig(root/file,dpi=180);plt.close()
    archive=root.parent/(root.name+".zip");tmp=root.parent/(root.name+"_package");
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir();shutil.copy2(Path(__file__),tmp/SCRIPT)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() not in {".dat",".npz",".pt"} and p.name!="run.log":
            d=tmp/p.relative_to(root);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
    if archive.exists():archive.unlink()
    shutil.make_archive(str(archive.with_suffix("")),"zip",tmp);shutil.rmtree(tmp);return archive


def dry_run(args):
    print("Stage 20 dry run")
    print("input: one normal-incidence R(lambda) + normalized wavelength; output: one 20-layer thickness vector")
    print("network: Stage13CNN; methods: cnn_nn, cnn_pinn_multiscale only")
    print("no TFNN/multi-candidate/multi-angle/polarization/transmission/50-or-100-layer task")
    print("Phase A -> B (8 models) -> C seed0 (3 models; extra seeds conditional) -> D; wall limit applies")
    print("output="+args.results_dir)


def main():
    p=argparse.ArgumentParser(description="Stage 20 wide thickness range suite")
    p.add_argument("--run-stage20",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--results-dir",default="results/stage20_wide_thickness_range_suite_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu");p.add_argument("--wall-clock-limit-hours",type=float,default=11.5);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--sim-batch-size",type=int,default=128)
    args=p.parse_args()
    if args.dry_run:dry_run(args);return
    if not args.run_stage20:p.error("Use --run-stage20 or --dry-run.")
    repo=Path(__file__).resolve().parents[1];root=Path(args.results_dir);root.mkdir(parents=True,exist_ok=True);before=git_state(repo,root/"git_status_start.txt");ctx={"started":time.time(),"limit_seconds":args.wall_clock_limit_hours*3600};device=device_for(args.device)
    try:
        points=phase_a(args,ctx,device);b=phase_b(args,ctx,points,device);c,ce=phase_c(args,ctx,points,device,b) if not hard_deadline(ctx) else ([],[]);j,coll,pairs=phase_d(args,ctx,points,device) if not hard_deadline(ctx) else ([],[],[]);archive=final_outputs(args,points,b,c,j,coll)
    except Exception as exc:
        (root/"failed_tasks.txt").write_text(f"{type(exc).__name__}: {exc}\n",encoding="utf-8");log(args,f"BLOCKING ERROR {type(exc).__name__}: {exc}");raise
    after=git_state(repo,root/"git_status_end.txt");unexpected={x for x in after-before if x!="?? src/stage20_wide_thickness_range_suite.py" and not x.startswith("?? results/")}
    if unexpected:raise RuntimeError(f"Unexpected changes outside Stage20: {sorted(unexpected)}")
    log(args,f"all complete elapsed_seconds={elapsed(ctx):.1f} archive={archive}")


if __name__=="__main__":main()
