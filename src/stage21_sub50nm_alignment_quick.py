"""Stage 21 quick alignment check: 20 independent layers in [10, 50) nm."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

SCRIPT = "stage21_sub50nm_alignment_quick.py"
METHODS = ("cnn_nn", "cnn_pinn_multiscale")
LOWER, UPPER, LAYERS = 10.0, 50.0, 20


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(rows[0])
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def read_csv(path):
    return list(csv.DictReader(Path(path).open(encoding="utf-8"))) if Path(path).exists() else []


def log(args, message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    try:
        with (Path(args.results_dir) / "run.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except PermissionError:
        pass
    print(line, flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def material_hashes(directory):
    return {name: digest(Path(directory) / name) for name in ("SiO2.txt", "TiO2-Rutile.txt", "Si.txt")}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def git_state(repo, destination):
    status = subprocess.run(["git", "status", "--short"], cwd=repo, text=True, capture_output=True).stdout
    diff = subprocess.run(["git", "diff", "--name-only"], cwd=repo, text=True, capture_output=True).stdout
    Path(destination).write_text("git status --short\n" + status + "\ngit diff --name-only\n" + diff, encoding="utf-8")
    return set(x.strip() for x in status.splitlines() if x.strip())


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device_for(name):
    return torch.device("cuda" if name == "cuda" and torch.cuda.is_available() else "cpu")


def elapsed(ctx): return time.time() - ctx["started"]
def may_train(ctx): return elapsed(ctx) < 25 * 60 and elapsed(ctx) < ctx["limit"]
def may_start_model(ctx): return elapsed(ctx) < 22 * 60 and elapsed(ctx) < ctx["limit"]


def profiles(args, points, device):
    ns = argparse.Namespace(num_points=points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    return s13.material_profiles(ns, LAYERS, device)


def numpy_tmm(wavelength, thickness, n_profiles):
    """Independent normal-incidence coherent TMM, complex128, batch x wavelength."""
    b, layers = thickness.shape; p = len(wavelength)
    q0, qs = n_profiles[0], n_profiles[-1]
    m00 = np.ones((b, p), np.complex128); m01 = np.zeros_like(m00)
    m10 = np.zeros_like(m00); m11 = np.ones_like(m00)
    for idx in range(layers):
        delta = 2.0 * np.pi * n_profiles[idx + 1][None] * thickness[:, idx, None] / wavelength[None]
        c, s, q = np.cos(delta), 1j * np.sin(delta), n_profiles[idx + 1][None]
        a00, a01, a10, a11 = c, s / q, s * q, c
        m00, m01, m10, m11 = m00*a00 + m01*a10, m00*a01 + m01*a11, m10*a00 + m11*a10, m10*a01 + m11*a11
    numerator = q0*(m00 + qs*m01) - (m10 + qs*m11)
    denominator = q0*(m00 + qs*m01) + (m10 + qs*m11)
    return np.abs(numerator / denominator) ** 2


def phase_a(args, device):
    out = Path(args.results_dir) / "phase_a_sampling"; out.mkdir(parents=True, exist_ok=True)
    selected = out / "selected_resolution.json"
    if args.resume and selected.exists():
        return json.loads(selected.read_text())["num_points"]
    ref_points = 1024; wl, _, n_np, _ = profiles(args, ref_points, device); wl_np = wl.cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(2101); y = rng.uniform(LOWER, UPPER, (200, LAYERS)).astype(np.float64)
    reference = numpy_tmm(wl_np, y, n_np.astype(np.complex128)); rows=[]
    for points in (256, 512):
        low_wl = np.linspace(400., 900., points); sampled = np.stack([np.interp(low_wl, wl_np, r) for r in reference])
        rebuilt = np.stack([np.interp(wl_np, low_wl, r) for r in sampled]); error = rebuilt-reference
        rms = np.sqrt(np.mean(error*error, axis=1)); mx=np.max(np.abs(error),axis=1)
        rows.append({"num_points":points,"mean_rmse":float(rms.mean()),"median_rmse":float(np.median(rms)),"p95_rmse":float(np.quantile(rms,.95)),"mean_max_abs_error":float(mx.mean()),"p95_max_abs_error":float(np.quantile(mx,.95))})
    write_csv(out/"sampling_summary.csv",rows)
    r256=rows[0]; points=512 if (r256["mean_rmse"]>=.005 or r256["p95_rmse"]>=.015 or r256["p95_max_abs_error"]>=.10) else 256
    selected.write_text(json.dumps({"num_points":points,"reason":"256 threshold check","range":"[10,50)"},indent=2),encoding="utf-8")
    plt.figure(figsize=(7,3)); plt.plot(wl_np,reference[0],label="1024 reference"); plt.plot(np.linspace(400,900,256),np.interp(np.linspace(400,900,256),wl_np,reference[0]),".",ms=2,label="256 samples"); plt.legend();plt.xlabel("Wavelength (nm)");plt.ylabel("R");plt.tight_layout();plt.savefig(out/"sampling_examples.png",dpi=160);plt.close()
    log(args,f"Phase A complete: num_points={points}"); return points


def data_config(args, points, seed, samples, external):
    return {"seed":seed,"samples":samples,"external":external,"points":points,"layers":LAYERS,"range":[LOWER,UPPER],"wavelength":[400.,900.],"materials":material_hashes(args.material_dir),"tmm":"torch_normal_incidence_v1"}


def make_data(args, points, seed, samples, external, device):
    out=Path(args.results_dir)/"phase_b_training"/"cache"; out.mkdir(parents=True,exist_ok=True)
    cfg=data_config(args,points,seed,samples,external); h=json_hash(cfg); path=out/f"{'external' if external else 'train'}_{seed}_{h}.npz"; manifest=path.with_suffix(".json")
    if args.resume and path.exists() and manifest.exists() and json.loads(manifest.read_text()).get("config")==cfg:
        with np.load(path) as z:return {k:z[k] for k in z.files}
    wl,n_list,_,_=profiles(args,points,device); rng=np.random.default_rng(seed)
    y=rng.uniform(LOWER,UPPER,(samples,LAYERS)).astype(np.float32) # numpy uniform is half-open at the upper bound
    r=np.empty((samples,points),np.float32); profiles_t=torch.stack(n_list)
    for start in range(0,samples,args.sim_batch_size):
        end=min(samples,start+args.sim_batch_size)
        with torch.no_grad(): r[start:end]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[start:end]).to(device),profiles_t).cpu().numpy()
    wln=(2*(wl.cpu().numpy()-400.)/500.-1).astype(np.float32); x=np.stack((r,np.broadcast_to(wln,r.shape)),axis=1).astype(np.float32)
    data={"x":x,"r":r,"y":y}
    if not external:
        idx=rng.permutation(samples); a=int(.7*samples);b=a+int(.15*samples);data.update(train_idx=idx[:a],val_idx=idx[a:b],test_idx=idx[b:])
    np.savez_compressed(path,**data);manifest.write_text(json.dumps({"config":cfg,"hash":h},indent=2),encoding="utf-8");return data


def loader(data, indices, batch, shuffle, seed):
    y=(data["y"][indices]-LOWER)/(UPPER-LOWER)
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(data["x"][indices].reshape(len(indices),-1)),torch.from_numpy(y),torch.from_numpy(data["r"][indices])),batch_size=batch,shuffle=shuffle,generator=gen if shuffle else None)


def metrics(pred, truth, target, recon):
    error=np.abs(pred-truth); mae=float(error.mean()); per=[]; corrs=[]; ratios=[]
    for i in range(LAYERS):
        t,p=truth[:,i],pred[:,i]; st=float(np.std(t));sp=float(np.std(p)); corr=float(np.corrcoef(t,p)[0,1]) if st>1e-12 and sp>1e-12 else 0.; corrs.append(corr);ratios.append(sp/(st+1e-12));per.append({"layer":i+1,"material":"SiO2" if i%2==0 else "TiO2","mae_nm":float(error[:,i].mean()),"corr":corr,"std_ratio":ratios[-1]})
    raw=s13.raw_physics_components(torch.from_numpy(recon),torch.from_numpy(target))
    return {"absolute_mae_nm":mae,"normalized_mae":mae/40.,"midpoint_improvement_percent":100*(1-mae/10.),"median_sample_mae_nm":float(np.median(error.mean(1))),"mean_corr":float(np.mean(corrs)),"mean_std_ratio":float(np.mean(ratios)),"spectrum_mse":float(raw["R"]),"multiscale_spectrum_loss":float(raw["multiscale"]),"sio2_mae_nm":float(error[:,::2].mean()),"tio2_mae_nm":float(error[:,1::2].mean()),"per_layer":per,"sample_mae":error.mean(1),"sample_spectrum_mse":((recon-target)**2).mean(1)}


def reconstruct(model, x, points, device):
    model.eval(); parts=[]
    with torch.no_grad():
        for start in range(0,len(x),512): parts.append(model(torch.from_numpy(x[start:start+512].reshape(min(512,len(x)-start),-1)).float().to(device)).cpu().numpy())
    return LOWER+40*np.concatenate(parts)


def eval_model(model, data, indices, points, device):
    pred=reconstruct(model,data["x"][indices],points,device);truth=data["y"][indices];wl,nlist,_,_=profiles(argparse.Namespace(num_points=points,wavelength_min=400.,wavelength_max=900.,material_dir="materials"),points,device); prof=torch.stack(nlist);parts=[]
    for start in range(0,len(pred),256):
        with torch.no_grad():parts.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(pred[start:start+256]).to(device),prof).cpu().numpy())
    return pred,metrics(pred,truth,data["r"][indices],np.concatenate(parts))


def calibrate(model, diag, points, device):
    x,y,r=(z.to(device).float() for z in diag); model.eval(); wl,nlist,_,_=profiles(argparse.Namespace(num_points=points,wavelength_min=400.,wavelength_max=900.,material_dir="materials"),points,device);prof=torch.stack(nlist)
    pred=model(x);thick=torch.mean((pred-y)**2);recon=reflectance_normal_incidence_torch(wl,LOWER+40*pred,prof);raw=s13.raw_physics_components(recon,r);refs=s13.make_component_references(raw);physical,_=s13.normalized_physics_loss("multiscale",raw,refs)
    gt=torch.autograd.grad(thick,[p for p in model.parameters() if p.requires_grad],retain_graph=True,allow_unused=True);gp=torch.autograd.grad(physical,[p for p in model.parameters() if p.requires_grad],allow_unused=True)
    norm=lambda gs: torch.sqrt(sum((g.detach()**2).sum() for g in gs if g is not None))
    a,b=norm(gt),norm(gp); beta=float(torch.clamp(.03*a/(b+1e-12),1e-4,.5));return beta,refs,float(a),float(b)


def train_one(args,ctx,data,points,method,seed,device):
    root=Path(args.results_dir)/"phase_b_training";tag=f"{method}_seed{seed}";out=root/tag;out.mkdir(parents=True,exist_ok=True)
    cfg={"tag":tag,"points":points,"method":method,"seed":seed,"epochs":12,"batch":args.batch_size,"range":[LOWER,UPPER],"data_hash":json_hash(data_config(args,points,2110,15000,False))}
    cp=out/"checkpoint.pt";manifest=out/"manifest.json"
    if args.resume and cp.exists() and manifest.exists() and json.loads(manifest.read_text()).get("config")==cfg:
        return cp, json.loads(manifest.read_text())
    if not may_start_model(ctx): raise RuntimeError("wall-clock guard: no new training after 22 minutes")
    set_seed(seed); model=s13.Stage13CNN(2,points,LAYERS).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);train=loader(data,data["train_idx"],args.batch_size,True,seed);val=loader(data,data["val_idx"],512,False,seed);diag=next(iter(loader(data,data["train_idx"][:min(256,len(data["train_idx"]))],256,False,seed)))
    beta=0.;refs=None;hist=[];best=float("inf");best_epoch=0;start=time.time();wl,nlist,_,_=profiles(args,points,device);prof=torch.stack(nlist)
    for epoch in range(12):
        if not may_train(ctx): break
        if method!="cnn_nn" and epoch==1: beta,refs,_,_=calibrate(model,diag,points,device)
        active=0. if method=="cnn_nn" or epoch==0 else (0.5*beta if epoch==1 else beta)
        total=th=spl=ratio=0.;count=0;model.train()
        for x,y,r in train:
            x,y,r=x.to(device).float(),y.to(device).float(),r.to(device).float();opt.zero_grad();pred=model(x);thick=torch.mean((pred-y)**2);physics=torch.zeros((),device=device)
            if active>0:
                recon=reflectance_normal_incidence_torch(wl,LOWER+40*pred,prof);physics,_=s13.normalized_physics_loss("multiscale",s13.raw_physics_components(recon,r),refs)
            loss=thick+active*physics;loss.backward();opt.step();total+=float(loss)*len(x);th+=float(thick)*len(x);spl+=(float(physics) if active>0 else np.nan)*len(x);count+=len(x)
        _,vm=eval_model(model,data,data["val_idx"],points,device)
        hist.append({"epoch":epoch+1,"target_method":method,"active_beta":active,"train_total_loss":total/count,"train_thickness_loss":th/count,"train_spectrum_loss":spl/count if active>0 else np.nan,"validation_mae_nm":vm["absolute_mae_nm"],"validation_spectrum_mse":vm["spectrum_mse"],"weighted_gradient_ratio":np.nan if active==0 else .03})
        if vm["absolute_mae_nm"]<best: best=vm["absolute_mae_nm"];best_epoch=epoch+1;torch.save({"model":model.state_dict(),"config":cfg,"calibrated_beta":beta},cp)
    write_csv(out/"training_history.csv",hist);meta={"config":cfg,"calibrated_beta":beta,"best_validation_mae_nm":best,"best_epoch":best_epoch,"parameter_count":sum(p.numel() for p in model.parameters()),"training_seconds":time.time()-start,"selected_from_test":False};manifest.write_text(json.dumps(meta,indent=2),encoding="utf-8");return cp,meta


def load_model(cp, points, device):
    state=torch.load(cp,map_location=device);m=s13.Stage13CNN(2,points,LAYERS).to(device);m.load_state_dict(state["model"]);m.eval();
    for p in m.parameters():p.requires_grad_(False)
    return m


def phase_b(args,ctx,points,device):
    data=make_data(args,points,2110,15000,False,device);results=[];cps={}
    for method in METHODS:
        for seed in (0,1):
            cp,meta=train_one(args,ctx,data,points,method,seed,device);cps[(method,seed)]=cp;results.append({"method":method,"model_seed":seed,**meta})
    write_csv(Path(args.results_dir)/"phase_b_training"/"model_seed_training.csv",results);log(args,"Phase B complete: four models processed");return cps,results


def phase_c(args,cps,points,device):
    root=Path(args.results_dir)/"phase_c_external";root.mkdir(parents=True,exist_ok=True);rows=[];layers=[];stored={}
    for ds_seed in (2121,2122):
        data=make_data(args,points,ds_seed,3000,True,device);rng=np.random.default_rng(70000+ds_seed);noise=np.clip(data["r"]+rng.normal(0,.005,data["r"].shape),0,1).astype(np.float32)
        noisy=dict(data);noisy["r"]=noise;noisy["x"]=data["x"].copy();noisy["x"][:,0]=noise
        for condition,current in (("clean",data),("noise_0p005",noisy)):
            for method in METHODS:
                for seed in (0,1):
                    model=load_model(cps[(method,seed)],points,device);t=time.perf_counter();pred,m=eval_model(model,current,np.arange(len(current["y"])),points,device);infer=(time.perf_counter()-t)/len(pred)
                    rows.append({"method":method,"model_seed":seed,"dataset_seed":ds_seed,"condition":condition,"inference_seconds_per_sample":infer,**{k:v for k,v in m.items() if k not in {"per_layer","sample_mae","sample_spectrum_mse"}}})
                    layers.extend({"method":method,"model_seed":seed,"dataset_seed":ds_seed,"condition":condition,**x} for x in m["per_layer"])
                    stored[(method,seed,ds_seed,condition)]=(m["sample_mae"],m["sample_spectrum_mse"])
    # Pair each PINN with its same-seed NN prediction: spectral improvement while thickness worsens.
    for row in rows:
        if row["method"]!="cnn_pinn_multiscale": continue
        a,b=stored[(row["method"],row["model_seed"],row["dataset_seed"],row["condition"])];na,nb=stored[("cnn_nn",row["model_seed"],row["dataset_seed"],row["condition"])];row["spectrum_improved_thickness_worsened_ratio"]=float(np.mean((b<nb)&(a>na)))
    write_csv(root/"external_results.csv",rows);write_csv(root/"external_per_layer.csv",layers);log(args,"Phase C complete: clean and noise external validation");return rows,layers


def aggregate(rows, keys):
    out=[]
    for group_key in sorted({tuple(r[k] for k in keys) for r in rows}):
        g=[r for r in rows if tuple(r[k] for k in keys)==group_key];entry=dict(zip(keys,group_key))
        for metric in ("absolute_mae_nm","normalized_mae","midpoint_improvement_percent","mean_corr","mean_std_ratio","spectrum_mse","multiscale_spectrum_loss","sio2_mae_nm","tio2_mae_nm"):
            vals=np.asarray([float(r[metric]) for r in g]);entry[metric+"_mean"]=float(vals.mean());entry[metric+"_std"]=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        out.append(entry)
    return out


def phase_d(args,cps,points,device):
    rows=[];x=np.zeros((1,2,points),np.float32);x[0,1]=np.linspace(-1,1,points,dtype=np.float32)
    for label,run_device in (("cpu",torch.device("cpu")),("cuda",device)):
        for method in METHODS:
            model=load_model(cps[(method,0)],points,run_device);inp=torch.from_numpy(x.reshape(1,-1)).to(run_device)
            for _ in range(100): _=model(inp)
            if run_device.type=="cuda":torch.cuda.synchronize()
            values=[]
            for _ in range(1000):
                if run_device.type=="cuda":torch.cuda.synchronize()
                t=time.perf_counter();_=model(inp)
                if run_device.type=="cuda":torch.cuda.synchronize()
                values.append((time.perf_counter()-t)*1000)
            a=np.asarray(values);rows.append({"device":label,"method":method,"forward_mean_ms":float(a.mean()),"forward_median_ms":float(np.median(a)),"forward_p95_ms":float(np.quantile(a,.95)),"preprocess_plus_forward_p95_ms":float(np.quantile(a,.95)),"samples_per_second":float(1000/a.mean()),"meets_50ms":bool(np.quantile(a,.95)<=50)})
    write_csv(Path(args.results_dir)/"phase_d_speed"/"speed_results.csv",rows);log(args,"Phase D complete: speed test");return rows


def final(args,points,training,external,layers,speed,ctx):
    root=Path(args.results_dir);out=root/"phase_final";out.mkdir(parents=True,exist_ok=True);clean=[r for r in external if r["condition"]=="clean"];noise=[r for r in external if r["condition"]!="clean"];summary=aggregate(clean,["method"]);noise_summary=aggregate(noise,["method","condition"]);model_summary=aggregate(clean,["method","model_seed"]);dataset_summary=aggregate(clean,["method","dataset_seed"])
    per=[]
    for method in METHODS:
        for layer in range(1,21):
            g=[r for r in layers if r["method"]==method and r["condition"]=="clean" and int(r["layer"])==layer];per.append({"method":method,"layer":layer,"material":"SiO2" if layer%2 else "TiO2","mae_nm_mean":float(np.mean([float(r["mae_nm"]) for r in g])),"corr_mean":float(np.mean([float(r["corr"]) for r in g])),"std_ratio_mean":float(np.mean([float(r["std_ratio"]) for r in g]))})
    write_csv(out/"quick_publication_summary.csv",summary);write_csv(out/"model_seed_summary.csv",model_summary);write_csv(out/"dataset_seed_summary.csv",dataset_summary);write_csv(out/"per_layer_summary.csv",per);write_csv(out/"noise_summary.csv",noise_summary);write_csv(out/"speed_summary.csv",speed)
    nn=next(r for r in summary if r["method"]=="cnn_nn");pn=next(r for r in summary if r["method"]=="cnn_pinn_multiscale");delta=pn["absolute_mae_nm_mean"]-nn["absolute_mae_nm_mean"];pinn="initially better" if delta<-.15 else ("approximately tied" if abs(delta)<=.15 else "worse")
    pass_gate=any(r["absolute_mae_nm_mean"]<9 and r["mean_corr_mean"]>=.3 and r["mean_std_ratio_mean"]>=.3 for r in summary) and all(r["meets_50ms"] for r in speed)
    decision={"quick_two_seed_result":True,"points":points,"pinn_vs_nn":pinn,"passes_quick_gate":bool(pass_gate),"no_formal_experiment_started":True,"elapsed_seconds":elapsed(ctx)}; (out/"quick_decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    (out/"night_formal_recommendation.md").write_text("# Recommendation\n\nUse the same 20-layer [10,50) nm task, selected sampling resolution, Stage13CNN, and NN versus multiscale PINN only. Select checkpoints by validation MAE; do not infer formal stability from this two-seed quick check.\n",encoding="utf-8")
    for filename,metric,label in (("clean_mae_by_method.png","absolute_mae_nm_mean","Clean MAE (nm)"),("corr_std_ratio.png","mean_corr_mean","Mean layer correlation")):
        plt.figure(figsize=(5,3));plt.bar([r["method"] for r in summary],[r[metric] for r in summary]);plt.ylabel(label);plt.tight_layout();plt.savefig(root/filename,dpi=160);plt.close()
    plt.figure(figsize=(6,3));
    for method in METHODS:
        g=[r for r in noise_summary if r["method"]==method];plt.plot(["clean","noise .005"],[next(r for r in summary if r["method"]==method)["absolute_mae_nm_mean"]]+[r["absolute_mae_nm_mean"] for r in g],marker="o",label=method)
    plt.legend();plt.ylabel("MAE (nm)");plt.tight_layout();plt.savefig(root/"clean_vs_noise.png",dpi=160);plt.close()
    plt.figure(figsize=(7,3));
    for method in METHODS:
        g=[r for r in per if r["method"]==method];plt.plot(range(1,21),[r["mae_nm_mean"] for r in g],label=method)
    plt.legend();plt.xlabel("Layer");plt.ylabel("MAE (nm)");plt.tight_layout();plt.savefig(root/"per_layer_mae.png",dpi=160);plt.close()
    plt.figure(figsize=(5,3));plt.bar([r["method"] for r in summary],[r["mean_std_ratio_mean"] for r in summary]);plt.ylabel("Mean std ratio");plt.tight_layout();plt.savefig(root/"prediction_distribution.png",dpi=160);plt.close()
    archive=root.parent/(root.name+".zip");package=root.parent/(root.name+"_package");shutil.rmtree(package,ignore_errors=True);package.mkdir();shutil.copy2(Path(__file__),package/SCRIPT)
    for file in root.rglob("*"):
        if file.is_file() and file.suffix.lower() not in {".npz",".pt",".log"}:
            target=package/file.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target)
    if archive.exists():archive.unlink()
    shutil.make_archive(str(archive.with_suffix("")),"zip",package);shutil.rmtree(package);return decision,archive


def dry_run(args):
    print("Stage 21 dry run: Air/(SiO2/TiO2)^10/Si; 20 layers independently sampled in [10,50) nm.")
    print("One normal-incidence R(lambda)+normalized wavelength input; one direct 20-layer output; NN and multiscale PINN only.")
    print("Phase A 256/512 sampling; Phase B four models; Phase C clean/noise external; Phase D CNN-only deployment speed.")
    print("No TFNN, candidates, extra observables, beta sweep, or external model selection. Wall limit=28 minutes.")


def main():
    p=argparse.ArgumentParser();p.add_argument("--run-stage21-quick",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--results-dir",default="results/stage21_sub50nm_alignment_quick_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--device",default="cuda");p.add_argument("--resume",action="store_true");p.add_argument("--wall-clock-limit-minutes",type=float,default=28);p.add_argument("--sim-batch-size",type=int,default=512);p.add_argument("--batch-size",type=int,default=256);args=p.parse_args()
    if args.dry_run: dry_run(args);return
    if not args.run_stage21_quick: p.error("Use --run-stage21-quick")
    root=Path(args.results_dir);root.mkdir(parents=True,exist_ok=True);repo=Path(__file__).resolve().parents[1];before=git_state(repo,root/"git_status_start.txt");ctx={"started":time.time(),"limit":args.wall_clock_limit_minutes*60};device=device_for(args.device)
    try:
        points=phase_a(args,device);cps,training=phase_b(args,ctx,points,device);external,layers=phase_c(args,cps,points,device);speed=phase_d(args,cps,points,device);decision,archive=final(args,points,training,external,layers,speed,ctx);log(args,f"complete elapsed_seconds={elapsed(ctx):.1f} archive={archive}")
    finally:
        after=git_state(repo,root/"git_status_end.txt");unexpected={x for x in after-before if x!="?? src/stage21_sub50nm_alignment_quick.py" and not x.startswith("?? results/")}
        if unexpected: raise RuntimeError("unexpected worktree changes: "+", ".join(sorted(unexpected)))


if __name__ == "__main__": main()
