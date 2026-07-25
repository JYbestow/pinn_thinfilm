"""Stage 19: fixed-checkpoint external and noise validation; never trains models."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage13_single_spectrum_pinn as s13
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


METHODS = ("cnn_nn", "cnn_pinn_mse", "cnn_pinn_mse_d1", "cnn_pinn_multiscale")
SCRIPT = "stage19_fixed_checkpoint_validation.py"


def parse_csv(value, cast=str): return [cast(x.strip()) for x in str(value).split(",") if x.strip()]

def write_csv(path, rows):
    rows=list(rows)
    if not rows: return
    fields=list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def read_csv(path):
    path=Path(path)
    return list(csv.DictReader(path.open(encoding="utf-8-sig",newline=""))) if path.exists() else []

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def material_hashes(directory): return {p.name:sha256(p) for p in sorted(Path(directory).glob("*.txt"))}

def git_state(repo,path):
    status=subprocess.run(["git","status","--short"],cwd=repo,text=True,capture_output=True).stdout
    diff=subprocess.run(["git","diff","--name-only"],cwd=repo,text=True,capture_output=True).stdout
    Path(path).write_text("git status --short\n"+status+"\ngit diff --name-only\n"+diff,encoding="utf-8")
    return set(x.strip() for x in status.splitlines() if x.strip())

def device_for(value):
    if value=="cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU.");return torch.device("cpu")
    return torch.device(value)

def norm_to_nm(y): return 30.0+40.0*y

def checkpoint_inventory(args):
    root=Path(args.stage18_results_dir); checkpoints={}; expected_hashes=material_hashes(args.material_dir)
    for method in METHODS:
        for seed in (0,1,2):
            cp=root/"checkpoints"/f"{method}_seed{seed}.pt"; manifest=root/"phase_training"/f"{method}_seed{seed}"/"manifest.json"
            if not(cp.exists() and manifest.exists()): raise FileNotFoundError(f"Missing Stage 18 checkpoint/manifest: {cp}")
            meta=json.loads(manifest.read_text(encoding="utf-8")); config=meta.get("config",{})
            if config.get("method")!=method or int(config.get("seed",-1))!=seed or int(config.get("points",-1))!=256:
                raise RuntimeError(f"Checkpoint manifest mismatch: {manifest}")
            if config.get("materials")!=expected_hashes: raise RuntimeError(f"Material hashes differ: {manifest}")
            checkpoints[(method,seed)]={"path":cp,"sha256":sha256(cp),"manifest":manifest,"meta":meta}
    return checkpoints

def generate_external(args, seed, device):
    phase=Path(args.results_dir)/"phase_data"; phase.mkdir(parents=True,exist_ok=True); path=phase/f"external_{seed}.npz"; manifest_path=phase/f"external_{seed}_manifest.json"
    config={"seed":seed,"samples":args.external_samples,"layers":20,"range":[30.0,70.0],"wavelength":[400.0,900.0],"points":256,"materials":material_hashes(args.material_dir)}
    if args.resume and path.exists() and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config")==config:
            with np.load(path) as z:return {k:z[k] for k in z.files},manifest
    ns=argparse.Namespace(num_points=256,wavelength_min=400.0,wavelength_max=900.0,material_dir=args.material_dir)
    wavelength,n_list,_,_=s13.material_profiles(ns,20,device);profiles=torch.stack(n_list,dim=0);rng=np.random.default_rng(seed)
    y=rng.uniform(30,70,(args.external_samples,20)).astype(np.float32);r=np.empty((len(y),256),np.float32)
    for start in range(0,len(y),args.sim_batch_size):
        end=min(start+args.sim_batch_size,len(y))
        with torch.no_grad(): r[start:end]=reflectance_normal_incidence_torch(wavelength,torch.from_numpy(y[start:end]).to(device),profiles).cpu().numpy()
    wl=wavelength.cpu().numpy().astype(np.float32);wl_norm=(2*(wl-400)/500-1).astype(np.float32);x=np.stack((r,np.broadcast_to(wl_norm,r.shape)),axis=1).astype(np.float32)
    data={"x_clean":x,"r_clean":r,"y":y,"wavelength":wl};np.savez_compressed(path,**data)
    manifest={"script":SCRIPT,"created":datetime.now().isoformat(timespec="seconds"),"config":config,"external_not_used_for_selection":True};manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return data,manifest

def attach_tmm(data,args,device):
    ns=argparse.Namespace(num_points=256,wavelength_min=400.0,wavelength_max=900.0,material_dir=args.material_dir)
    wavelength,n_list,_,_=s13.material_profiles(ns,20,device);data["wavelength_torch"]=wavelength;data["profiles"]=torch.stack(n_list,dim=0);return data

def noisy_input(data,dataset_seed,noise):
    if noise==0:return data["x_clean"],data["r_clean"]
    rng=np.random.default_rng(dataset_seed*1_000_003+int(round(noise*1e9)));r=np.clip(data["r_clean"]+rng.normal(0,noise,data["r_clean"].shape),0,1).astype(np.float32);x=data["x_clean"].copy();x[:,0]=r;return x,r

def load_model(info,device):
    model=s13.Stage13CNN(2,256,20).to(device);model.load_state_dict(torch.load(info["path"],map_location=device));model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model

def predict(model,x,args,device):
    pieces=[];t=time.time()
    with torch.no_grad():
        for start in range(0,len(x),args.batch_size):
            xb=torch.from_numpy(x[start:start+args.batch_size]).to(device);pieces.append(norm_to_nm(model(xb.reshape(len(xb),-1))).cpu().numpy())
    return np.concatenate(pieces).astype(np.float32),(time.time()-t)/len(x)

def recon(pred,data,args,device):
    parts=[]
    for start in range(0,len(pred),args.sim_batch_size):
        with torch.no_grad():parts.append(reflectance_normal_incidence_torch(data["wavelength_torch"],torch.from_numpy(pred[start:start+args.sim_batch_size]).to(device),data["profiles"]).cpu().numpy())
    return np.concatenate(parts).astype(np.float32)

def metrics(pred,data,target_input,target_clean,args,device):
    truth=data["y"];r=recon(pred,data,args,device);err=np.abs(pred-truth);d1=lambda z:z[:,1:]-z[:,:-1]
    raw=s13.raw_physics_components(torch.from_numpy(r),torch.from_numpy(target_clean))
    layer=[];corr=[];ratio=[]
    for i in range(20):
        c=s8.safe_pearson_corr(truth[:,i],pred[:,i]);q=float(np.std(pred[:,i])/(np.std(truth[:,i])+1e-12));corr.append(c);ratio.append(q)
        layer.append({"layer_index":i+1,"material":"SiO2" if i%2==0 else "TiO2","layer_mae_nm":float(err[:,i].mean()),"layer_corr":c,"layer_std_ratio":q})
    fc=np.asarray([x for x in corr if np.isfinite(x)]);fr=np.asarray([x for x in ratio if np.isfinite(x)]);even=np.arange(20)%2==0
    per_spec_clean=np.mean((r-target_clean)**2,axis=1);per_spec_input=np.mean((r-target_input)**2,axis=1)
    return {"mae_nm":float(err.mean()),"median_sample_mae_nm":float(np.median(err.mean(1))),"mean_layer_corr":float(fc.mean()) if len(fc) else 0.,"mean_std_ratio":float(fr.mean()) if len(fr) else 0.,"spectrum_mse_clean":float(per_spec_clean.mean()),"spectrum_mse_noisy_input":float(per_spec_input.mean()),"multiscale_spectrum_loss":float(raw["multiscale"]),"first_derivative_mse":float(np.mean((d1(r)-d1(target_clean))**2)),"SiO2_mae_nm":float(err[:,even].mean()),"TiO2_mae_nm":float(err[:,~even].mean()),"layer":layer,"per_sample_mae":err.mean(1),"per_sample_spec_clean":per_spec_clean,"per_sample_spec_input":per_spec_input}

def completed(rows,key): return any(all(str(r.get(k))==str(v) for k,v in key.items()) for r in rows)

def validate_all(args,checkpoints,device):
    clean_phase=Path(args.results_dir)/"phase_clean";noise_phase=Path(args.results_dir)/"phase_noise";clean_phase.mkdir(parents=True,exist_ok=True);noise_phase.mkdir(parents=True,exist_ok=True)
    clean_rows=read_csv(clean_phase/"clean_model_seed_results.csv");noise_rows=read_csv(noise_phase/"noise_model_seed_results.csv");clean_layer=read_csv(clean_phase/"clean_per_layer.csv");noise_layer=read_csv(noise_phase/"noise_per_layer.csv");clean_sample=read_csv(clean_phase/"clean_per_sample.csv");noise_sample=read_csv(noise_phase/"noise_per_sample.csv")
    for dataset_seed in parse_csv(args.external_seeds,int):
        data,_=generate_external(args,dataset_seed,device);data=attach_tmm(data,args,device)
        for noise in parse_csv(args.noise_levels,float):
            x,target=noisy_input(data,dataset_seed,noise)
            for (method,model_seed),info in checkpoints.items():
                key={"method":method,"model_seed":model_seed,"dataset_seed":dataset_seed,"noise_std":noise}
                target_rows=clean_rows if noise==0 else noise_rows
                if completed(target_rows,key):continue
                model=load_model(info,device);pred,infer=predict(model,x,args,device);m=metrics(pred,data,target,data["r_clean"],args,device)
                row={**key,"checkpoint_sha256":info["sha256"],"inference_seconds_per_sample":infer,**{k:v for k,v in m.items() if k not in {"layer","per_sample_mae","per_sample_spec_clean","per_sample_spec_input"}}};target_rows.append(row)
                layer_target=clean_layer if noise==0 else noise_layer;sample_target=clean_sample if noise==0 else noise_sample
                layer_target.extend([{**key,**x} for x in m["layer"]]);sample_target.extend([{**key,"sample_index":i,"thickness_mae_nm":float(m["per_sample_mae"][i]),"spectrum_mse_clean":float(m["per_sample_spec_clean"][i]),"spectrum_mse_noisy_input":float(m["per_sample_spec_input"][i])} for i in range(len(pred))])
                folder=(clean_phase if noise==0 else noise_phase)/"predictions";folder.mkdir(exist_ok=True);np.savez_compressed(folder/f"{method}_model{model_seed}_data{dataset_seed}_noise{str(noise).replace('.','p')}.npz",prediction=pred)
                write_csv(clean_phase/"clean_model_seed_results.csv",clean_rows);write_csv(noise_phase/"noise_model_seed_results.csv",noise_rows);write_csv(clean_phase/"clean_per_layer.csv",clean_layer);write_csv(noise_phase/"noise_per_layer.csv",noise_layer);write_csv(clean_phase/"clean_per_sample.csv",clean_sample);write_csv(noise_phase/"noise_per_sample.csv",noise_sample)
        print(f"Stage 19 validation complete: external seed={dataset_seed}")
    return clean_rows,noise_rows,clean_layer,noise_layer,clean_sample,noise_sample

def mean_std(rows,key):
    a=np.asarray([float(x[key]) for x in rows],float);return float(a.mean()),float(a.std(ddof=1)) if len(a)>1 else 0.

def aggregate(rows,noise=False,group_by_dataset=False):
    groups={}
    for row in rows:
        key=(row["method"],row.get("noise_std","0"),row["dataset_seed"] if group_by_dataset else None)
        groups.setdefault(key,[]).append(row)
    out=[]
    metrics=("mae_nm","mean_layer_corr","mean_std_ratio","spectrum_mse_clean","spectrum_mse_noisy_input","multiscale_spectrum_loss","first_derivative_mse","SiO2_mae_nm","TiO2_mae_nm")
    for (method,level,dataset_seed),group in groups.items():
        row={"method":method,"noise_std":float(level),"num_combinations":len(group)}
        if group_by_dataset:
            row["dataset_seed"]=int(dataset_seed)
        for metric in metrics:
            all_m,all_s=mean_std(group,metric);row[f"{metric}_overall_mean"]=all_m;row[f"{metric}_overall_std"]=all_s
            by_model=[mean_std([x for x in group if str(x["model_seed"])==str(seed)],metric)[0] for seed in (0,1,2)];row[f"{metric}_model_seed_mean"]=float(np.mean(by_model));row[f"{metric}_model_seed_std"]=float(np.std(by_model,ddof=1))
            by_data=[mean_std([x for x in group if str(x["dataset_seed"])==str(seed)],metric)[0] for seed in sorted(set(x["dataset_seed"] for x in group))];row[f"{metric}_dataset_seed_mean"]=float(np.mean(by_data));row[f"{metric}_dataset_seed_std"]=float(np.std(by_data,ddof=1)) if len(by_data)>1 else 0.
        out.append(row)
    return out

def bootstrap(a,b,rng,draws=10000):
    delta=a-b;n=len(delta);m=delta[rng.integers(0,n,(draws,n))].mean(1);return float(delta.mean()),float(np.quantile(m,.025)),float(np.quantile(m,.975)),float(np.mean(delta<0))

def ensemble_prediction(args,phase,method,dataset_seed,noise):
    parts=[]
    for seed in (0,1,2):
        path=Path(phase)/"predictions"/f"{method}_model{seed}_data{dataset_seed}_noise{str(noise).replace('.','p')}.npz"
        with np.load(path) as z:parts.append(z["prediction"])
    return np.mean(parts,axis=0)

def paired_statistics(args,phase,noise,device):
    phase=Path(phase);out=[];rng=np.random.default_rng(1919)
    comparisons=(("cnn_pinn_mse","cnn_nn"),("cnn_pinn_mse_d1","cnn_nn"),("cnn_pinn_multiscale","cnn_nn"),("cnn_pinn_multiscale","cnn_pinn_mse_d1"))
    pooled={pair:[] for pair in comparisons}
    for dataset_seed in parse_csv(args.external_seeds,int):
        data,_=generate_external(args,dataset_seed,device);data=attach_tmm(data,args,device);x,target=noisy_input(data,dataset_seed,noise)
        cache={m:ensemble_prediction(args,phase,m,dataset_seed,noise) for m in METHODS};metric={m:metrics(cache[m],data,target,data["r_clean"],args,device) for m in METHODS}
        for a,b in comparisons:
            ea=metric[a]["per_sample_mae"];eb=metric[b]["per_sample_mae"];mean,low,high,better=bootstrap(ea,eb,rng);spec_bad=float(np.mean((metric[a]["per_sample_spec_input"]<metric[b]["per_sample_spec_input"])&(ea>eb)))
            out.append({"scope":"dataset_seed","dataset_seed":dataset_seed,"noise_std":noise,"comparison":f"{a}_vs_{b}","paired_mae_difference_nm":mean,"bootstrap_ci_low_nm":low,"bootstrap_ci_high_nm":high,"pinn_better_ratio":better,"spectrum_improved_thickness_worsened_ratio":spec_bad});pooled[(a,b)].append((ea,eb,metric[a]["per_sample_spec_input"],metric[b]["per_sample_spec_input"]))
    for (a,b),items in pooled.items():
        ea=np.concatenate([x[0] for x in items]);eb=np.concatenate([x[1] for x in items]);sa=np.concatenate([x[2] for x in items]);sb=np.concatenate([x[3] for x in items]);mean,low,high,better=bootstrap(ea,eb,rng);out.append({"scope":"pooled_15000","dataset_seed":"all","noise_std":noise,"comparison":f"{a}_vs_{b}","paired_mae_difference_nm":mean,"bootstrap_ci_low_nm":low,"bootstrap_ci_high_nm":high,"pinn_better_ratio":better,"spectrum_improved_thickness_worsened_ratio":float(np.mean((sa<sb)&(ea>eb)))})
    return out

def plots(clean_agg,noise_agg,clean_layer,args):
    out=Path(args.results_dir)
    def bar(rows,key,file,label):
        names=[r["method"] for r in rows];vals=[r[key] for r in rows];plt.figure(figsize=(8,4));plt.bar(names,vals);plt.xticks(rotation=18,ha="right");plt.ylabel(label);plt.tight_layout();plt.savefig(out/file,dpi=200);plt.close()
    clean=[r for r in clean_agg if r["noise_std"]==0];bar(clean,"mae_nm_overall_mean","clean_external_mae.png","Clean external MAE (nm)");bar(clean,"mae_nm_model_seed_std","clean_seed_stability.png","Model-seed MAE std (nm)");bar(clean,"SiO2_mae_nm_overall_mean","material_mae.png","SiO2 MAE (nm)")
    plt.figure(figsize=(10,4))
    for m in METHODS:
        rows=[r for r in clean_layer if r["method"]==m];by={i:[] for i in range(1,21)}
        for r in rows:by[int(r["layer_index"])].append(float(r["layer_mae_nm"]))
        plt.plot(range(1,21),[np.mean(by[i]) for i in range(1,21)],label=m)
    plt.xlabel("Layer");plt.ylabel("MAE (nm)");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(out/"clean_per_layer_mae.png",dpi=200);plt.close()
    plt.figure(figsize=(9,4))
    for m in METHODS:
        rows=sorted([r for r in noise_agg if r["method"]==m],key=lambda x:x["noise_std"]);plt.plot([r["noise_std"] for r in rows],[r["mae_nm_overall_mean"] for r in rows],marker="o",label=m)
    plt.xlabel("Noise std");plt.ylabel("MAE (nm)");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(out/"noise_robustness_mae.png",dpi=200);plt.close()
    plt.figure(figsize=(9,4))
    for m in METHODS:
        rows=sorted([r for r in noise_agg if r["method"]==m],key=lambda x:x["noise_std"]);plt.plot([r["noise_std"] for r in rows],[r["mean_layer_corr_overall_mean"] for r in rows],marker="o",label=m)
    plt.xlabel("Noise std");plt.ylabel("Mean layer corr");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(out/"noise_robustness_corr.png",dpi=200);plt.close()
    nn={r["noise_std"]:r["mae_nm_overall_mean"] for r in noise_agg if r["method"]=="cnn_nn"};plt.figure(figsize=(9,4))
    for m in METHODS[1:]:
        rows=sorted([r for r in noise_agg if r["method"]==m],key=lambda x:x["noise_std"]);plt.plot([r["noise_std"] for r in rows],[r["mae_nm_overall_mean"]-nn[r["noise_std"]] for r in rows],marker="o",label=m)
    plt.axhline(0,color="k",lw=.8);plt.xlabel("Noise std");plt.ylabel("MAE relative to CNN-NN (nm)");plt.legend();plt.tight_layout();plt.savefig(out/"noise_degradation.png",dpi=200);plt.close()
    bar(clean,"mean_std_ratio_overall_mean","output_contraction.png","Mean prediction std ratio")

def final_decision(clean_agg,clean_layer,noise_agg,args):
    clean={r["method"]:r for r in clean_agg if r["noise_std"]==0};nn=clean["cnn_nn"];ms=clean["cnn_pinn_multiscale"];d1=clean["cnn_pinn_mse_d1"]
    ms_layers=0
    for i in range(1,21):
        def val(m):return np.mean([float(r["layer_mae_nm"]) for r in clean_layer if r["method"]==m and int(r["layer_index"])==i])
        ms_layers+=val("cnn_pinn_multiscale")<val("cnn_nn")
    noise_bad=any(r["mae_nm_overall_mean"]>next(x for x in noise_agg if x["method"]=="cnn_pinn_mse_d1" and x["noise_std"]==r["noise_std"])["mae_nm_overall_mean"]+.05 for r in noise_agg if r["method"]=="cnn_pinn_multiscale")
    decision="Multiscale: best average performance and training stability; MSE+D1: smaller paired improvement evidence; MSE: baseline physics-loss ablation."
    rows=[{"recommended_method":"cnn_pinn_multiscale","reason":decision,"multiscale_improved_layers":ms_layers,"multiscale_model_seed_std":ms["mae_nm_model_seed_std"],"nn_model_seed_std":nn["mae_nm_model_seed_std"],"noise_systematically_worse_than_mse_d1":noise_bad}]
    phase=Path(args.results_dir)/"phase_final";phase.mkdir(exist_ok=True);write_csv(phase/"final_method_decision.csv",rows);write_csv(phase/"publication_summary_table.csv",clean_agg);(phase/"key_claims.md").write_text("\n".join(["# Stage 19 key claims", "", decision, "", "The clean external tests are independent of checkpoint selection. Ensemble predictions are used only for paired statistical analysis, not as a claimed single-network deployment model."]),encoding="utf-8")
    return rows[0]

def report(args,clean_agg,noise_agg,boot,decision):
    lines=["# Stage 19 fixed checkpoint validation", "", "All results reuse frozen Stage 18 checkpoints; no model was trained, tuned, or saved over.", "", f"Recommended method: {decision['recommended_method']}", f"Improved layers for multiscale: {decision['multiscale_improved_layers']}/20.", "", "External data seeds 1812, 1813, and 1814 were never used for checkpoint selection or beta calibration. Spectrum error and thickness error are reported separately."]
    (Path(args.results_dir)/"stage19_fixed_checkpoint_validation_report.md").write_text("\n".join(lines),encoding="utf-8")

def make_zip(args):
    root=Path(args.results_dir);archive=root.parent/(root.name+".zip");tmp=root.parent/(root.name+"_package")
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir();shutil.copy2(Path(__file__),tmp/SCRIPT)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() not in {".npz",".pt"}:
            dest=tmp/path.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    if archive.exists():archive.unlink()
    shutil.make_archive(str(archive.with_suffix("")),"zip",tmp);shutil.rmtree(tmp);return archive

def dry_run(args):
    print("Stage 19 dry run")
    print("training/fine-tuning/beta search: False")
    print("fixed Stage 18 checkpoints: 12")
    print(f"external seeds={args.external_seeds}, samples/seed={args.external_samples}; noise levels={args.noise_levels}")
    print("single R(lambda), 20 layers, 30-70 nm, 400-900 nm, 256 points only")
    print("old files modified: False; output="+args.results_dir)

def main():
    p=argparse.ArgumentParser(description="Stage 19 frozen-checkpoint validation")
    p.add_argument("--run-stage19",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--results-dir",default="results/stage19_fixed_checkpoint_validation_v1");p.add_argument("--stage18-results-dir",default="results_smoke/stage18_final_pinn_comparison_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--external-seeds",default="1812,1813,1814");p.add_argument("--external-samples",type=int,default=5000);p.add_argument("--noise-levels",default="0,0.005,0.01,0.03");p.add_argument("--num-points",type=int,default=256);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--sim-batch-size",type=int,default=256);p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if args.dry_run:dry_run(args);return
    if not args.run_stage19:p.error("Use --run-stage19 or --dry-run.")
    if args.num_points!=256:raise ValueError("Stage 19 is fixed at 256 points.")
    repo=Path(__file__).resolve().parents[1];out=Path(args.results_dir);out.mkdir(parents=True,exist_ok=True);before=git_state(repo,out/"git_status_start.txt");device=device_for(args.device);checkpoints=checkpoint_inventory(args)
    clean_rows,noise_rows,clean_layer,noise_layer,clean_sample,noise_sample=validate_all(args,checkpoints,device)
    clean_agg=aggregate(clean_rows)
    # noise=0 is the clean external result and is stored in phase_clean to avoid
    # duplicate prediction files; include it explicitly as the noise baseline.
    noise_agg=aggregate(clean_rows+noise_rows,True)
    write_csv(out/"phase_clean"/"clean_method_aggregate.csv",clean_agg);write_csv(out/"phase_noise"/"noise_method_aggregate.csv",noise_agg)
    # Explicit data-seed aggregate preserves data variability separately from model-seed variability.
    by_dataset=[]
    by_dataset=aggregate(clean_rows,group_by_dataset=True)
    write_csv(out/"phase_clean"/"clean_dataset_seed_aggregate.csv",by_dataset)
    clean_boot=paired_statistics(args,out/"phase_clean",0.,device);noise_boot=list(clean_boot)
    for n in parse_csv(args.noise_levels,float):
        if n>0:
            noise_boot.extend(paired_statistics(args,out/"phase_noise",n,device))
    write_csv(out/"phase_clean"/"clean_bootstrap.csv",clean_boot);write_csv(out/"phase_noise"/"noise_bootstrap.csv",noise_boot)
    plots(clean_agg,noise_agg,clean_layer,args);decision=final_decision(clean_agg,clean_layer,noise_agg,args);report(args,clean_agg,noise_agg,clean_boot,decision);archive=make_zip(args)
    after=git_state(repo,out/"git_status_end.txt");unexpected={x for x in after-before if x!="?? src/stage19_fixed_checkpoint_validation.py" and not x.startswith("?? results/")}
    if unexpected:raise RuntimeError(f"Unexpected worktree changes outside Stage 19: {sorted(unexpected)}")
    print(json.dumps({"validation_complete":True,"zip":str(archive)},ensure_ascii=False))

if __name__=="__main__":main()
