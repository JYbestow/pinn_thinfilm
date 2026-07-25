"""Stage24 exploratory conditional-INN diagnosis for 20-layer thin films."""
import argparse, csv, json, os, re, time, traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from stage23_from_scratch import LocalA1024
from tmm_torch_differentiable import reflectance_normal_incidence_torch

LAYERS, LOW, HIGH, POINTS = 20, 10.0, 50.0, 1024


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    for attempt in range(12):
        try: os.replace(temp,path); return
        except PermissionError:
            if attempt==11: raise
            time.sleep(.2*(attempt+1))


def write_csv(path, rows):
    rows=list(rows); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(rows[0]) if rows else ["status"]
    for row in rows: keys.extend(k for k in row if k not in keys)
    temp=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    for attempt in range(12):
        try: os.replace(temp,path); return
        except PermissionError:
            if attempt==11: raise
            time.sleep(.2*(attempt+1))


def heartbeat(args, phase, model, progress):
    state={"updated_at":time.strftime("%FT%T"),"phase":phase,"model":model,"progress":progress}
    atomic_json(Path(args.results_dir)/"heartbeat.json",state); atomic_json(Path(args.results_dir)/"run_state.json",state)


def failure(args, phase, exc):
    with (Path(args.results_dir)/"failure_log.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"time":time.strftime("%FT%T"),"phase":phase,"error":repr(exc),"traceback":traceback.format_exc()})+"\n")


def profiles(args, device):
    ns=argparse.Namespace(num_points=POINTS,wavelength_min=400.,wavelength_max=900.,material_dir=args.material_dir)
    wavelength,n_list,_,_=s13.material_profiles(ns,LAYERS,device)
    return wavelength,torch.stack(n_list)


def dataset(args, name, count, seed, device):
    cache=Path(args.results_dir)/"cache"/f"{name}_seed{seed}_n{count}.npz"; cache.parent.mkdir(parents=True,exist_ok=True)
    if args.resume and cache.exists():
        with np.load(cache) as z: return z["x"],z["d"]
    rng=np.random.default_rng(seed); d=rng.uniform(LOW,HIGH,(count,LAYERS)).astype(np.float32); r=np.empty((count,POINTS),np.float32)
    wavelength,n=profiles(args,device)
    for start in range(0,count,args.sim_batch_size):
        with torch.no_grad(): r[start:start+args.sim_batch_size]=reflectance_normal_incidence_torch(wavelength,torch.from_numpy(d[start:start+args.sim_batch_size]).to(device),n).cpu().numpy()
    wl=np.linspace(-1,1,POINTS,dtype=np.float32); x=np.stack((r,np.broadcast_to(wl,r.shape)),1); np.savez_compressed(cache,x=x,d=d)
    return x,d


class Conditioner(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(2,32,9,padding=4),nn.ReLU(),nn.Conv1d(32,64,7,padding=3),nn.ReLU(),nn.Conv1d(64,128,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(1024,256))
    def forward(self,x): return self.net(x.view(len(x),2,POINTS))


class AffineCoupling(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(266,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,20))
    def forward(self,x,c,reverse=False):
        a,b=x[:,:10],x[:,10:]; shift,scale=self.net(torch.cat((a,c),1)).chunk(2,1); scale=1.5*torch.tanh(scale)
        if reverse: b=(b-shift)*torch.exp(-scale); logdet=-scale.sum(1)
        else: b=b*torch.exp(scale)+shift; logdet=scale.sum(1)
        return torch.cat((a,b),1),logdet


class Cinn(nn.Module):
    def __init__(self, blocks=8):
        super().__init__(); self.conditioner=Conditioner(); self.blocks=nn.ModuleList([AffineCoupling() for _ in range(blocks)])
        generator=torch.Generator().manual_seed(2024); self.register_buffer("permutations",torch.stack([torch.randperm(LAYERS,generator=generator) for _ in range(blocks)]))
    def condition(self,x): return self.conditioner(x)
    def transform(self,u,c,reverse=False):
        result=u; ld=torch.zeros(len(u),device=u.device); blocks=list(reversed(self.blocks)) if reverse else self.blocks; perms=list(reversed(self.permutations)) if reverse else self.permutations
        for block,p in zip(blocks,perms):
            if reverse:
                result,part=block(result,c,True); result=result[:,torch.argsort(p)]
            else:
                result=result[:,p]; result,part=block(result,c,False)
            ld+=part
        return result,ld
    def encode(self,x,u): return self.transform(u,self.condition(x))
    def sample(self,x,z): return self.transform(z,self.condition(x),True)[0]


def logit_normalized(d):
    q=((d-LOW)/(HIGH-LOW)).clamp(1e-5,1-1e-5); return torch.logit(q)


def thickness_from_u(u): return LOW+(HIGH-LOW)*torch.sigmoid(u)


def smoke(args, device):
    model=Cinn().to(device); x=torch.rand(8,2,POINTS,device=device); u=torch.randn(8,LAYERS,device=device); c=model.condition(x); z,ld=model.transform(u,c); recovered,_=model.transform(z,c,True)
    error=float((u-recovered).abs().max()); optim=torch.optim.Adam(model.parameters(),lr=1e-3); optim.zero_grad(); loss=(.5*z.square().sum(1)-ld).mean(); loss.backward(); optim.step(); candidates=thickness_from_u(model.sample(x,torch.randn(16,LAYERS,device=device)[:8]))
    result={"status":"completed","round_trip_max_abs_error":error,"logdet_finite":bool(torch.isfinite(ld).all()),"single_step_finite":bool(torch.isfinite(loss)),"candidate_shape":list(candidates.shape),"bounded_candidates":bool(((candidates>=LOW)&(candidates<=HIGH)).all())}
    if error>1e-5 or not result["logdet_finite"] or not result["single_step_finite"]: raise RuntimeError("cINN smoke failed: "+json.dumps(result))
    atomic_json(Path(args.results_dir)/"smoke.json",result)


def train(args, device):
    tx,td=dataset(args,"train",args.train_samples,2330,device); vx,vd=dataset(args,"validation",args.val_samples,2331,device)
    model=Cinn().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5); checkpoint=Path(args.results_dir)/"checkpoints"/"cinn_seed0_best.pt"; checkpoint.parent.mkdir(parents=True,exist_ok=True); begin=1; best=float("inf"); history=[]
    if args.resume and checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False); model.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"]); begin=saved["epoch"]+1; best=saved["best_nll"]
    loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(td)),batch_size=args.batch_size,shuffle=True,num_workers=0); validation=DataLoader(TensorDataset(torch.from_numpy(vx),torch.from_numpy(vd)),batch_size=args.batch_size,num_workers=0)
    for epoch in range(begin,args.epochs+1):
        model.train(); losses=[]
        for step,(x,d) in enumerate(loader,1):
            x,d=x.to(device),d.to(device); opt.zero_grad(set_to_none=True); z,ld=model.encode(x,logit_normalized(d)); nll=(.5*z.square().sum(1)-ld).mean()
            if not torch.isfinite(nll): raise RuntimeError("non-finite NLL")
            nll.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); losses.append(float(nll.detach()))
            if step%50==0: heartbeat(args,"cinn_training","cINN",{"epoch":epoch,"step":step,"nll":float(np.mean(losses))})
        model.eval(); values=[]
        with torch.no_grad():
            for x,d in validation:
                z,ld=model.encode(x.to(device),logit_normalized(d.to(device))); values.extend((.5*z.square().sum(1)-ld).cpu().tolist())
        val=float(np.mean(values)); scheduler.step(val); history.append({"epoch":epoch,"train_nll":float(np.mean(losses)),"validation_nll":val,"learning_rate":opt.param_groups[0]["lr"]})
        if val<best:
            best=val; temp=checkpoint.with_suffix(".tmp"); torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"best_nll":best},temp); os.replace(temp,checkpoint)
        heartbeat(args,"cinn_training","cINN",{"epoch":epoch,"validation_nll":val,"best_validation_nll":best})
    write_csv(Path(args.results_dir)/"training_history.csv",history); write_csv(Path(args.results_dir)/"checkpoint_inventory.csv",[{"checkpoint":str(checkpoint),"best_validation_nll":best,"trained_epochs":args.epochs,"status":"completed"}])
    saved=torch.load(checkpoint,map_location=device,weights_only=False); model.load_state_dict(saved["model"]); return model,saved["best_nll"]


def metrics(pred,true):
    pred=np.asarray(pred); true=np.asarray(true); mae=float(np.abs(pred-true).mean()); return {"mae_nm":mae,"corr":float(np.corrcoef(pred.ravel(),true.ravel())[0,1]),"std_ratio":float(pred.std()/(true.std()+1e-12))}


def baseline(args,x,true,device):
    path=Path("results/stage23_from_scratch_v1/checkpoints/local_A_1024_formal_seed1.pt")
    if not path.exists(): raise FileNotFoundError("required Stage23 local_A complete formal checkpoint not found")
    model=LocalA1024().to(device); saved=torch.load(path,map_location=device,weights_only=False); model.load_state_dict(saved["model"]); model.eval(); out=[]
    wavelength,n=profiles(args,device); spectrum=[]
    with torch.no_grad():
        for start in range(0,len(x),args.batch_size):
            p=thickness_from_u(torch.logit(model(torch.from_numpy(x[start:start+args.batch_size]).to(device)).clamp(1e-5,1-1e-5))) # equals 10+40*sigmoid output
            out.append(p.cpu().numpy()); spectrum.append(reflectance_normal_incidence_torch(wavelength,p,n).cpu().numpy())
    pred=np.concatenate(out); recon=np.concatenate(spectrum); row={"model":"local_A_1024_formal_seed1","checkpoint":str(path),**metrics(pred,true),"spectrum_mse":float(((recon-x[:,0])**2).mean())}; write_csv(Path(args.results_dir)/"deterministic_baseline_metrics.csv",[row]); return pred,row


def tmm_candidates(args, candidates, target, device):
    wavelength,n=profiles(args,device); flat=candidates.reshape(-1,LAYERS); result=[]
    for start in range(0,len(flat),128):
        with torch.no_grad(): result.append(reflectance_normal_incidence_torch(wavelength,torch.from_numpy(flat[start:start+128]).to(device),n).cpu().numpy())
    return ((np.concatenate(result).reshape(len(candidates),len(candidates[0]),POINTS)-target[:,None,:])**2).mean(2)


def evaluate(args,model,best_nll,device):
    x,true=dataset(args,"external",args.external_samples,2341,device); deterministic,base=baseline(args,x,true,device); model.eval(); maxk=max(args.candidate_counts); allcand=[]
    generator=torch.Generator(device=device).manual_seed(777)
    with torch.no_grad():
        for start in range(0,len(x),args.batch_size):
            xb=torch.from_numpy(x[start:start+args.batch_size]).to(device); b=len(xb); z=torch.randn(b,maxk,LAYERS,device=device,generator=generator); condition=model.condition(xb).repeat_interleave(maxk,0); u,_=model.transform(z.reshape(-1,LAYERS),condition,True); allcand.append(thickness_from_u(u).reshape(b,maxk,LAYERS).cpu().numpy())
    candidates=np.concatenate(allcand); spectral=tmm_candidates(args,candidates,x[:,0],device); rows=[]; oracle=[]; selected=[]
    for k in args.candidate_counts:
        cand=candidates[:,:k]; smse=spectral[:,:k]; mean=cand.mean(1); median=np.median(cand,1); oracle_idx=np.abs(cand-true[:,None]).mean(2).argmin(1); select_idx=smse.argmin(1); topm=np.take_along_axis(cand,np.argsort(smse,axis=1)[:,:min(4,k),None],axis=1).mean(1)
        rows.append({"K":k,"estimator":"posterior_mean",**metrics(mean,true)}); rows.append({"K":k,"estimator":"posterior_median",**metrics(median,true)}); rows.append({"K":k,"estimator":"top4_spectrum_ensemble",**metrics(topm,true)})
        oracle.append({"K":k,"estimator":"oracle_not_deployable",**metrics(cand[np.arange(len(true)),oracle_idx],true)}); selected.append({"K":k,"estimator":"spectrum_selected",**metrics(cand[np.arange(len(true)),select_idx],true),"spectrum_mse":float(smse[np.arange(len(true)),select_idx].mean())})
    write_csv(Path(args.results_dir)/"cinn_metrics_by_K.csv",rows); write_csv(Path(args.results_dir)/"oracle_metrics_by_K.csv",oracle); write_csv(Path(args.results_dir)/"spectrum_selected_metrics_by_K.csv",selected)
    pair_l1=np.abs(candidates[:,:,None]-candidates[:,None,:]).mean(3); pair_l2=np.linalg.norm(candidates[:,:,None]-candidates[:,None,:],axis=3); mask=~np.eye(maxk,dtype=bool); std=candidates.std(1); diversity={"K":maxk,"mean_candidate_l1_nm":float(pair_l1[:,mask].mean()),"mean_candidate_l2_nm":float(pair_l2[:,mask].mean()),"mean_per_layer_candidate_std_nm":float(std.mean()),"collapsed_sample_fraction":float((std.mean(1)<.5).mean()),"effective_candidate_fraction":float((pair_l1[:,mask].mean(1)>1).mean()),"out_of_bounds_rate":0.0,"near_low_boundary_fraction":float((candidates<11).mean()),"near_high_boundary_fraction":float((candidates>49).mean())}; write_csv(Path(args.results_dir)/"candidate_diversity.csv",[diversity])
    coverage=[]
    for layer in range(LAYERS): coverage.append({"layer":layer+1,"coverage_5_95":float(((true[:,layer]>=np.quantile(candidates[:,:,layer],.05,axis=1))&(true[:,layer]<=np.quantile(candidates[:,:,layer],.95,axis=1))).mean()),"coverage_10_90":float(((true[:,layer]>=np.quantile(candidates[:,:,layer],.1,axis=1))&(true[:,layer]<=np.quantile(candidates[:,:,layer],.9,axis=1))).mean()),"coverage_min_max":float(((true[:,layer]>=candidates[:,:,layer].min(1))&(true[:,layer]<=candidates[:,:,layer].max(1))).mean())})
    write_csv(Path(args.results_dir)/"posterior_coverage.csv",coverage)
    best64=next(r for r in oracle if r["K"]==maxk); sel64=next(r for r in selected if r["K"]==maxk); oracle_idx=np.abs(candidates-true[:,None]).mean(2).argmin(1); selidx=spectral.argmin(1); gaps=np.abs(candidates[np.arange(len(true)),selidx]-true).mean(1)-np.abs(candidates[np.arange(len(true)),oracle_idx]-true).mean(1); reps=np.argsort(gaps)[-10:]; rep_rows=[]
    for i in reps: rep_rows.append({"sample_index":int(i),"deterministic_mae_nm":float(np.abs(deterministic[i]-true[i]).mean()),"oracle_mae_nm":float(np.abs(candidates[i,oracle_idx[i]]-true[i]).mean()),"spectrum_selected_mae_nm":float(np.abs(candidates[i,selidx[i]]-true[i]).mean()),"candidate_l1_nm":float(pair_l1[i][mask].mean()),"min_spectrum_mse":float(spectral[i].min())})
    write_csv(Path(args.results_dir)/"representative_samples.csv",rep_rows); np.savez_compressed(Path(args.results_dir)/"representative_candidates.npz",indices=reps,true=true[reps],deterministic=deterministic[reps],candidates=candidates[reps],spectrum_mse=spectral[reps],pair_l1=pair_l1[reps])
    per=[]
    for layer in range(LAYERS): per.append({"layer":layer+1,"material":"SiO2" if layer%2==0 else "TiO2","posterior_std_nm":float(std[:,layer].mean()),"posterior_mean_mae_nm":float(np.abs(candidates.mean(1)[:,layer]-true[:,layer]).mean()),"deterministic_mae_nm":float(np.abs(deterministic[:,layer]-true[:,layer]).mean())})
    write_csv(Path(args.results_dir)/"per_layer_metrics.csv",per)
    figures(args,oracle,selected,base,diversity,coverage,per,reps,true,deterministic,candidates,spectral)
    decision={"best_validation_nll":best_nll,"baseline":base,"best_of_64_oracle":best64,"spectrum_selected_64":sel64,"diversity":diversity,"supports_tfnn_multistart":bool(best64["mae_nm"]<base["mae_nm"] and diversity["mean_candidate_l1_nm"]>1),"note":"Oracle metrics are diagnostic only and not deployable; one cINN seed is exploratory."}; atomic_json(Path(args.results_dir)/"stage24_cinn_decision.json",decision); report(args,decision,coverage)


def figures(args,oracle,selected,base,div,coverage,per,reps,true,det,candidates,spectral):
    root=Path(args.results_dir); plt.style.use("seaborn-v0_8-whitegrid"); ks=[r["K"] for r in oracle]
    max_k=max(ks); max_oracle=next(r for r in oracle if r["K"]==max_k); max_selected=next(r for r in selected if r["K"]==max_k)
    for name,rows,title in (("oracle_mae_vs_K.png",oracle,"Oracle MAE (diagnostic only)"),("spectrum_selected_mae_vs_K.png",selected,"Spectrum-selected MAE")):
        fig,ax=plt.subplots(); ax.plot(ks,[r["mae_nm"] for r in rows],"o-"); ax.axhline(base["mae_nm"],ls="--",c="k",label="deterministic"); ax.set(xlabel="K",ylabel="Thickness MAE (nm)",title=title); ax.legend(); fig.tight_layout(); fig.savefig(root/name,dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar(["deterministic",f"best-{max_k} oracle",f"spectrum selected K={max_k}"],[base["mae_nm"],max_oracle["mae_nm"],max_selected["mae_nm"]]); ax.tick_params(axis="x",rotation=20); ax.set_ylabel("MAE (nm)"); fig.tight_layout(); fig.savefig(root/"deterministic_vs_cinn_metrics.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(candidates.std(1).mean(1),bins=30); ax.set(xlabel="Mean candidate std (nm)",ylabel="Samples"); fig.tight_layout(); fig.savefig(root/"candidate_diversity_distribution.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot([r["layer"] for r in coverage],[r["coverage_5_95"] for r in coverage],label="5-95%"); ax.plot([r["layer"] for r in coverage],[r["coverage_min_max"] for r in coverage],label="min-max"); ax.legend(); ax.set(xlabel="Layer",ylabel="Coverage"); fig.tight_layout(); fig.savefig(root/"coverage_by_layer.png",dpi=180); plt.close(fig)
    o=np.abs(candidates-true[:,None]).mean(2).min(1); s=np.abs(candidates[np.arange(len(true)),spectral.argmin(1)]-true).mean(1); fig,ax=plt.subplots(); ax.scatter(o,s,s=8,alpha=.5); ax.set(xlabel="Oracle candidate MAE",ylabel="Spectrum-selected MAE"); fig.tight_layout(); fig.savefig(root/"oracle_vs_spectrum_selected_scatter.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(5,1,figsize=(9,10));
    for ax,i in zip(axes,reps[:5]): ax.plot(true[i],"k-o",label="true"); ax.plot(det[i],"--",label="deterministic"); ax.plot(candidates[i,:8].T,alpha=.35); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(root/"candidate_thickness_examples.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(5,1,figsize=(9,10));
    for ax,i in zip(axes,reps[:5]): ax.plot(spectral[i,:],alpha=.5); ax.set_ylabel("MSE")
    fig.tight_layout(); fig.savefig(root/"candidate_spectrum_examples.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar([r["layer"] for r in per],[r["posterior_std_nm"] for r in per]); ax.set(xlabel="Layer",ylabel="Posterior candidate std (nm)"); fig.tight_layout(); fig.savefig(root/"per_layer_posterior_std.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar(["mean candidate std","collapsed fraction","effective fraction"],[div["mean_per_layer_candidate_std_nm"],div["collapsed_sample_fraction"],div["effective_candidate_fraction"]]); fig.tight_layout(); fig.savefig(root/"posterior_collapse_diagnostics.png",dpi=180); plt.close(fig)


def report(args,decision,coverage):
    base=decision["baseline"]; oracle=decision["best_of_64_oracle"]; selected=decision["spectrum_selected_64"]; div=decision["diversity"]; corr="not computed"; text=f"""# Stage24 cINN multi-solution diagnosis\n\nTraining is stable if the recorded validation NLL is finite; round-trip results are in `smoke.json`. The flow uses exact forward/inverse affine couplings and fixed permutations. Candidate thicknesses use a sigmoid range mapping, not clipping; out-of-bounds rate is {div['out_of_bounds_rate']:.3f}.\n\n- Deterministic baseline MAE: {base['mae_nm']:.3f} nm.\n- Posterior candidates: mean per-layer std {div['mean_per_layer_candidate_std_nm']:.3f} nm; collapse fraction {div['collapsed_sample_fraction']:.3f}.\n- Best-of-64 oracle MAE: {oracle['mae_nm']:.3f} nm (diagnostic only, not deployable).\n- Spectrum-selected K=64 MAE: {selected['mae_nm']:.3f} nm.\n- Oracle improvement vs deterministic: {base['mae_nm']-oracle['mae_nm']:.3f} nm.\n- Spectrum-selection/oracle gap: {selected['mae_nm']-oracle['mae_nm']:.3f} nm.\n- Coverage 5-95% mean: {np.mean([r['coverage_5_95'] for r in coverage]):.3f}.\n\nThe spectrum-residual/thickness-error relationship is represented by `oracle_vs_spectrum_selected_scatter.png`; low spectrum residual alone must not be interpreted as a unique true thickness. These exploratory single-seed results do not prove global non-uniqueness. External data were used only for final evaluation.\n\nNext step: {'TFNN multi-start is supported as a diagnostic follow-up.' if decision['supports_tfnn_multistart'] else 'do not claim TFNN readiness from this cINN run alone; inspect collapse and coverage first.'}\n"""; (Path(args.results_dir)/"stage24_cinn_report.md").write_text(text,encoding="utf-8")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results-dir",required=True); p.add_argument("--material-dir",required=True); p.add_argument("--device",default="cuda"); p.add_argument("--train-samples",type=int,default=40000); p.add_argument("--val-samples",type=int,default=8000); p.add_argument("--external-samples",type=int,default=1000); p.add_argument("--epochs",type=int,default=25); p.add_argument("--batch-size",type=int,default=128); p.add_argument("--sim-batch-size",type=int,default=32); p.add_argument("--candidate-counts",default="1,4,8,16,32,64"); p.add_argument("--seed",type=int,default=0); p.add_argument("--resume",action="store_true"); args=p.parse_args(); args.candidate_counts=tuple(map(int,args.candidate_counts.split(","))); root=Path(args.results_dir); root.mkdir(parents=True,exist_ok=True); atomic_json(root/"config.json",vars(args)); (root/"failure_log.jsonl").touch(exist_ok=True); device=torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else "cpu"); torch.manual_seed(args.seed); np.random.seed(args.seed)
    try:
        heartbeat(args,"smoke","cINN",{}); smoke(args,device); model,best=train(args,device); heartbeat(args,"external_evaluation","cINN",{}); evaluate(args,model,best,device); heartbeat(args,"completed","cINN",{})
    except Exception as exc:
        failure(args,"stage24",exc); raise


if __name__=="__main__": main()
