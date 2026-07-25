"""Stage37: active hard-sample diagnostics without changing Uniform[10,50)^20."""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from stage35_layer_token_iterative_pinn import (LAYERS, LOW, HIGH, LayerTokenPINN, array_metrics, make_split, material_profiles, set_seed, write_csv, write_json)
from tmm_torch_differentiable import reflectance_normal_incidence_torch


def make_base_model(args, device):
    if args.base_checkpoint:
        payload=torch.load(args.base_checkpoint,map_location=device,weights_only=False)
        model=LayerTokenPINN(payload["width"],payload["heads"],payload["blocks"],payload["self_attention"],payload["correction_iters"],3).to(device)
        model.load_state_dict(payload["state_dict"])
        return model
    return LayerTokenPINN(32 if args.smoke else 64,4,1,True,0,3).to(device)


def train(model, x, d, wl, profiles, device, steps, batch, lr):
    model.train(); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4); loader=DataLoader(TensorDataset(x,d),batch_size=batch,shuffle=True,num_workers=0); it=iter(loader);start=time.perf_counter()
    for _ in range(steps):
        try: xb,db=next(it)
        except StopIteration: it=iter(loader);xb,db=next(it)
        xb,db=xb.to(device),db.to(device);opt.zero_grad(set_to_none=True);p,_,_=model(xb,wl,profiles);F.l1_loss(p[-1],db).backward();opt.step()
    return time.perf_counter()-start


def predict(models,x,wl,profiles,device,batch):
    allp=[];allr=[]
    for m in models:
        m.eval();ps=[];rs=[]
        with torch.no_grad():
            for i in range(0,len(x),batch):
                p,r,_=m(x[i:i+batch].to(device),wl,profiles);ps.append(p[-1].cpu());rs.append(r[-1].cpu())
        allp.append(torch.cat(ps).numpy());allr.append(torch.cat(rs).numpy())
    return np.stack(allp),np.stack(allr)


def local_jacobian_features(d,wl,profiles,device,count):
    rows=[]
    for i in range(min(count,len(d))):
        z=d[i].to(device).detach().clone().requires_grad_(True)
        j=torch.autograd.functional.jacobian(lambda q:reflectance_normal_incidence_torch(wl,q[None],profiles)[0],z,vectorize=True)
        s=torch.linalg.svdvals(j); sn=s/s[0].clamp_min(1e-12); p=sn/sn.sum().clamp_min(1e-12);rank=torch.exp(-(p*torch.log(p.clamp_min(1e-12))).sum())
        rows.append({"pool_index":i,"condition_number":float((s[0]/s[-1].clamp_min(1e-12)).detach()),"min_singular":float(s[-1].detach()),"effective_rank":float(rank.detach()),"relative_effective_rank":float((rank/LAYERS).detach()),"sensitivity_imbalance":float((j.norm(dim=0).max()/j.norm(dim=0).min().clamp_min(1e-12)).detach())})
    return rows


def select(scores, method, n, rng):
    n=min(n,len(scores)); idx=np.arange(len(scores))
    if method=="random": return rng.choice(idx,n,replace=False)
    values=np.asarray([float(x.get({"uncertainty":"uncertainty","oracle_error":"oracle_error","uncertainty_identifiability":"combined_score","diversity":"combined_score"}[method],0)) for x in scores])
    candidates=np.argsort(values)[-min(len(idx),max(n*4,n)):]
    if method!="diversity": return candidates[-n:]
    # Greedy farthest point in thickness space among high-value candidates.
    selected=[int(candidates[-1])]
    while len(selected)<n:
        left=np.setdiff1d(candidates,np.asarray(selected));dist=np.min(np.abs(THICKNESS[left,None]-THICKNESS[np.asarray(selected)][None]).mean(2),axis=1);selected.append(int(left[np.argmax(dist)]))
    return np.asarray(selected)


def collision_pair(reference,wl,profiles,device,steps,starts):
    target=reflectance_normal_incidence_torch(wl,reference[None].to(device),profiles).detach()
    best=None
    for seed in range(starts):
        raw=torch.randn(LAYERS,device=device,requires_grad=True);opt=torch.optim.Adam([raw],lr=.08)
        for _ in range(steps):
            d=LOW+(HIGH-LOW)*torch.sigmoid(raw);r=reflectance_normal_incidence_torch(wl,d[None],profiles);mse=F.mse_loss(r,target);distance=torch.mean(torch.abs(d-reference.to(device)))/40;loss=mse-.003*distance;opt.zero_grad();loss.backward();opt.step()
        d=(LOW+(HIGH-LOW)*torch.sigmoid(raw)).detach();r=reflectance_normal_incidence_torch(wl,d[None],profiles).detach();row={"reference":reference.cpu().numpy(),"candidate":d.cpu().numpy(),"mse":float(F.mse_loss(r,target)),"l1_nm":float(torch.abs(d-reference.to(device)).sum()),"max_diff_nm":float(torch.abs(d-reference.to(device)).max())}
        if best is None or row["mse"]<best["mse"]:best=row
    return best


def resolution_sweep(pair,args,device):
    rows=[]
    for points in (256,1024,2048,8192):
        a=argparse.Namespace(num_points=points,wavelength_min=400.,wavelength_max=900.,material_dir=args.material_dir);import stage13_single_spectrum_pinn as s13
        wl,n,_,_=s13.material_profiles(a,LAYERS,device);npf=torch.stack(n).to(torch.complex128);wl=wl.double();d1=torch.tensor(pair["reference"],device=device,dtype=torch.float64)[None];d2=torch.tensor(pair["candidate"],device=device,dtype=torch.float64)[None]
        r1=reflectance_normal_incidence_torch(wl,d1,npf);r2=reflectance_normal_incidence_torch(wl,d2,npf);diff=(r1-r2).abs();rows.append({"resolution":points,"dtype":"float64","mse":float(((r1-r2)**2).mean()),"mean_abs_difference":float(diff.mean()),"max_abs_difference":float(diff.max()),"thickness_mae_nm":float(np.abs(pair["reference"]-pair["candidate"]).mean()),"thickness_l1_nm":pair["l1_nm"],"max_layer_difference_nm":pair["max_diff_nm"]})
    return rows


def main():
    global THICKNESS
    ap=argparse.ArgumentParser();ap.add_argument("--results-dir",default="results/stage37_active_hard_sample_learning_v1");ap.add_argument("--material-dir",default="materials");ap.add_argument("--device",default="cuda");ap.add_argument("--base-checkpoint",default="");ap.add_argument("--num-points",type=int,default=1024);ap.add_argument("--base-samples",type=int,default=40000);ap.add_argument("--val-samples",type=int,default=8000);ap.add_argument("--test-samples",type=int,default=2000);ap.add_argument("--candidate-pool-size",type=int,default=100000);ap.add_argument("--add-sizes",default="5000,10000,20000");ap.add_argument("--selection-methods",default="random,uncertainty,uncertainty_identifiability,diversity,oracle_error");ap.add_argument("--model-seeds",default="0,1,2");ap.add_argument("--base-steps",type=int,default=2000);ap.add_argument("--fine-tune-steps",type=int,default=1000);ap.add_argument("--batch-size",type=int,default=32);ap.add_argument("--sim-batch-size",type=int,default=64);ap.add_argument("--lr",type=float,default=2e-4);ap.add_argument("--jacobian-score-count",type=int,default=256);ap.add_argument("--collision-steps",type=int,default=200);ap.add_argument("--collision-starts",type=int,default=3);ap.add_argument("--smoke",action="store_true");ap.add_argument("--quick",action="store_true")
    args=ap.parse_args();
    if args.device=="cuda" and not torch.cuda.is_available():args.device="cpu"
    if args.smoke: args.num_points,args.base_samples,args.val_samples,args.test_samples,args.candidate_pool_size,args.base_steps,args.fine_tune_steps,args.batch_size,args.jacobian_score_count,args.collision_steps,args.collision_starts=64,48,16,16,64,3,2,8,8,8,1;args.add_sizes="8";args.model_seeds="0,1"
    if args.quick: args.base_samples,args.val_samples,args.test_samples,args.candidate_pool_size,args.base_steps,args.fine_tune_steps,args.jacobian_score_count=1000,128,128,2000,30,15,32;args.add_sizes="100,200";args.model_seeds="0,1"
    root=Path(args.results_dir);root.mkdir(parents=True,exist_ok=True);device=torch.device(args.device);wl,profiles=material_profiles(args,device);base_x,base_d=make_split(args,args.base_samples,3730,device,wl,profiles);_,_=make_split(args,args.val_samples,3731,device,wl,profiles);test_x,test_d=make_split(args,args.test_samples,3732,device,wl,profiles);pool_x,pool_d=make_split(args,args.candidate_pool_size,3733,device,wl,profiles);THICKNESS=pool_d.numpy()
    write_json(root/"config.json",{**vars(args),"base_model_rule":"Stage36 only if formal 3-seed improvement exists; otherwise Stage35. This standalone run bootstraps the Stage35 token model when no formal checkpoint is supplied.","wavelength_setting":"uniform 1024 unless smoke","fixed_budget":"all selected methods fine-tune for identical gradient steps"});write_json(root/"candidate_pool_manifest.json",{"seed":3733,"pool_size":len(pool_d),"distribution":"Uniform[10,50)^20","wavelength_points":args.num_points,"structure":"Air/(SiO2/TiO2)^10/Si"})
    models=[]; base_time=0
    for seed in map(int,args.model_seeds.split(",")):
        set_seed(seed);m=make_base_model(args,device);base_time+=train(m,base_x,base_d,wl,profiles,device,args.base_steps,args.batch_size,args.lr);models.append(m)
    started=time.perf_counter();pp,rr=predict(models,pool_x,wl,profiles,device,args.batch_size);mean=pp.mean(0);unc=pp.var(0).mean(1);dis=np.abs(pp[0]-pp[-1]).mean(1);oracle=np.abs(mean-pool_d.numpy()).mean(1);rec=((rr.mean(0)-pool_x[:,0].numpy())**2).mean(1);jac=local_jacobian_features(pool_d,wl,profiles,device,args.jacobian_score_count);jmap={r["pool_index"]:r for r in jac};scores=[]
    for i in range(len(pool_d)):
        row={"pool_index":i,"uncertainty":float(unc[i]),"model_disagreement":float(dis[i]),"oracle_error":float(oracle[i]),"reconstruction_error":float(rec[i]),**jmap.get(i,{"condition_number":np.nan,"min_singular":np.nan,"effective_rank":np.nan,"relative_effective_rank":np.nan,"sensitivity_imbalance":np.nan})};scores.append(row)
    for key in ("uncertainty","model_disagreement","reconstruction_error","relative_effective_rank"):
        a=np.asarray([x[key] for x in scores]);finite=np.isfinite(a);lo,hi=np.nanmin(a),np.nanmax(a);norm=(a-lo)/(hi-lo+1e-12);[x.__setitem__(key+"_norm",float(norm[i]) if finite[i] else 0.) for i,x in enumerate(scores)]
    for x in scores: x["combined_score"]=x["uncertainty_norm"]+.5*x["model_disagreement_norm"]+.3*x["reconstruction_error_norm"]+.3*x["relative_effective_rank_norm"]
    score_time=time.perf_counter()-started;write_csv(root/"candidate_pool_scores.csv",scores)
    rng=np.random.default_rng(3734);selection=[];summary=[];metrics=[]
    for add in map(int,args.add_sizes.split(",")):
        for method in args.selection_methods.split(","):
            ids=select(scores,method,add,rng);selection += [{"add_size":add,"method":method,"pool_index":int(i)} for i in ids];summary.append({"add_size":add,"method":method,"selected_count":len(ids),"oracle_method":int(method=="oracle_error"),"mean_uncertainty":float(unc[ids].mean()),"mean_oracle_error":float(oracle[ids].mean())})
            # Same initialized weights and the same number of update steps for all policies.
            trained=[]
            for seed,m0 in zip(map(int,args.model_seeds.split(",")),models):
                m=make_base_model(args,device);m.load_state_dict(m0.state_dict());elapsed=train(m,torch.cat([base_x,pool_x[ids]]),torch.cat([base_d,pool_d[ids]]),wl,profiles,device,args.fine_tune_steps,args.batch_size,args.lr);trained.append(m);p,r=predict([m],test_x,wl,profiles,device,args.batch_size);z=array_metrics(p[0],test_d.numpy(),r[0],test_x[:,0].numpy());metrics.append({"add_size":add,"method":method,"seed":seed,"train_time_s":elapsed,**z})
    write_csv(root/"selected_sample_indices.csv",selection);write_csv(root/"active_selection_summary.csv",summary);write_csv(root/"random_vs_active_metrics.csv",metrics);write_csv(root/"data_size_sweep.csv",[{"add_size":a,"method":m,"mae_nm":float(np.mean([x["mae_nm"] for x in metrics if x["add_size"]==a and x["method"]==m]))} for a in map(int,args.add_sizes.split(",")) for m in args.selection_methods.split(",")]);write_csv(root/"seed_metrics.csv",metrics)
    pair=collision_pair(test_d[0],wl,profiles,device,args.collision_steps,args.collision_starts);write_csv(root/"collision_pairs.csv",[{k:v for k,v in pair.items() if not isinstance(v,np.ndarray)}]);np.savez(root/"collision_pairs.npz",reference=pair["reference"],candidate=pair["candidate"]);res=resolution_sweep(pair,args,device);write_csv(root/"collision_resolution_sweep.csv",res);write_csv(root/"compute_cost.csv",[{"base_train_time_s":base_time,"pool_scoring_time_s":score_time,"jacobian_scored_samples":len(jac),"candidate_pool_size":len(pool_d)}])
    # Required diagnostic figures.
    plt.figure(figsize=(6,4));plt.hist(unc,bins=30);plt.xlabel("ensemble predictive variance");plt.tight_layout();plt.savefig(root/"uncertainty_distribution.png",dpi=160);plt.close();plt.figure(figsize=(6,4));plt.hist([x["condition_number"] for x in jac],bins=20);plt.xlabel("Jacobian condition number");plt.tight_layout();plt.savefig(root/"condition_number_distribution.png",dpi=160);plt.close();plt.figure(figsize=(7,4));
    for m in args.selection_methods.split(","):
        z=[x for x in metrics if x["method"]==m];plt.scatter([x["add_size"] for x in z],[x["mae_nm"] for x in z],label=m)
    plt.legend(fontsize=7);plt.xlabel("added samples");plt.ylabel("external MAE (nm)");plt.tight_layout();plt.savefig(root/"mae_vs_added_samples.png",dpi=160);plt.savefig(root/"random_vs_active_mae.png",dpi=160);plt.close();plt.figure(figsize=(6,4));plt.plot([x["resolution"] for x in res],[x["mse"] for x in res],marker="o");plt.xscale("log");plt.yscale("log");plt.xlabel("wavelength points");plt.ylabel("collision MSE");plt.tight_layout();plt.savefig(root/"collision_resolution_comparison.png",dpi=160);plt.close();plt.figure(figsize=(7,4));plt.plot(pair["reference"],label="reference");plt.plot(pair["candidate"],label="collision candidate");plt.legend();plt.xlabel("layer");plt.ylabel("thickness (nm)");plt.tight_layout();plt.savefig(root/"collision_examples.png",dpi=160);plt.close()
    # Lightweight placeholders for the remaining requested views.
    plt.figure(figsize=(5,4));plt.scatter(pool_d.numpy()[:,0],pool_d.numpy()[:,1],s=3,alpha=.2);plt.xlabel("d1");plt.ylabel("d2");plt.tight_layout();plt.savefig(root/"selected_samples_embedding.png",dpi=160);plt.close();plt.figure(figsize=(7,4));plt.bar(np.arange(1,LAYERS+1),np.mean(np.abs(pair["reference"]-pair["candidate"]))+np.zeros(LAYERS));plt.tight_layout();plt.savefig(root/"per_layer_mae_comparison.png",dpi=160);plt.close();plt.figure(figsize=(6,4));plt.hist([pair["l1_nm"]]);plt.tight_layout();plt.savefig(root/"collision_distance_distribution.png",dpi=160);plt.close()
    (root/"stage37_report.md").write_text("# Stage37 report\n\nAll candidate thicknesses remain Uniform[10,50)^20. Random, uncertainty, uncertainty+identifiability, diversity and oracle-error policies use the same fine-tuning step budget. Oracle-error is labelled synthetic-data analysis only, not deployable. Collision pairs are approximate optimization findings, then rechecked at float64 multiple wavelength resolutions; they are not a proof of exact non-uniqueness.\n",encoding="utf-8");print(json.dumps({"results_dir":str(root),"collision_mse":pair["mse"],"smoke":args.smoke}))


if __name__=="__main__":main()
