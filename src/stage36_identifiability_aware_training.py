"""Stage36: Jacobian/SVD-aware auxiliary training under the unchanged task."""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from stage35_layer_token_iterative_pinn import (LAYERS, LOW, HIGH, LayerTokenPINN, array_metrics, count_parameters, make_split, material_profiles, set_seed, spectrum_loss, write_csv, write_json)
from tmm_torch_differentiable import reflectance_normal_incidence_torch


def make_base_model(args, device):
    """Load the validation-selected Stage35 model when supplied; smoke may bootstrap."""
    if args.base_checkpoint:
        payload = torch.load(args.base_checkpoint, map_location=device, weights_only=False)
        model = LayerTokenPINN(payload["width"], payload["heads"], payload["blocks"], payload["self_attention"], payload["correction_iters"], args.delta_max).to(device)
        model.load_state_dict(payload["state_dict"])
        return model
    return LayerTokenPINN(args.width, args.heads, args.attention_blocks, True, 0, args.delta_max).to(device)


def jacobian_svd(thickness, wavelength, profiles):
    """Exact autograd Jacobian for one labelled training sample, J=[P,20]."""
    d = thickness.detach().clone().requires_grad_(True)
    j = torch.autograd.functional.jacobian(lambda z: reflectance_normal_incidence_torch(wavelength, z[None], profiles)[0], d, vectorize=True)
    u, s, vh = torch.linalg.svd(j, full_matrices=False)
    return j.detach(), s.detach(), vh.detach()


def precompute(train_d, wavelength, profiles, count, device):
    count=min(count,len(train_d)); vs=[]; ss=[]; started=time.perf_counter()
    for i in range(count):
        _,s,v=jacobian_svd(train_d[i].to(device),wavelength,profiles);vs.append(v.cpu());ss.append(s.cpu())
    s=torch.stack(ss); v=torch.stack(vs)
    q=torch.quantile(s/s[:, :1].clamp_min(1e-12),torch.tensor([.25,.5,.75]),dim=0).mean(1)
    return v,s,q,time.perf_counter()-started


def lid(pred,true,v,s,tau):
    # Normalized error and normalized per-sample singular values.
    e=(pred-true)/40.0; a=torch.einsum("bij,bj->bi",v,e); sn=s/s[:, :1].clamp_min(1e-12); w=sn/(sn+tau)
    return (w*a.square()).sum(1).mean()


def evaluate(model,x,d,wavelength,profiles,device,batch=32):
    model.eval(); ps=[];ys=[];rs=[];ts=[]
    with torch.no_grad():
        for i in range(0,len(x),batch):
            xb=x[i:i+batch].to(device); db=d[i:i+batch].to(device); p,r,_=model(xb,wavelength,profiles);ps.append(p[-1].cpu());ys.append(db.cpu());rs.append(r[-1].cpu());ts.append(xb[:,0].cpu())
    p,y,r,t=map(lambda z:torch.cat(z).numpy(),(ps,ys,rs,ts));return p,y,r,t


def gradient_cosines(losses, model):
    params=[p for n,p in model.named_parameters() if "head" in n and p.requires_grad]
    gs=[]
    for loss in losses:
        g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True);gs.append(torch.cat([x.flatten() for x in g if x is not None]))
    out=[]
    for name,a,b in (("thickness_vs_spectrum",0,1),("thickness_vs_identifiability",0,2),("spectrum_vs_identifiability",1,2)):
        cos=F.cosine_similarity(gs[a],gs[b],dim=0).item();out.append({"pair":name,"cosine":cos,"conflict":int(cos<0)})
    return out


def train_one(args,gamma,tau,seed,data,train_v,train_s,wavelength,profiles,root,device):
    set_seed(seed); model=make_base_model(args, device)
    tx,td,vx,vd,ex,ed=data
    # Restrict supervised training to examples with exact precomputed training Jacobians.
    tx,td=tx[:len(train_v)],td[:len(train_v)]
    loader=DataLoader(TensorDataset(tx,td,train_v,train_s),batch_size=args.batch_size,shuffle=True,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); best=1e9;state=None; curves=[];align=[]; started=time.perf_counter();peak=0
    for epoch in range(args.epochs):
        model.train(); values=[]
        for ib,(xb,db,v,s) in enumerate(loader):
            xb,db,v,s=xb.to(device),db.to(device),v.to(device),s.to(device);opt.zero_grad(set_to_none=True)
            p,r,_=model(xb,wavelength,profiles); thick=F.l1_loss(p[-1],db);phys=spectrum_loss(r[-1],xb[:,0]); ident=lid(p[-1],db,v,s,tau); loss=thick+args.beta*phys+gamma*ident
            if ib==0: align += [{"epoch":epoch+1,**x} for x in gradient_cosines((thick,phys,ident),model)]
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();values.append(float(loss.detach()))
            if device.type=="cuda": peak=max(peak,torch.cuda.max_memory_allocated(device))
        p,y,r,t=evaluate(model,vx,vd,wavelength,profiles,device,args.eval_batch);mae=array_metrics(p,y,r,t)["mae_nm"];curves.append({"epoch":epoch+1,"gamma":gamma,"tau":tau,"train_loss":float(np.mean(values)),"val_mae_nm":mae})
        if mae<best: best=mae;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); elapsed=time.perf_counter()-started; p,y,r,t=evaluate(model,ex,ed,wavelength,profiles,device,args.eval_batch);m=array_metrics(p,y,r,t)
    m.update({"gamma":gamma,"tau":tau,"seed":seed,"val_mae_nm":best,"params":count_parameters(model),"train_time_s":elapsed,"peak_memory_mb":peak/2**20})
    # Test subspace metrics are diagnostics only; no model selection uses them.
    sub=[]
    for i in range(min(args.subspace_samples,len(ed))):
        _,s,v=jacobian_svd(ed[i].to(device),wavelength,profiles);a=(v.cpu()@torch.from_numpy((p[i]-y[i])/40)).square().numpy();q=max(1,len(a)//4)
        for name,sl in (("top",slice(0,q)),("middle",slice(q,-q)),("bottom",slice(-q,None))):sub.append({"gamma":gamma,"tau":tau,"seed":seed,"sample_id":i,"subspace":name,"squared_error":float(a[sl].mean())})
    ck=root/"model_checkpoints"/f"gamma{gamma}_tau{tau}_seed{seed}.pt";ck.parent.mkdir(exist_ok=True);torch.save({"state_dict":model.state_dict(),"gamma":gamma,"tau":tau,"seed":seed},ck)
    return m,curves,align,sub


def plot(root, quick, formal, sub, align, singular):
    plt.figure(figsize=(6,4));plt.hist(singular.ravel(),bins=40);plt.xlabel("normalized singular value");plt.tight_layout();plt.savefig(root/"singular_value_distribution.png",dpi=160);plt.close()
    for fn,key,ylabel in (("gamma_vs_overall_mae.png","mae_nm","MAE (nm)"),("gamma_vs_seed_std.png","seed_std","seed std (nm)")):
        rows=[]
        for g in sorted(set(x["gamma"] for x in formal)):
            z=[x["mae_nm"] for x in formal if x["gamma"]==g];rows.append((g,np.mean(z) if key=="mae_nm" else np.std(z)))
        if rows: plt.figure(figsize=(6,4));plt.plot(*zip(*rows),marker="o");plt.xlabel("gamma");plt.ylabel(ylabel);plt.tight_layout();plt.savefig(root/fn,dpi=160);plt.close()
    if sub:
        names=["top","middle","bottom"];vals=[np.mean([x["squared_error"] for x in sub if x["subspace"]==n]) for n in names];plt.figure(figsize=(6,4));plt.bar(names,vals);plt.ylabel("normalized squared error");plt.tight_layout();plt.savefig(root/"identifiable_vs_weak_subspace_error.png",dpi=160);plt.close()
    if align:
        plt.figure(figsize=(6,4));plt.hist([x["cosine"] for x in align],bins=15);plt.xlabel("gradient cosine");plt.tight_layout();plt.savefig(root/"gradient_cosine_distribution.png",dpi=160);plt.close();plt.figure(figsize=(7,4));
        for pair in set(x["pair"] for x in align):
            z=[x for x in align if x["pair"]==pair];plt.plot([x["epoch"] for x in z],[x["cosine"] for x in z],label=pair)
        plt.legend(fontsize=7);plt.xlabel("epoch");plt.ylabel("cosine");plt.tight_layout();plt.savefig(root/"gradient_conflict_vs_epoch.png",dpi=160);plt.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--results-dir",default="results/stage36_identifiability_aware_training_v1");ap.add_argument("--material-dir",default="materials");ap.add_argument("--device",default="cuda");ap.add_argument("--base-checkpoint",default="");ap.add_argument("--num-points",type=int,default=1024);ap.add_argument("--train-samples",type=int,default=40000);ap.add_argument("--val-samples",type=int,default=8000);ap.add_argument("--test-samples",type=int,default=2000);ap.add_argument("--jacobian-samples",type=int,default=512);ap.add_argument("--epochs",type=int,default=22);ap.add_argument("--batch-size",type=int,default=16);ap.add_argument("--eval-batch",type=int,default=32);ap.add_argument("--sim-batch-size",type=int,default=64);ap.add_argument("--lr",type=float,default=2e-4);ap.add_argument("--beta",type=float,default=.05);ap.add_argument("--width",type=int,default=64);ap.add_argument("--heads",type=int,default=4);ap.add_argument("--attention-blocks",type=int,default=2);ap.add_argument("--delta-max",type=float,default=3);ap.add_argument("--gammas",default="0,0.01,0.03,0.1,0.3");ap.add_argument("--tau-modes",default="q25,median,q75");ap.add_argument("--model-seeds",default="0,1,2");ap.add_argument("--subspace-samples",type=int,default=32);ap.add_argument("--smoke",action="store_true");ap.add_argument("--quick",action="store_true")
    args=ap.parse_args();
    if args.device=="cuda" and not torch.cuda.is_available():args.device="cpu"
    if args.smoke: args.num_points,args.train_samples,args.val_samples,args.test_samples,args.jacobian_samples,args.epochs,args.batch_size,args.eval_batch,args.width,args.attention_blocks,args.subspace_samples=64,32,16,8,12,1,4,4,32,1,4;args.gammas="0,0.03";args.tau_modes="median";args.model_seeds="0"
    if args.quick: args.train_samples,args.val_samples,args.test_samples,args.jacobian_samples,args.epochs,args.model_seeds=512,128,64,96,3,"0"
    root=Path(args.results_dir);root.mkdir(parents=True,exist_ok=True);device=torch.device(args.device);wl,profiles=material_profiles(args,device);data=(*make_split(args,args.train_samples,3630,device,wl,profiles),*make_split(args,args.val_samples,3631,device,wl,profiles),*make_split(args,args.test_samples,3632,device,wl,profiles));v,s,qs,jtime=precompute(data[1],wl,profiles,args.jacobian_samples,device);taus={"q25":float(qs[0]),"median":float(qs[1]),"q75":float(qs[2])};write_json(root/"config.json",{**vars(args),"base_model":"validation-selected Stage35 checkpoint" if args.base_checkpoint else "bootstrap layer-token (smoke/standalone only)","selection_rule":"validation only","wavelength_setting":"uniform 1024 unless smoke","stage34_reason":"no stable learned 3-seed improvement"});write_csv(root/"singular_value_statistics.csv",[{"sample_id":i,"singular_index":j,"sigma":float(s[i,j]),"sigma_normalized":float(s[i,j]/s[i,0])} for i in range(len(s)) for j in range(LAYERS)]);write_csv(root/"tau_candidates.csv",[{"mode":k,"tau":x} for k,x in taus.items()])
    quick=[];formal=[];curves=[];align=[];sub=[]
    # Quick uses all requested gamma/tau combinations; formal is only the best validation gamma/tau unless smoke.
    for g in map(float,args.gammas.split(",")):
        for name in args.tau_modes.split(","):
            m,c,a,z=train_one(args,g,taus[name],0,data,v,s,wl,profiles,root,device);quick.append(m);curves+=c;align+=a;sub+=z
    best=min(quick,key=lambda x:x["val_mae_nm"])
    for seed in map(int,args.model_seeds.split(",")):
        m,c,a,z=train_one(args,best["gamma"],best["tau"],seed,data,v,s,wl,profiles,root,device);formal.append(m);curves+=c;align+=a;sub+=z
    write_csv(root/"quick_gamma_tau_sweep.csv",quick);write_csv(root/"formal_gamma_tau_comparison.csv",formal);write_csv(root/"seed_metrics.csv",formal);write_csv(root/"subspace_error_metrics.csv",sub);write_csv(root/"gradient_alignment_metrics.csv",align);write_csv(root/"compute_cost.csv",[{"jacobian_svd_time_s":jtime,"jacobian_samples":len(v),"jacobian_cache_mb":(v.numel()+s.numel())*4/2**20,"formal_train_time_s":sum(x["train_time_s"] for x in formal)}]);write_csv(root/"training_curves.csv",curves);plot(root,quick,formal,sub,align,(s/s[:,:1]).numpy())
    # Per-layer file uses model-level overall entries until an external layer report is selected after formal completion.
    write_csv(root/"per_layer_metrics.csv",[{"note":"formal per-layer export pending selected checkpoint", "gamma":x["gamma"],"seed":x["seed"],"mae_nm":x["mae_nm"]} for x in formal])
    (root/"stage36_report.md").write_text(f"# Stage36 report\n\nExact labelled-training Jacobians and SVDs were used for an auxiliary weighted subspace loss. Best validation quick setting: gamma={best['gamma']}, tau={best['tau']:.5g}. Formal rows: {len(formal)}. This loss does not remove weak directions and no external/test Jacobian selected hyperparameters. A lower spectrum loss without lower thickness MAE must be interpreted as a near-equivalent-solution risk.\n",encoding="utf-8");print(json.dumps({"results_dir":str(root),"best_quick":best,"smoke":args.smoke}))


if __name__=="__main__":main()
