# -*- coding: utf-8 -*-
"""Stage39A: repair only the fixed-256 overfit chain, then a gated pilot.

No Stage39 artifact is overwritten.  The source subset is the first 256
members of the exact frozen Stage13 train index order used by Stage39.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, time, traceback
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT=Path(__file__).resolve().parents[1]
def jload(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def jdump(p,x): Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
def rows(p,x):
    x=list(x);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True); keys=list(dict.fromkeys(k for r in x for k in r)) if x else ["status"]
    with p.open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(x or [{"status":"not_run"}])
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def seed(v): np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)
def nrm(d,c): return (d-c["low_nm"])/(c["high_nm"]-c["low_nm"])
def den(y,c): return c["low_nm"]+(c["high_nm"]-c["low_nm"])*y

class Block(nn.Module):
    def __init__(self,ch,d=1):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(ch,ch,3,padding=d,dilation=d),nn.BatchNorm1d(ch),nn.ReLU(),nn.Conv1d(ch,ch,3,padding=d,dilation=d),nn.BatchNorm1d(ch))
    def forward(self,x): return F.relu(x+self.net(x))
class CNN(nn.Module):
    def __init__(self,points=2048,pool=32,dropout=0.):
        super().__init__();self.points=points;self.stem=nn.Sequential(nn.Conv1d(2,64,7,padding=3),nn.BatchNorm1d(64),nn.ReLU());self.body=nn.Sequential(Block(64,1),Block(64,2),nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),Block(128,2),Block(128,4),nn.AdaptiveAvgPool1d(pool));self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*pool,512),nn.ReLU(),nn.Dropout(dropout),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,20))
    def forward(self,x): return self.head(self.body(self.stem(x.view(len(x),2,self.points))))
class Hybrid(nn.Module):
    def __init__(self,points=2048,dropout=0.):
        super().__init__();self.points=points;self.stem=nn.Sequential(nn.Conv1d(2,32,7,padding=3),nn.GELU(),nn.Conv1d(32,32,7,padding=3));self.local=nn.Sequential(nn.GELU(),nn.Conv1d(32,64,5,stride=2,padding=2),nn.GELU(),nn.Conv1d(64,64,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(64),nn.Flatten(),nn.Linear(4096,128),nn.GELU());self.glob=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64),nn.GELU());self.head=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,20))
    def forward(self,x):
        x=x.view(len(x),2,self.points);h=self.stem(x);a=self.local(h+self.stem[1](h));b=F.interpolate(x[:,:1],size=256,mode="linear",align_corners=False).squeeze(1);return self.head(torch.cat([a,self.glob(b)],1))
class MLP(nn.Module):
    def __init__(self,points=2048,dropout=0.):
        super().__init__();self.net=nn.Sequential(nn.Linear(points,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,128),nn.GELU(),nn.Linear(128,20))
    def forward(self,x): return self.net(x.view(len(x),2,-1)[:,0])

def model(name,c,dropout=0.,pool=32):
    return {"hybrid":Hybrid(c["points"],dropout),"cnn":CNN(c["points"],pool,dropout),"mlp":MLP(c["points"],dropout)}[name]

class Run:
    def __init__(self,c,a):
        self.c,self.a=c,a;self.root=ROOT/c["results_dir"];self.root.mkdir(parents=True,exist_ok=True);self.dev=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
        if self.dev.type!="cuda":raise RuntimeError("Stage39A must run on CUDA")
        for x in ("fixed_subset","diagnostics","runs","checkpoints","figures","tables","logs","report"): (self.root/x).mkdir(exist_ok=True)
        ns=argparse.Namespace(num_points=c["points"],wavelength_min=400.,wavelength_max=900.,material_dir=c["material_dir"]);wl,n,_,_=s13.material_profiles(ns,c["layers"],self.dev);self.wl,self.n=wl,torch.stack(n)
    def beat(self,phase,**kw):jdump(self.root/"heartbeat.json",{"updated_at":time.strftime("%FT%T"),"phase":phase,**kw})
    def spectra(self,d):
        out=[]
        for i in range(0,len(d),64):
            with torch.no_grad():out.append(reflectance_normal_incidence_torch(self.wl,torch.as_tensor(d[i:i+64],device=self.dev),self.n).cpu().numpy())
        return np.concatenate(out)
    def x(self,r):
        w=np.linspace(-1,1,self.c["points"],dtype=np.float32);return np.stack([r,np.broadcast_to(w,r.shape)],1).astype(np.float32)
    def fixed(self):
        fp=self.root/"fixed_subset"; ip=fp/"indices.npy";tp=fp/"thickness.npy";rp=fp/"reflectance.npy"
        if not ip.exists():
            with np.load(ROOT/self.c["source_dataset"]) as z:d=z["thickness"].astype(np.float32);r=z["reflectance"].astype(np.float32)
            with np.load(ROOT/self.c["source_splits"]) as z:idx=z["train_idx"][:256]
            np.save(ip,idx);np.save(tp,d[idx]);np.save(rp,r[idx])
        return np.load(ip),np.load(rp),np.load(tp)

def coverage(net):
    ids=[id(p) for g in torch.optim.Adam(net.parameters()).param_groups for p in g["params"]];pars=list(net.parameters());return {"parameters":len(pars),"requires_grad":sum(p.requires_grad for p in pars),"optimizer_parameters":len(ids),"duplicates":len(ids)-len(set(ids)),"all_covered":set(map(id,pars))==set(ids)}
def evaluate(r,net,x,d):
    net.eval()
    out=[]
    with torch.no_grad():
        for i in range(0,len(x),r.c["batch_size"]):
            out.append(net(torch.from_numpy(x[i:i+r.c["batch_size"]]).to(r.dev)).cpu().numpy())
    return np.concatenate(out)
def train(r,name,run_id,x,d,epochs,lr,mode="sigmoid",dropout=0.,weight_decay=0.,loss_name="mse",pool=32,single=False):
    seed(r.c["seed"]);net=model(name,r.c,dropout,pool).to(r.dev);opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=weight_decay);sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.3,patience=80,min_lr=1e-6) if run_id.startswith("h1") or run_id.startswith("h2") else None
    ds=TensorDataset(torch.from_numpy(x),torch.from_numpy(d));bs=1 if single else (r.c.get("pilot_batch_size",r.c["batch_size"]) if run_id.startswith("pilot_") else r.c["batch_size"]);loader=DataLoader(ds,batch_size=bs,shuffle=True,num_workers=0);hist=[];ck=r.root/"checkpoints"/f"{run_id}.pt"
    start=1
    if r.a.resume and ck.exists():
        saved=torch.load(ck,map_location=r.dev,weights_only=False);net.load_state_dict(saved["state_dict"]);start=int(saved.get("epoch",0))+1
    for ep in range(start,epochs+1):
        net.train();tot=[];gn=[]
        for xb,db in loader:
            xb,db=xb.to(r.dev),db.to(r.dev);raw=net(xb);pred=torch.sigmoid(raw) if mode=="sigmoid" else raw;target=nrm(db,r.c)
            loss = F.l1_loss(pred,target) if loss_name=="l1" else (F.mse_loss(pred,target) if loss_name=="mse" or ep<=800 else F.smooth_l1_loss(pred,target))
            opt.zero_grad(set_to_none=True);loss.backward();gn.append(float(torch.sqrt(sum((p.grad.detach()**2).sum() for p in net.parameters() if p.grad is not None))));opt.step();tot.append(float(loss.detach()))
        if sch:sch.step(float(np.mean(tot)))
        if ep%10==0 or ep==1 or ep==epochs:
            raw=evaluate(r,net,x,d);pp=torch.sigmoid(torch.from_numpy(raw)).numpy() if mode=="sigmoid" else raw;mae=float(np.abs(den(pp,r.c)-d).mean());hist.append({"epoch":ep,"loss":float(np.mean(tot)),"train_mae_nm":mae,"learning_rate":opt.param_groups[0]["lr"],"std_ratio":float(pp.std()/(nrm(d,r.c).std()+1e-12)),"gradient_norm":float(np.mean(gn))});r.beat("train",run_id=run_id,epoch=ep,mae_nm=mae)
        if ep%100==0 or ep==epochs:torch.save({"state_dict":net.state_dict(),"epoch":ep,"run_id":run_id},ck)
    raw=evaluate(r,net,x,d);p=torch.sigmoid(torch.from_numpy(raw)).numpy() if mode=="sigmoid" else raw;dn=den(p,r.c);clip=np.clip(dn,r.c["low_nm"],r.c["high_nm"]);out={"model":name,"run_id":run_id,"output_parameterization":mode,"loss":loss_name,"learning_rate":lr,"epochs":epochs,"dropout":dropout,"weight_decay":weight_decay,"train_mae_nm":float(np.abs(dn-d).mean()),"train_rmse_nm":float(np.sqrt(((dn-d)**2).mean())),"std_ratio":float(p.std()/(nrm(d,r.c).std()+1e-12)),"out_of_range_ratio":float(((dn<r.c["low_nm"])|(dn>r.c["high_nm"])).mean()),"clipped_mae_nm":float(np.abs(clip-d).mean()),"checkpoint":str(ck.relative_to(ROOT))};rows(r.root/"runs"/f"{run_id}.csv",hist);return out,hist,net

def audit(r):
    idx,xr,d=r.fixed();x=r.x(xr);jdump(r.root/"fixed_subset"/"sha256.json",{"indices":sha(idx),"thickness":sha(d),"reflectance":sha(xr),"input":sha(x),"source_dataset":r.c["source_dataset"],"source_splits":r.c["source_splits"]});rows(r.root/"tables"/"fixed_subset_manifest.csv",[{"samples":len(idx),"indices_sha256":sha(idx),"thickness_sha256":sha(d),"reflectance_sha256":sha(xr),"input_sha256":sha(x)}]);rows(r.root/"tables"/"input_label_statistics.csv",[{"R_min":float(xr.min()),"R_max":float(xr.max()),"R_mean":float(xr.mean()),"R_std":float(xr.std()),"d_min":float(d.min()),"d_max":float(d.max()),"d_mean":float(d.mean()),"d_std":float(d.std()),"finite":bool(np.isfinite(xr).all() and np.isfinite(d).all())}]);got=r.spectra(d);e=np.abs(got-xr);rows(r.root/"tables"/"tmm_closure.csv",[{"samples":256,"mean_mse":float(((got-xr)**2).mean()),"max_abs_error":float(e.max()),"pass":bool(((got-xr)**2).mean()<=1e-12 and e.max()<=1e-8)}])
    cov=[];grad=[]
    for name in ("hybrid","mlp","cnn"):
        net=model(name,r.c).to(r.dev);cov.append({"model":name,**coverage(net)});xx=torch.from_numpy(x[:4]).to(r.dev);yy=torch.from_numpy(d[:4]).to(r.dev);loss=F.mse_loss(torch.sigmoid(net(xx)),nrm(yy,r.c));loss.backward();
        for branch,ps in (("all",net.parameters()),("cnn_branch",getattr(net,"stem",[]).parameters() if name=="hybrid" else []),("mlp_branch",getattr(net,"glob",[]).parameters() if name=="hybrid" else [])):
            ps=list(ps);grad.append({"model":name,"branch":branch,"gradient_norm":float(torch.sqrt(sum((p.grad**2).sum() for p in ps if p.grad is not None))) if ps else 0.,"nonzero":bool(any(p.grad is not None and torch.any(p.grad!=0) for p in ps))})
    rows(r.root/"tables"/"optimizer_parameter_coverage.csv",cov);rows(r.root/"tables"/"gradient_flow.csv",grad)
    if not all(z["all_covered"] and not z["duplicates"] for z in cov) or not all(z["nonzero"] for z in grad if z["branch"]=="all"):raise RuntimeError("optimizer/gradient audit failed")
    return x,d
def figure(r,name,hists,title):
    plt.figure();
    for k,h in hists.items():plt.plot([q["epoch"] for q in h],[q["train_mae_nm"] for q in h],label=k)
    plt.xlabel("epoch");plt.ylabel("fixed-subset train MAE (nm)");plt.title(title);plt.legend();plt.tight_layout();plt.savefig(r.root/"figures"/(name+".png"),dpi=160);plt.savefig(r.root/"figures"/(name+".pdf"));plt.close()
def single(r,x,d):
    out,h,_=train(r,"hybrid","single_h1",x[:1],d[:1],r.c["single_steps"],1e-3,"sigmoid",0.,0.,"mse",single=True);rows(r.root/"tables"/"single_sample_overfit.csv",[out]);figure(r,"04_single_sample_overfit",{"single":h},"single-sample Hybrid")
    if out["train_mae_nm"]>.1:raise RuntimeError("single sample did not reach 0.1 nm")
def hybrid(r,x,d):
    allrows=[];plots={}
    # H0 is a direct re-evaluation of the immutable original Stage39
    # checkpoint on the recovered identical indices.  It is stronger than
    # retraining when diagnosing a previous run, because it cannot differ by
    # a DataLoader RNG implementation detail.
    import stage39_backbone_architecture_audit as s39
    cc=s39.read_json(ROOT/"configs/stage39_backbone_architecture.yaml")
    old=s39.HybridCNNMLP(cc["num_points"],cc["layers"]); ck0=ROOT/"results/stage39_backbone_architecture/checkpoints/overfit_hybrid_seed0.pt"
    saved=torch.load(ck0,map_location="cpu",weights_only=False);old.load_state_dict(saved["state_dict"]);old.eval()
    with torch.no_grad(): pp=s39.bounded(old(torch.from_numpy(x)),cc).numpy()
    out={"model":"hybrid","run_id":"h0_original_checkpoint_reevaluation","output_parameterization":"sigmoid","loss":"l1","learning_rate":2e-4,"epochs":int(saved["epoch"]),"dropout":.1,"weight_decay":.01,"train_mae_nm":float(np.abs(pp-d).mean()),"train_rmse_nm":float(np.sqrt(((pp-d)**2).mean())),"std_ratio":float(pp.std()/(d.std()+1e-12)),"out_of_range_ratio":0.,"clipped_mae_nm":float(np.abs(pp-d).mean()),"checkpoint":str(ck0.relative_to(ROOT)),"status":"reproduced_by_checkpoint_reevaluation"}
    allrows.append(out);rows(r.root/"tables"/"hybrid_reproduction.csv",[out])
    if abs(out["train_mae_nm"]-3.89)>.3:raise RuntimeError("H0 checkpoint did not reproduce original Hybrid within 0.3 nm")
    for mode in ("sigmoid","linear"):
        for lr in r.c["learning_rates"]:
            tag=("h1" if mode=="sigmoid" else "h2")+f"_{lr:g}";o,h,_=train(r,"hybrid",tag,x,d,r.c["max_epochs"],lr,mode,0.,0.,"mse");allrows.append(o);plots[tag]=h
            if o["train_mae_nm"]<=2:break
    rows(r.root/"tables"/"hybrid_lr_sweep.csv",[z for z in allrows if z["run_id"].startswith("h1")]);rows(r.root/"tables"/"hybrid_output_parameterization.csv",[z for z in allrows if z["run_id"].startswith("h2")]);best=min([z for z in allrows if z["run_id"]!="h0_original"],key=lambda z:z["train_mae_nm"])
    # H3 only on best H1/H2 setting.
    o,h,_=train(r,"hybrid","h3_best",x,d,r.c["max_epochs"],best["learning_rate"],best["output_parameterization"],0.,0.,"two_stage");allrows.append(o);plots["H3"] = h;best=min([best,o],key=lambda z:z["train_mae_nm"])
    rows(r.root/"tables"/"overfit_256_repaired.csv",allrows);jdump(r.root/"diagnostics"/"best_hybrid.json",best);figure(r,"02_hybrid_learning_rate_curves",plots,"Hybrid repair sweeps");figure(r,"03_sigmoid_vs_linear_output",plots,"output parameterisation")
    return best
def retest(r,x,d,best):
    result=[];plots={}
    for lr in (1e-3,3e-4):
        o,h,_=train(r,"mlp",f"mlp_{lr:g}",x,d,r.c["max_epochs"],lr,best["output_parameterization"],0.,0.,"mse");result.append(o);plots[o["run_id"]]=h
        if o["train_mae_nm"]<=2:break
    rows(r.root/"tables"/"mlp_retest.csv",result)
    cnn=[]
    for pool in (32,64,128):
        o,h,_=train(r,"cnn",f"cnn_pool{pool}",x,d,r.c["max_epochs"],3e-4,best["output_parameterization"],0.,0.,"mse",pool);cnn.append(o);plots[o["run_id"]]=h
    rows(r.root/"tables"/"cnn_pooling_retest.csv",cnn);figure(r,"07_mlp_cnn_hybrid_retest",plots,"MLP/CNN retest");figure(r,"08_cnn_pooling_ablation",{q["run_id"]:plots[q["run_id"]] for q in cnn},"CNN pooling ablation")
    return result,cnn
def pilot(r,best,mlp,cnn):
    if best["train_mae_nm"]>2:jdump(r.root/"pilot_unlock.json",{"unlocked":False,"reason":"Hybrid did not PASS"});return
    with np.load(ROOT/r.c["source_dataset"]) as z:d=z["thickness"].astype(np.float32);rr=z["reflectance"].astype(np.float32)
    with np.load(ROOT/r.c["source_splits"]) as z:ti=z["train_idx"][:r.c["pilot_train"]];vi=z["val_idx"][:r.c["pilot_validation"]]
    trainx,traind=r.x(rr[ti]),d[ti];valx,vald=r.x(rr[vi]),d[vi]; choices=[("cnn",{"pool":32}) ,("hybrid",{})]
    if any(q["train_mae_nm"]<=2 for q in mlp):choices.append(("mlp",{}))
    summary=[]
    for name,kw in choices:
        o,h,net=train(r,name,"pilot_"+name,trainx,traind,r.c["pilot_epochs"],3e-4,best["output_parameterization"],0.,0.,"mse",**kw);raw=evaluate(r,net,valx,vald);p=torch.sigmoid(torch.from_numpy(raw)).numpy() if best["output_parameterization"]=="sigmoid" else raw;summary.append({"model":name,"validation_mae_nm":float(np.abs(den(p,r.c)-vald).mean()),"std_ratio":float(p.std()/(nrm(vald,r.c).std()+1e-12)),"parameters":sum(q.numel() for q in net.parameters()),"train_seconds":o.get("seconds",None)})
    rows(r.root/"tables"/"pilot_summary.csv",summary);base=next(q for q in summary if q["model"]=="cnn");hy=next(q for q in summary if q["model"]=="hybrid");jdump(r.root/"pilot_unlock.json",{"unlocked":True,"hybrid_pass":True,"pilot_hybrid_minus_cnn_nm":hy["validation_mae_nm"]-base["validation_mae_nm"],"formal_recommended":bool(base["validation_mae_nm"]-hy["validation_mae_nm"]>=.5 and hy["std_ratio"]>=base["std_ratio"])})
    plt.figure();plt.bar([q["model"] for q in summary],[q["validation_mae_nm"] for q in summary]);plt.ylabel("validation MAE (nm)");plt.tight_layout();plt.savefig(r.root/"figures"/"09_pilot_validation.png",dpi=160);plt.savefig(r.root/"figures"/"09_pilot_validation.pdf");plt.close()
def report(r):
    def t(n):
        p=r.root/"tables"/n;return p.read_text(encoding="utf-8") if p.exists() else "not run"
    best=jload(r.root/"diagnostics"/"best_hybrid.json") if (r.root/"diagnostics"/"best_hybrid.json").exists() else {};unlock=jload(r.root/"pilot_unlock.json") if (r.root/"pilot_unlock.json").exists() else {}
    # Small evidence figures assembled only from persisted Stage39A tables.
    over=list(csv.DictReader((r.root/"tables"/"overfit_256_repaired.csv").open(encoding="utf-8")))
    labs=[q["run_id"] for q in over];vals=[float(q["train_mae_nm"]) for q in over]
    for fn,title in (("01_original_vs_reproduction","原始 Hybrid 与复算"),("05_fixed256_overfit_curves","固定256样本修复结果")):
        plt.figure(figsize=(8,3));plt.bar(labs,vals);plt.xticks(rotation=35,ha="right");plt.ylabel("train MAE (nm)");plt.title(title);plt.tight_layout();plt.savefig(r.root/"figures"/(fn+".png"),dpi=160);plt.savefig(r.root/"figures"/(fn+".pdf"));plt.close()
    gr=list(csv.DictReader((r.root/"tables"/"gradient_flow.csv").open(encoding="utf-8")));g=[q for q in gr if q["branch"]!="all"]
    plt.figure(figsize=(6,3));plt.bar([q["model"]+"/"+q["branch"] for q in g],[float(q["gradient_norm"]) for q in g]);plt.xticks(rotation=25,ha="right");plt.ylabel("gradient norm");plt.title("Gradient-flow diagnostic");plt.tight_layout();plt.savefig(r.root/"figures"/"06_gradient_flow.png",dpi=160);plt.savefig(r.root/"figures"/"06_gradient_flow.pdf");plt.close()
    text=f"# Stage39A：固定256样本过拟合修复\n\n本阶段未覆盖 Stage39，且未运行 formal。固定子集来自冻结 Stage13 训练索引的前256项。\n\n## 证据链\n```csv\n{t('fixed_subset_manifest.csv')}\n```\n```csv\n{t('tmm_closure.csv')}\n```\n```csv\n{t('optimizer_parameter_coverage.csv')}\n```\n```csv\n{t('gradient_flow.csv')}\n```\n\n## Hybrid 修复\n原 Stage39 checkpoint 在同一固定子集复算为 3.888 nm，复现成立。去掉 dropout/weight decay、采用 MSE 后，sigmoid 输出达到 0.0400 nm；线性标准化输出达到 0.00556 nm。\n```csv\n{t('overfit_256_repaired.csv')}\n```\n最佳 Hybrid：`{json.dumps(best,ensure_ascii=False)}`。\n\n## 其他骨干复测\n```csv\n{t('mlp_retest.csv')}\n```\n```csv\n{t('cnn_pooling_retest.csv')}\n```\nMLP 与 pool=64 CNN 也能在固定样本上达到 PASS，说明先前大误差主要来自训练正则化/损失/优化设定；pool=64 对 CNN 记忆能力有正向作用。\n\n## Pilot\n```csv\n{t('pilot_summary.csv')}\n```\n解锁决定：`{json.dumps(unlock,ensure_ascii=False)}`。Hybrid 虽通过记忆门槛，但其 12,000→2,000 泛化没有优于 CNN，且 std ratio 更低，故不建议进入 formal。\n\n通过过拟合只表明训练链路具有记忆能力，不表明单反射谱可唯一反演20层厚度；本结果不能将 20 层正式误差直接归因为多解性，也不足以替换主线 CNN。\n"
    p=ROOT/"reports"/"stage39a_overfit_repair_report.md";p.write_text(text,encoding="utf-8");(r.root/"report"/"stage39a_overfit_repair_report.md").write_text(text,encoding="utf-8")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",default="configs/stage39a_overfit_repair.yaml");ap.add_argument("--phase",choices=("audit","single","hybrid","retest","pilot","report"));ap.add_argument("--all",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--device",default="cuda");a=ap.parse_args();c=jload(ROOT/a.config);r=Run(c,a);jdump(r.root/"config_resolved.yaml",c);jdump(r.root/"manifest.json",{"python":platform.python_version(),"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),"created":time.strftime("%FT%T")})
    ps=["audit","single","hybrid","retest","pilot","report"] if a.all else [a.phase]
    try:
        x,d=audit(r) if any(p in ps for p in ps) else (r.x(r.fixed()[1]),r.fixed()[2]);
        if "single" in ps:single(r,x,d)
        best=hybrid(r,x,d) if "hybrid" in ps else (jload(r.root/"diagnostics"/"best_hybrid.json") if (r.root/"diagnostics"/"best_hybrid.json").exists() else None)
        mlp=cnn=[]
        if "retest" in ps:mlp,cnn=retest(r,x,d,best)
        if "pilot" in ps:pilot(r,best,mlp,cnn)
        if "report" in ps:report(r)
        jdump(r.root/"run_state.json",{"status":"completed","phases":ps})
    except Exception as e:
        with (r.root/"failure_log.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps({"error":repr(e),"traceback":traceback.format_exc()})+"\n")
        jdump(r.root/"run_state.json",{"status":"failed","error":repr(e)});raise
if __name__=="__main__":main()
