"""Stage 39: controlled MLP, 1-D CNN and CNN+MLP backbone audit.

The Stage13 2048-point dataset and its split hash are immutable inputs.  Only
the previously absent calibration/external files are frozen separately and
explicitly labelled as formal additions.  This is a supervised comparison;
no physics loss is mixed into the initial backbone comparison.
"""
from __future__ import annotations

import argparse, csv, json, os, platform, time, traceback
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

ROOT = Path(__file__).resolve().parents[1]


def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
def write_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows or [{"status":"not_run"}])
def seed_all(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def bounded(z, c): return c["thickness_low_nm"] + (c["thickness_high_nm"]-c["thickness_low_nm"])*torch.sigmoid(z)
def normalized(d, c): return (d-c["thickness_low_nm"])/(c["thickness_high_nm"]-c["thickness_low_nm"])


class ResidualBlock1D(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        pad=dilation; self.net=nn.Sequential(nn.Conv1d(channels,channels,3,padding=pad,dilation=dilation),nn.BatchNorm1d(channels),nn.ReLU(),nn.Conv1d(channels,channels,3,padding=pad,dilation=dilation),nn.BatchNorm1d(channels)); self.act=nn.ReLU()
    def forward(self,x): return self.act(x+self.net(x))


class ResidualCNN(nn.Module):
    """Exact current Stage13 1-D CNN: its pool length remains 32."""
    def __init__(self, points=2048, layers=20):
        super().__init__(); self.points=points
        self.stem=nn.Sequential(nn.Conv1d(2,64,7,padding=3),nn.BatchNorm1d(64),nn.ReLU())
        self.blocks=nn.Sequential(ResidualBlock1D(64,1),ResidualBlock1D(64,2),nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),ResidualBlock1D(128,2),ResidualBlock1D(128,4),nn.AdaptiveAvgPool1d(32))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*32,512),nn.ReLU(),nn.Dropout(.1),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,layers))
    def forward(self,x): return torch.sigmoid(self.head(self.blocks(self.stem(x.view(x.shape[0],2,self.points)))))


class ResidualFC(nn.Module):
    def __init__(self, width):
        super().__init__(); self.a=nn.Linear(width,width); self.b=nn.Linear(width,width); self.n=nn.LayerNorm(width)
    def forward(self,x): return self.n(x+self.b(F.gelu(self.a(x))))


class MLPDNN(nn.Module):
    """Parameter-matched global backbone: [R, wavelength] flattened."""
    def __init__(self, points=1024, layers=20):
        super().__init__(); w=64
        self.net=nn.Sequential(nn.Linear(2*points,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(.1),ResidualFC(w),ResidualFC(w),nn.Linear(w,64),nn.GELU(),nn.Linear(64,layers))
    def forward(self,x): return self.net(x.flatten(1))


class HybridCNNMLP(nn.Module):
    """Local convolutional branch plus fixed 256-point global spectral branch."""
    def __init__(self, points=2048, layers=20):
        super().__init__()
        self.points=points
        self.stem=nn.Sequential(nn.Conv1d(2,32,7,padding=3),nn.GELU(),nn.Conv1d(32,32,7,padding=3))
        self.local=nn.Sequential(nn.GELU(),nn.Conv1d(32,64,5,stride=2,padding=2),nn.GELU(),nn.Conv1d(64,64,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(64),nn.Flatten(),nn.Linear(4096,128),nn.GELU())
        self.global_mlp=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64),nn.GELU())
        self.head=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,layers))
    def forward(self,x):
        x=x.view(x.shape[0],2,self.points)
        h=self.stem(x); local=self.local(h+self.stem[1](h))
        g=F.interpolate(x[:,:1],size=256,mode="linear",align_corners=False).squeeze(1)
        return self.head(torch.cat([local,self.global_mlp(g)],1))


MODELS={"mlp":MLPDNN,"cnn":ResidualCNN,"hybrid":HybridCNNMLP}


class Study:
    def __init__(self,cfg,args):
        self.c,self.args=cfg,args; self.root=ROOT/cfg["results_dir"]; self.root.mkdir(parents=True,exist_ok=True)
        self.main=ROOT/cfg["frozen_main_dir"]; self.device=torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else "cpu")
        if args.device=="cuda" and self.device.type!="cuda": raise RuntimeError("Stage39 requires CUDA, but CUDA is unavailable")
        for p in ("logs","sanity","overfit_256","pilot","formal","checkpoints","external","noise","figures","tables","report"): (self.root/p).mkdir(exist_ok=True)
        ns=argparse.Namespace(num_points=cfg["num_points"],wavelength_min=cfg["wavelength_min_nm"],wavelength_max=cfg["wavelength_max_nm"],material_dir=cfg["material_dir"])
        wl,n,_,_=s13.material_profiles(ns,cfg["layers"],self.device); self.wl,self.n=wl,torch.stack(n,0)
    def beat(self,phase,**kw): write_json(self.root/"heartbeat.json",{"updated_at":time.strftime("%FT%T"),"phase":phase,**kw})
    def fail(self,phase,e):
        with (self.root/"failure_log.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps({"phase":phase,"error":repr(e),"traceback":traceback.format_exc()})+"\n")
    def spectra(self,d):
        out=[]
        for i in range(0,len(d),self.c["simulation_batch_size"]):
            with torch.no_grad(): out.append(reflectance_normal_incidence_torch(self.wl,torch.as_tensor(d[i:i+self.c["simulation_batch_size"]],device=self.device),self.n).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
    def inputs(self,r):
        w=np.linspace(-1,1,self.c["num_points"],dtype=np.float32); return np.stack([r,np.broadcast_to(w,r.shape)],1).astype(np.float32)
    def generated_path(self,name): return self.main/"data"/f"stage39_{name}_seed{self.c['split_seeds'][name]}_n{self.c['formal_generated_sizes'][name]}_p{self.c['num_points']}.npz"
    def freeze_formal_additions(self):
        """Freeze only the previously absent calibration/external sets, once."""
        (self.main/"data").mkdir(parents=True,exist_ok=True)
        for name,n in self.c["formal_generated_sizes"].items():
            p=self.generated_path(name)
            if p.exists(): continue
            rng=np.random.default_rng(self.c["split_seeds"][name]); d=rng.uniform(self.c["thickness_low_nm"],self.c["thickness_high_nm"],(n,self.c["layers"])).astype(np.float32);r=self.spectra(d)
            np.savez_compressed(p,x=self.inputs(r),r=r,d=d);self.beat("freeze_formal_additions",split=name,generated=n)
    def data(self):
        with np.load(ROOT/self.c["frozen_dataset"]) as z: d=z["thickness"].astype(np.float32);r=z["reflectance"].astype(np.float32)
        with np.load(ROOT/self.c["frozen_splits"]) as z: splits={k:z[k] for k in ("train_idx","val_idx","test_idx")}
        ans={"train":(self.inputs(r[splits["train_idx"]]),r[splits["train_idx"]],d[splits["train_idx"]]),"validation":(self.inputs(r[splits["val_idx"]]),r[splits["val_idx"]],d[splits["val_idx"]]),"test":(self.inputs(r[splits["test_idx"]]),r[splits["test_idx"]],d[splits["test_idx"]])}
        for name in self.c["formal_generated_sizes"]:
            p=self.generated_path(name)
            if p.exists():
                with np.load(p) as z: ans[name]=(z["x"],z["r"],z["d"])
        return ans


def metric(study,pred,true,target):
    e=pred-true; recon=study.spectra(pred); sample=np.abs(e).mean(1)
    return {"mae_nm":float(np.abs(e).mean()),"rmse_nm":float(np.sqrt((e*e).mean())),"normalized_mae":float(np.abs(e).mean()/120),"spectrum_mse":float(((recon-target)**2).mean()),"spectrum_rmse":float(np.sqrt(((recon-target)**2).mean())),"spectrum_d1_mse":float(((np.diff(recon,axis=1)-np.diff(target,axis=1))**2).mean()),"std_ratio":float(pred.std()/(true.std()+1e-12)),"pearson":float(np.corrcoef(pred.ravel(),true.ravel())[0,1]),"p50_mae_nm":float(np.quantile(sample,.5)),"p90_mae_nm":float(np.quantile(sample,.9)),"p95_mae_nm":float(np.quantile(sample,.95)),"bias_nm":float(e.mean())}

def predict(study,model,x):
    out=[]; t=time.perf_counter(); model.eval()
    with torch.no_grad():
        for i in range(0,len(x),study.c["batch_size"]): out.append(bounded(model(torch.from_numpy(x[i:i+study.c["batch_size"]]).to(study.device)),study.c).cpu().numpy())
    return np.concatenate(out), (time.perf_counter()-t)/len(x)

def train(study,name,train_data,val_data,epochs,seed,tag,early=True,physics_beta=0.):
    seed_all(seed); model=MODELS[name](study.c["num_points"],study.c["layers"])
    model=model.to(study.device); opt=torch.optim.AdamW(model.parameters(),lr=study.c["learning_rate"],weight_decay=study.c["weight_decay"])
    x,r,d=train_data; vx,vr,vd=val_data; loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(r),torch.from_numpy(d)),batch_size=study.c["overfit_batch_size"] if tag=="overfit" else study.c["batch_size"],shuffle=True,num_workers=0,pin_memory=study.device.type=="cuda")
    ck=study.root/"checkpoints"/f"{tag}_{name}_seed{seed}.pt"; best=float("inf"); bad=0; hist=[]; peak=0; started=time.perf_counter()
    # A completed overfit checkpoint is reusable after an interrupted command;
    # it does not change data, epochs or model selection.
    if study.args.resume and tag=="overfit" and ck.exists():
        saved=torch.load(ck,map_location=study.device,weights_only=False)
        if int(saved.get("epoch",0)) >= epochs:
            model.load_state_dict(saved["state_dict"])
            return model,ck,{"epochs":epochs,"seconds":0.,"seconds_per_epoch":0.,"peak_gpu_memory_mb":0.,"parameters":sum(p.numel() for p in model.parameters()),"history":[]}
    for ep in range(1,epochs+1):
        model.train(); losses=[]
        for xb,rb,db in loader:
            xb,rb,db=xb.to(study.device),rb.to(study.device),db.to(study.device); pr=bounded(model(xb),study.c); loss=F.l1_loss(normalized(pr,study.c),normalized(db,study.c))
            if physics_beta: loss=loss+physics_beta*F.mse_loss(reflectance_normal_incidence_torch(study.wl,pr,study.n),rb)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
        pv,_=predict(study,model,vx); val=float(np.abs(pv-vd).mean()); hist.append({"epoch":ep,"train_loss":float(np.mean(losses)),"validation_mae_nm":val})
        if study.device.type=="cuda": peak=max(peak,torch.cuda.max_memory_allocated(study.device))
        if val<best: best=val;bad=0;torch.save({"state_dict":model.state_dict(),"epoch":ep,"validation_mae_nm":val,"model":name},ck)
        else: bad+=1
        study.beat(tag,model=name,seed=seed,epoch=ep,validation_mae_nm=val)
        if early and ep>=study.c["formal_min_epochs"] and bad>=study.c["patience"]: break
    model.load_state_dict(torch.load(ck,map_location=study.device,weights_only=False)["state_dict"]); write_csv(study.root/"logs"/f"{tag}_{name}_seed{seed}.csv",hist)
    return model,ck,{"epochs":len(hist),"seconds":time.perf_counter()-started,"seconds_per_epoch":(time.perf_counter()-started)/len(hist),"peak_gpu_memory_mb":peak/1024**2,"parameters":sum(p.numel() for p in model.parameters()),"history":hist}

def audit(study):
    data=study.data(); x,r,d=data["train"]; ids=np.random.default_rng(39).choice(len(d),64,replace=False); got=study.spectra(d[ids]); err=np.abs(got-r[ids]); row={"samples":64,"mean_mse":float(((got-r[ids])**2).mean()),"max_abs_error":float(err.max()),"pass":bool(((got-r[ids])**2).mean()<=1e-12 and err.max()<=1e-8),"frozen_dataset":study.c["frozen_dataset"],"frozen_splits":study.c["frozen_splits"]}; write_csv(study.root/"tables"/"tmm_closure.csv",[row])
    rows=[]
    for name,(xx,rr,dd) in data.items(): rows.append({"split":name,"samples":len(dd),"input_shape":str(xx.shape),"spectrum_shape":str(rr.shape),"thickness_shape":str(dd.shape),"finite":bool(np.isfinite(xx).all() and np.isfinite(dd).all()),"wavelength_channel_correct":bool(np.allclose(xx[:,1],xx[0,1]))})
    write_csv(study.root/"tables"/"data_alignment_check.csv",rows)
    if not row["pass"]: raise RuntimeError(f"TMM closure failed: {row}")
    return data

def overfit(study,data):
    rows=[]; curves={}
    small=tuple(a[:study.c["overfit_samples"]] for a in data["train"])
    for name in MODELS:
        model,ck,info=train(study,name,small,small,study.c["overfit_epochs"],0,"overfit",False); p,_=predict(study,model,small[0]); m=metric(study,p,small[2],small[1]); rows.append({"model":name,"checkpoint":str(ck.relative_to(ROOT)),**m,**{k:info[k] for k in ("epochs","parameters","seconds","seconds_per_epoch","peak_gpu_memory_mb")}});curves[name]=info["history"]
    write_csv(study.root/"tables"/"overfit_256.csv",rows); plt.figure();[plt.plot([h["epoch"] for h in v],[h["validation_mae_nm"] for h in v],label=k) for k,v in curves.items()];plt.legend();plt.xlabel("epoch");plt.ylabel("training MAE (nm)");plt.tight_layout();plt.savefig(study.root/"figures"/"overfit_256_curves.png",dpi=160);plt.close()
    if any(r["mae_nm"]>2 for r in rows): raise RuntimeError("At least one backbone could not overfit 256 samples to <=2 nm; formal comparison is blocked.")

def pilot(study,data):
    tr=tuple(a[:study.c["pilot_train"]] for a in data["train"]); va=tuple(a[:study.c["pilot_validation"]] for a in data["validation"]); rows=[]
    for name in MODELS:
        model,ck,info=train(study,name,tr,va,study.c["pilot_epochs"],0,"pilot",True);p,_=predict(study,model,va[0]);m=metric(study,p,va[2],va[1]);rows.append({"model":name,"checkpoint":str(ck.relative_to(ROOT)),**m,**{k:info[k] for k in("epochs","parameters","seconds","seconds_per_epoch","peak_gpu_memory_mb")}})
    write_csv(study.root/"tables"/"pilot_summary.csv",rows); cnn=next(r for r in rows if r["model"]=="cnn"); passed=[]
    for r in rows:
        if r["model"]!="cnn" and cnn["mae_nm"]-r["mae_nm"]>=study.c["pilot_required_mae_gain_nm"] and r["std_ratio"]>=cnn["std_ratio"] and r["parameters"]<=1.5*cnn["parameters"] and r["seconds_per_epoch"]<=2.5*cnn["seconds_per_epoch"]: passed.append(r["model"])
    write_json(study.root/"pilot"/"continuation_decision.json",{"cnn":cnn["model"],"passed_new_backbones":passed,"rule":"MAE gain >=0.5 nm; no worse std ratio; params<=1.5x; time/epoch<=2.5x"})
    return passed

def formal(study,data,passed):
    names=["cnn"]+passed; rows=[]; pred_store={}; complexity=[]
    for name in names:
        for seed in study.c["model_seeds"]:
            model,ck,info=train(study,name,data["train"],data["validation"],study.c["formal_epochs"],seed,"formal",True);p,inf=predict(study,model,data["test"][0]);pred_store[(name,seed)]=p;m=metric(study,p,data["test"][2],data["test"][1]);rows.append({"model":name,"seed":seed,"checkpoint":str(ck.relative_to(ROOT)),"inference_seconds_per_sample":inf,**m,**{k:info[k] for k in("epochs","parameters","seconds","seconds_per_epoch","peak_gpu_memory_mb")}})
    write_csv(study.root/"tables"/"formal_by_seed.csv",rows); agg=[]
    for name in names:
        rr=[r for r in rows if r["model"]==name];agg.append({"model":name,"n_seeds":len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in("mae_nm","rmse_nm","std_ratio","spectrum_mse","parameters","seconds_per_epoch")},"mae_seed_std":float(np.std([r["mae_nm"] for r in rr]))})
    write_csv(study.root/"tables"/"formal_aggregate.csv",agg); write_csv(study.root/"tables"/"model_complexity.csv",[{k:r[k] for k in("model","seed","parameters","seconds_per_epoch","peak_gpu_memory_mb")} for r in rows])
    # Per-layer metrics of the ensemble mean prediction, and paired bootstrap versus CNN.
    cnn=np.mean([pred_store[("cnn",s)] for s in study.c["model_seeds"]],0); true=data["test"][2]; per=[]; std=[]; boot=[]; rng=np.random.default_rng(3901)
    for name in names:
        p=np.mean([pred_store[(name,s)] for s in study.c["model_seeds"]],0); e=p-true
        for i in range(study.c["layers"]): per.append({"model":name,"layer":i+1,"mae_nm":float(np.abs(e[:,i]).mean()),"bias_nm":float(e[:,i].mean())});std.append({"model":name,"layer":i+1,"std_ratio":float(p[:,i].std()/(true[:,i].std()+1e-12))})
        if name!="cnn":
            diff=np.abs(e).mean(1)-np.abs(cnn-true).mean(1); means=np.array([diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(study.c["bootstrap_samples"])]);boot.append({"comparison":f"{name}-cnn","mean_difference_nm":float(diff.mean()),"ci95_low_nm":float(np.quantile(means,.025)),"ci95_high_nm":float(np.quantile(means,.975)),"significant_better":bool(np.quantile(means,.975)<0)})
    write_csv(study.root/"tables"/"per_layer_mae.csv",per);write_csv(study.root/"tables"/"std_ratio.csv",std);write_csv(study.root/"tables"/"paired_bootstrap.csv",boot)
    return names,rows,pred_store

def validate(study,data,names,pred_store):
    study.freeze_formal_additions(); data=study.data()
    rows=[]; noise=[]
    for name in names:
        for seed in study.c["model_seeds"]:
            ck=study.root/"checkpoints"/f"formal_{name}_seed{seed}.pt"; model=MODELS[name](study.c["num_points"],study.c["layers"]);model.load_state_dict(torch.load(ck,map_location=study.device,weights_only=False)["state_dict"]);model.to(study.device)
            for split in ("external_A","external_B","external_C"):
                p,_=predict(study,model,data[split][0]);rows.append({"model":name,"seed":seed,"split":split,**metric(study,p,data[split][2],data[split][1])})
            for sigma in study.c["noise_sigmas"]:
                xx=data["external_A"][0].copy();xx[:,0]+=np.random.default_rng(seed+int(sigma*1e6)).normal(0,sigma,xx[:,0].shape).astype(np.float32);p,_=predict(study,model,xx);noise.append({"model":name,"seed":seed,"sigma_R":sigma,**metric(study,p,data["external_A"][2],data["external_A"][1])})
    write_csv(study.root/"tables"/"external_validation.csv",rows);write_csv(study.root/"tables"/"noise_validation.csv",noise)

def report(study):
    def table(name):
        p=study.root/"tables"/name
        return p.read_text(encoding="utf-8") if p.exists() else "not run"
    decision=read_json(study.root/"pilot"/"continuation_decision.json") if (study.root/"pilot"/"continuation_decision.json").exists() else {}
    text=f"# Stage39：骨干网络结构审计\n\n本实验固定 Air/(SiO2/TiO2)^10/Si、20 个独立厚度、[40,160) nm、400–900 nm、1024 点反射率。Stage39 在 `final_40_160_v1/data` 中补齐并冻结缺失的主线数据；后续阶段只读取这些文件。\n\n## 健全性\n\n```csv\n{table('tmm_closure.csv')}\n```\n\n## 256 样本过拟合\n\n```csv\n{table('overfit_256.csv')}\n```\n\n## Pilot 与继续门槛\n\n```csv\n{table('pilot_summary.csv')}\n```\n\n继续决定：`{json.dumps(decision, ensure_ascii=False)}`。只有相对 CNN 的验证 MAE 改善至少 0.5 nm、std ratio 不降、参数不超过 1.5 倍且每 epoch 时间不超过 2.5 倍的新骨干，才进入 formal。\n\n## Formal、外部和噪声\n\n```csv\n{table('formal_aggregate.csv')}\n```\n\n```csv\n{table('paired_bootstrap.csv')}\n```\n\n```csv\n{table('external_validation.csv')}\n```\n\n```csv\n{table('noise_validation.csv')}\n```\n\n## 结论规则\n\n低光谱误差不等于真实厚度正确。若新骨干未同时通过 pilot 和 paired bootstrap 的 95% CI 检验，则不建议替换主线 CNN；这种结果支持当前瓶颈主要来自单反射谱对 20 个独立厚度的弱可辨识性，而不是仅由网络容量造成。\n"
    p=ROOT/"reports"/"stage39_backbone_architecture_report.md";p.parent.mkdir(exist_ok=True);p.write_text(text,encoding="utf-8");(study.root/"report"/"stage39_backbone_architecture_report.md").write_text(text,encoding="utf-8")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",default="configs/stage39_backbone_architecture.yaml");ap.add_argument("--phase",choices=("audit","overfit","pilot","formal","validate","report"));ap.add_argument("--all",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--device",default="cuda");args=ap.parse_args()
    if not (args.phase or args.all): ap.error("use --phase or --all")
    c=read_json(ROOT/args.config); s=Study(c,args);write_json(s.root/"config_resolved.yaml",c);(s.root/"environment.txt").write_text(f"python={platform.python_version()}\\ntorch={torch.__version__}\\ndevice={s.device}\\ngpu={torch.cuda.get_device_name(0) if s.device.type=='cuda' else 'none'}\\n",encoding="utf-8")
    phases=["audit","overfit","pilot","formal","validate","report"] if args.all else [args.phase]
    try:
        data=audit(s) if any(p in phases for p in phases) else s.data()
        if "overfit" in phases: overfit(s,data)
        passed=[]
        if "pilot" in phases or any(p in phases for p in ("formal","validate")):
            if (s.root/"pilot"/"continuation_decision.json").exists() and args.resume: passed=read_json(s.root/"pilot"/"continuation_decision.json")["passed_new_backbones"]
            else: passed=pilot(s,data)
        names=[];pred={}
        if "formal" in phases or "validate" in phases:
            names,_,pred=formal(s,data,passed)
        if "validate" in phases: validate(s,data,names,pred)
        if "report" in phases: report(s)
        write_json(s.root/"run_state.json",{"completed_phases":phases,"status":"completed","passed_new_backbones":passed})
    except Exception as e:
        s.fail("/".join(phases),e);write_json(s.root/"run_state.json",{"completed_phases":[],"status":"failed","error":repr(e)});raise

if __name__=="__main__": main()
