"""Stage 40 - Jung-style CNN inverse + frozen LSTM forward tandem.

M2a is spectrum-only Tandem; M2b adds thickness supervision.  M3 and M4 use
the same 7-parameter manufacturing map, differing only in LSTM surrogate vs
exact differentiable TMM as their forward path.  Earlier result directories
are never read for writing or overwritten.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from stage13_single_spectrum_pinn import Stage13CNN
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT = Path(__file__).resolve().parents[1]

def put(p, x):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")
def csv_rows(p, rows):
    if rows:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f: w=csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def setup(root):
    for x in "preflight data checkpoints logs overfit pilot formal tables figures reports".split(): (root/x).mkdir(parents=True, exist_ok=True)

class ForwardLSTM(nn.Module):
    """Jung-style forward surrogate: ordered thickness sequence -> full spectrum."""
    def __init__(self, layers, points, hidden, depth):
        # Dropout must remain zero: inverse training needs a deterministic frozen
        # surrogate whose graph is differentiable with respect to its thickness input.
        super().__init__(); self.lstm=nn.LSTM(1, hidden, depth, batch_first=True, dropout=0.); self.head=nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, points), nn.Sigmoid())
    def forward(self, d_norm):
        _,(h,_) = self.lstm(d_norm.unsqueeze(-1)); return self.head(h[-1])

class ProcessInverseCNN(nn.Module):
    """R(lambda) -> seven bounded manufacturing variables, not arbitrary 20 numbers."""
    def __init__(self, points, channels):
        super().__init__(); self.encoder=nn.Sequential(nn.Conv1d(2,channels,7,padding=3),nn.BatchNorm1d(channels),nn.ReLU(),nn.Conv1d(channels,2*channels,5,padding=2,stride=2),nn.BatchNorm1d(2*channels),nn.ReLU(),nn.AdaptiveAvgPool1d(32),nn.Flatten()); self.head=nn.Sequential(nn.Linear(2*channels*32,256),nn.ReLU(),nn.Linear(256,7)); self.register_buffer("scale",torch.tensor([.05,.05,3.,4.,3.,3.,3.]));
    def forward(self,x): return torch.tanh(self.head(self.encoder(x)))*self.scale

class ParameterMatchedCNN(nn.Module):
    """Only used if tandem models are much larger than the current CNN baseline."""
    def __init__(self, points, channels):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(2,channels,7,padding=3),nn.BatchNorm1d(channels),nn.ReLU(),nn.Conv1d(channels,2*channels,5,padding=2),nn.BatchNorm1d(2*channels),nn.ReLU(),nn.AdaptiveAvgPool1d(32),nn.Flatten(),nn.Linear(2*channels*32,512),nn.ReLU(),nn.Linear(512,20))
    def forward(self,x): return torch.sigmoid(self.net(x))

def make_inputs(r,c):
    w=np.linspace(c["wavelength_min_nm"],c["wavelength_max_nm"],c["num_points"],dtype=np.float32); w=2*(w-w.min())/(w.max()-w.min())-1
    return np.stack([r,np.broadcast_to(w,r.shape)],1).astype(np.float32)
def norm(d): return (np.asarray(d, dtype=np.float32)-40.)/120. if isinstance(d, np.ndarray) else (d-40.)/120.
def denorm(d): return 40.+120.*d

def tmm_assets(c,dev):
    a=argparse.Namespace(num_points=c["num_points"],wavelength_min=c["wavelength_min_nm"],wavelength_max=c["wavelength_max_nm"],material_dir=str(ROOT/c["material_dir"])); w,p,*_=s13.material_profiles(a,c["layers"],dev); return w,torch.stack(p)

def read_frozen(c):
    with np.load(ROOT/c["frozen_dataset"]) as a, np.load(ROOT/c["frozen_splits"]) as s:
        d,r=a["thickness"].astype(np.float32),a["reflectance"].astype(np.float32)
        return {k:{"d":d[idx],"r":r[idx],"x":make_inputs(r[idx],c),"d0":None,"theta":None} for k,idx in {"train":s["train_idx"],"validation":s["val_idx"],"test":s["test_idx"]}.items()}

def nominal(c,dev):
    w,p=tmm_assets(c,dev); ix=int(torch.argmin((w-c["nominal_design_wavelength_nm"]).abs())); n=p[1:-1,ix].real.abs().cpu().numpy(); d=c["nominal_design_wavelength_nm"]/(4*n); return np.clip(d,40.,np.nextafter(160.,-np.inf)).astype(np.float32)
def thickness_from_theta(theta,d0):
    # theta=(s_SiO2,s_TiO2,b0,b1,c_front,c_mid,c_back); this is the known manufacturing model.
    n=theta.shape[0]; i=np.arange(20); pos=np.linspace(-1,1,20,dtype=np.float32); seg=np.repeat(np.arange(3),[7,7,6]); return np.clip(d0*(1+theta[:,(i%2)])+theta[:,2:3]+theta[:,3:4]*pos+theta[:,4:7][:,seg],40.,np.nextafter(160.,-np.inf)).astype(np.float32)
def thickness_from_theta_torch(theta,d0):
    i=torch.arange(20,device=theta.device); pos=torch.linspace(-1,1,20,device=theta.device); seg=torch.tensor([0]*7+[1]*7+[2]*6,device=theta.device); return (d0*(1+theta[:,i%2])+theta[:,2:3]+theta[:,3:4]*pos+theta[:,4:7][:,seg]).clamp(40.,160.-1e-5)

def make_prior(c,root,dev):
    path=root/"data"/"manufacturing_prior.npz"
    if path.exists():
        with np.load(path) as z: return {s:{"d":z[f"d_{s}"].astype(np.float32),"r":z[f"r_{s}"].astype(np.float32),"x":make_inputs(z[f"r_{s}"].astype(np.float32),c),"d0":z[f"d0_{s}"].astype(np.float32),"theta":z[f"theta_{s}"].astype(np.float32)} for s in ("train","validation","test","external")}
    w,p=tmm_assets(c,dev); d0=nominal(c,dev); out={}; audit=[]
    for split,n in c["manufacturing_sizes"].items():
        seed=c["data_seeds"]["manufacturing_train" if split=="train" else split]; g=np.random.default_rng(seed); theta=np.column_stack([g.uniform(-.05,.05,(n,2)),g.uniform(-3,3,(n,1)),g.uniform(-4,4,(n,1)),g.uniform(-3,3,(n,3))]).astype(np.float32); d=thickness_from_theta(theta,d0)+g.normal(0,1.5,(n,20)).astype(np.float32); d=np.clip(d,40.,np.nextafter(160.,-np.inf)); r=[]
        last=time.monotonic()
        for j in range(0,n,256):
            with torch.no_grad(): r.append(reflectance_normal_incidence_torch(w,torch.from_numpy(d[j:j+256]).to(dev),p).cpu().numpy())
            if time.monotonic()-last>=60: put(root/"heartbeat.json",{"phase":"data_generation","split":split,"done":j+len(d[j:j+256]),"total":n,"time":time.strftime("%FT%T")}); last=time.monotonic()
        r=np.concatenate(r).astype(np.float32); out[split]={"d":d,"r":r,"x":make_inputs(r,c),"d0":np.broadcast_to(d0,d.shape).copy(),"theta":theta}; audit.append({"split":split,"samples":n,"seed":seed,"d_sha256":digest(d),"r_sha256":digest(r),"theta_sha256":digest(theta)})
    np.savez_compressed(path,**{f"{k}_{s}":v for s,q in out.items() for k,v in q.items() if k in ("d","r","d0","theta")}); csv_rows(root/"tables"/"data_manifest.csv",audit); put(root/"data"/"nominal_design.json",{"d0_nm":d0.tolist(),"wavelength_nm":c["nominal_design_wavelength_nm"],"formula":"lambda0/(4*n(lambda0))"}); return out

def train_forward(data,c,root,condition,dev,phase):
    ck=root/"checkpoints"/f"forward_lstm_{condition}.pt"; m=ForwardLSTM(20,c["num_points"],c["forward_lstm_hidden_size"],c["forward_lstm_layers"]).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"]); tr,va=data["train"],data["validation"]; n=c["pilot_sizes"]["train"] if phase=="pilot" else len(tr["d"]); vn=c["pilot_sizes"]["validation"] if phase=="pilot" else len(va["d"]); loader=DataLoader(TensorDataset(torch.from_numpy(norm(tr["d"][:n])),torch.from_numpy(tr["r"][:n])),batch_size=256,shuffle=True,num_workers=0); best=1e9; state=None
    for ep in range(1,(c["pilot_epochs"] if phase=="pilot" or phase.startswith("overfit") else c["formal_max_epochs"])+1):
        m.train()
        for d,r in loader: opt.zero_grad(set_to_none=True); loss=F.mse_loss(m(d.to(dev)),r.to(dev)); loss.backward(); opt.step()
        with torch.no_grad(): score=float(F.mse_loss(m(torch.from_numpy(norm(va["d"][:vn])).to(dev)),torch.from_numpy(va["r"][:vn]).to(dev)))
        if score<best:best=score;state={k:v.cpu() for k,v in m.state_dict().items()}
    m.load_state_dict(state); test=data.get("test",va)
    with torch.no_grad(): test_mse=float(F.mse_loss(m(torch.from_numpy(norm(test["d"])).to(dev)),torch.from_numpy(test["r"]).to(dev)))
    torch.save({"state_dict":m.state_dict(),"validation_forward_spectrum_mse":best,"test_forward_spectrum_mse":test_mse,"phase":phase},ck); return m,test_mse,ck

def inverse_model(label,c,dev):
    if label in ("M0","M2a","M2b"): return Stage13CNN(2,c["num_points"],20).to(dev)
    if label=="M1": return ParameterMatchedCNN(c["num_points"],c["inverse_channels"]).to(dev)
    return ProcessInverseCNN(c["num_points"],c["inverse_channels"]).to(dev)
def predict_thickness(m,label,x,d0,dev):
    if label in ("M0","M1","M2a","M2b"): return denorm(m(x))
    return thickness_from_theta_torch(m(x),d0)
def disable_dropout(m):
    """Overfit diagnostics must test representational capacity without stochastic masking."""
    for q in m.modules():
        if isinstance(q, nn.Dropout): q.p=0.

def train_inverse(label,data,c,root,condition,fwd,dev,phase,limit_train=None,limit_val=None):
    m=inverse_model(label,c,dev); 
    if phase.startswith("overfit"): disable_dropout(m)
    opt=torch.optim.AdamW(m.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"]); prior=label in ("M3","M4"); tr,va=data["train"],data["validation"]
    # An overfit test must evaluate the same fixed training subset, never a
    # separate validation sample. Otherwise it becomes a small generalisation test.
    if phase.startswith("overfit"): va=tr
    n=limit_train or (c["pilot_sizes"]["train"] if phase=="pilot" else len(tr["d"])); vn=limit_val or (c["pilot_sizes"]["validation"] if phase=="pilot" else len(va["d"])); batch=c.get("inverse_batch",128); loader=DataLoader(TensorDataset(torch.from_numpy(tr["x"][:n]),torch.from_numpy(tr["d"][:n]),torch.from_numpy(tr["r"][:n]),torch.from_numpy(tr["d0"][:n]) if prior else torch.zeros(n,20)),batch_size=batch,shuffle=True,num_workers=0); w,p=tmm_assets(c,dev); best=1e9; state=None
    for q in fwd.parameters(): q.requires_grad_(False); q.grad=None
    # cuDNN permits the needed d(loss)/d(thickness) path only in train mode.
    # Parameters are nevertheless frozen and dropout is structurally zero above.
    fwd.train(); freeze_ok=all(not q.requires_grad for q in fwd.parameters()); grad_none=True
    target_epochs=c["pilot_epochs"] if phase=="pilot" or phase.startswith("overfit") else c["formal_max_epochs"]
    latest=root/"checkpoints"/f"{condition}_{label}_{phase}_latest.pt"; start=1
    if c.get("_resume") and latest.exists() and not phase.startswith("overfit"):
        saved=torch.load(latest,map_location=dev,weights_only=False);m.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"]);best,state,start=saved["best"],saved["best_state"],saved["epoch"]+1
    for ep in range(start,target_epochs+1):
        m.train()
        for x,d,r,d0 in loader:
            x,d,r,d0=x.to(dev),d.to(dev),r.to(dev),d0.to(dev); dh=predict_thickness(m,label,x,d0,dev); thick=F.mse_loss((dh-40.)/120.,(d-40.)/120.); recon=reflectance_normal_incidence_torch(w,dh,p) if label=="M4" else fwd(norm(dh)); spec=F.mse_loss(recon,r)
            loss=spec if label=="M2a" else thick+c["hybrid_beta"]*spec; opt.zero_grad(set_to_none=True);loss.backward();grad_none=grad_none and all(q.grad is None for q in fwd.parameters());opt.step()
        with torch.no_grad():
            x=torch.from_numpy(va["x"][:vn]).to(dev); d0=None if not prior else torch.from_numpy(va["d0"][:vn]).to(dev); dh=predict_thickness(m,label,x,d0,dev); score=float((dh-torch.from_numpy(va["d"][:vn]).to(dev)).abs().mean())
        if score<best:best=score;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        torch.save({"epoch":ep,"model":m.state_dict(),"optimizer":opt.state_dict(),"best":best,"best_state":state},latest)
        put(root/"heartbeat.json",{"phase":phase,"condition":condition,"model":label,"epoch":ep,"total_epochs":target_epochs,"validation_mae_nm":score,"time":time.strftime("%FT%T")})
    m.load_state_dict(state);ck=root/"checkpoints"/f"{condition}_{label}_{phase}.pt";torch.save({"state_dict":m.state_dict(),"validation_mae_nm":best},ck);return {"condition":condition,"model":label,"validation_mae_nm":best,"parameters":sum(q.numel() for q in m.parameters()),"forward_frozen":freeze_ok,"forward_grad_none":grad_none,"checkpoint":str(ck)}

def capacity_audit(c,root,dev):
    all_models={name:inverse_model(name,c,dev) for name in ("M0","M1","M2a","M2b","M3","M4")}; all_models["ForwardLSTM"]=ForwardLSTM(20,c["num_points"],c["forward_lstm_hidden_size"],c["forward_lstm_layers"]).to(dev)
    rows=[]
    for name,m in all_models.items(): rows.append({"model":name,"parameters":sum(p.numel() for p in m.parameters()),"parameter_matched_control_required":name in ("M2a","M2b","M3","M4") and sum(p.numel() for p in m.parameters())>2*sum(p.numel() for p in all_models["M0"].parameters())})
    csv_rows(root/"tables"/"model_capacity_comparison.csv",rows); return rows

def overfit_checks(c,root,prior,dev):
    """Capacity test only: no dropout/weight decay, one and 256 fixed samples."""
    original=(c["pilot_epochs"],c["learning_rate"],c["weight_decay"],c["hybrid_beta"]); rounds=20 if c["manufacturing_sizes"]["train"]<=256 else 2000; c["pilot_epochs"],c["learning_rate"],c["weight_decay"],c["hybrid_beta"]=20,1e-3,0.,0.
    rows=[]
    # The forward surrogate is audited separately; it does not need 2,000 epochs
    # merely to test whether the inverse CNN can memorise a fixed thickness set.
    fwd,_,_=train_forward(prior,c,root,"manufacturing",dev,"pilot"); c["pilot_epochs"]=rounds
    for n in (1,256):
        c["pilot_epochs"]=rounds if n==1 else (20 if rounds==20 else 1000)
        # M2b is the unrestricted 20-output capacity check. M3/M4 deliberately
        # have only seven process degrees of freedom and cannot reproduce the
        # independently drawn per-layer epsilon exactly.
        for label in ("M2b",):
            r=train_inverse(label,prior,c,root,"manufacturing",fwd,dev,f"overfit{n}",limit_train=n,limit_val=n); r["samples"]=n; rows.append(r)
    c["pilot_epochs"],c["learning_rate"],c["weight_decay"],c["hybrid_beta"]=original
    csv_rows(root/"tables"/"overfit_single.csv",[r for r in rows if r["samples"]==1]);csv_rows(root/"tables"/"overfit_256.csv",[r for r in rows if r["samples"]==256]); return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("--config",default="configs/stage40_literature_guided_structure_prior.yaml");a.add_argument("--phase",choices=["audit","data","overfit","pilot","formal","report"]);a.add_argument("--models",default="");a.add_argument("--conditions",default="");a.add_argument("--all",action="store_true");a.add_argument("--resume",action="store_true");a.add_argument("--smoke",action="store_true");z=a.parse_args();c=json.loads((ROOT/z.config).read_text());c["_resume"]=z.resume
    if z.smoke: c["manufacturing_sizes"]={"train":256,"validation":64,"test":64,"external":64};c["pilot_sizes"]={"train":128,"validation":32};c["pilot_epochs"]=2;c["formal_max_epochs"]=2;c["min_epochs"]=1;c["patience"]=1;c["results_dir"]+="_smoke"
    root=ROOT/c["results_dir"];setup(root);dev=torch.device(c["device"] if torch.cuda.is_available() else "cpu"); phases=["audit","data","overfit","pilot","formal","report"] if z.all else [z.phase];put(root/"run_state.json",{"status":"running","phase":phases,"device":str(dev)})
    if "audit" in phases: capacity_audit(c,root,dev)
    if any(x in phases for x in ("data","overfit","pilot","formal")): prior=make_prior(c,root,dev)
    if "overfit" in phases: overfit_checks(c,root,prior,dev)
    if any(x in phases for x in ("pilot","formal")):
        phase="formal" if "formal" in phases else "pilot"; rows=[]
        requested_models=set(filter(None,z.models.split(",")));requested_conditions=set(filter(None,z.conditions.split(",")))
        for condition,data,labels in (("independent",read_frozen(c),("M0","M2a","M2b")),("manufacturing",prior,("M0","M2a","M2b","M3","M4"))):
            if requested_conditions and condition not in requested_conditions: continue
            if requested_models: labels=tuple(x for x in labels if x in requested_models)
            if not labels: continue
            fwd,mse,ck=train_forward(data,c,root,condition,dev,phase);rows.append({"condition":condition,"model":"ForwardLSTM","validation_mae_nm":"","parameters":sum(q.numel() for q in fwd.parameters()),"forward_test_spectrum_mse":mse,"forward_frozen":True,"forward_grad_none":True,"checkpoint":str(ck)})
            rows += [train_inverse(label,data,c,root,condition,fwd,dev,phase) for label in labels]
        csv_rows(root/"tables"/("pilot_results.csv" if phase=="pilot" else "formal_by_seed.csv"),rows)
    put(root/"run_state.json",{"status":"complete","phase":phases,"device":str(dev)})
if __name__=="__main__":main()
