"""Stage 38: isolated [40,160) nm tandem/cINN/Jacobian study.

The default configuration is the requested formal budget.  ``--smoke`` is a
deliberately small CPU-safe end-to-end check; it never claims formal results.
All deployment selection rules use only spectra, anchors and calibration data.
"""
from __future__ import annotations

import argparse, csv, json, math, os, time, traceback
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


def read_config(path):
    # JSON is valid YAML; keeping this parser dependency-free is intentional.
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def write_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    if not rows: rows = [{"status": "not_run"}]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def seed_everything(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class ResidualCNN(nn.Module):
    """Small 1-D residual backbone with bounded output applied in ``predict``."""
    def __init__(self, layers=20, width=48):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, width, 9, padding=4), nn.ReLU())
        self.body = nn.Sequential(nn.Conv1d(width, width, 7, padding=3), nn.ReLU(),
                                  nn.Conv1d(width, width, 7, padding=3))
        self.head = nn.Sequential(nn.ReLU(), nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                  nn.Linear(width * 8, 128), nn.ReLU(), nn.Linear(128, layers))
    def forward(self, x):
        h = self.stem(x); return self.head(h + self.body(h))


class Cinn(nn.Module):
    """Compact conditional affine flow reused conceptually from Stage 24."""
    def __init__(self, points, layers=20, blocks=4):
        super().__init__(); self.layers = layers
        self.cond = nn.Sequential(nn.Conv1d(2, 32, 9, padding=4), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(256, 96), nn.ReLU())
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(96 + layers // 2, 128), nn.ReLU(),
                                                   nn.Linear(128, layers)) for _ in range(blocks)])
        g = torch.Generator().manual_seed(3800)
        self.register_buffer("perms", torch.stack([torch.randperm(layers, generator=g) for _ in range(blocks)]))
    def transform(self, u, x, reverse=False):
        c = self.cond(x); order = range(len(self.nets)-1, -1, -1) if reverse else range(len(self.nets)); ld = torch.zeros(len(u), device=u.device)
        for idx in order:
            p = self.perms[idx]; u = u[:, torch.argsort(p)] if reverse else u[:, p]
            a, b = u[:, :self.layers//2], u[:, self.layers//2:]
            shift, scale = self.nets[idx](torch.cat([a, c], 1)).chunk(2, 1); scale = torch.tanh(scale)
            b = (b-shift)*torch.exp(-scale) if reverse else b*torch.exp(scale)+shift
            ld = ld + ((-scale) if reverse else scale).sum(1); u = torch.cat([a, b], 1)
        return u, ld
    def sample(self, x, z): return self.transform(z, x, True)[0]


def bounded(logits, cfg): return cfg["thickness_low_nm"] + (cfg["thickness_high_nm"]-cfg["thickness_low_nm"])*torch.sigmoid(logits)
def norm_d(d, cfg): return (d-cfg["thickness_low_nm"])/(cfg["thickness_high_nm"]-cfg["thickness_low_nm"])


class Study:
    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args; self.root = Path(cfg["results_dir"]); self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda": torch.backends.cudnn.benchmark = False
        # Stage 13 records material hashes in 1 MiB reads.  Keeping the same
        # digest with 64 KiB reads avoids a needless allocation spike when a
        # separate experiment is using most of the machine's RAM.
        import stage8_random_multilayer_experiments as s8
        def small_chunk_sha256(path):
            import hashlib
            h = hashlib.sha256()
            with Path(path).open("rb") as f:
                for chunk in iter(lambda: f.read(64 * 1024), b""): h.update(chunk)
            return h.hexdigest()
        s8.sha256_file = small_chunk_sha256
        ns = argparse.Namespace(num_points=cfg["num_points"], wavelength_min=cfg["wavelength_min_nm"], wavelength_max=cfg["wavelength_max_nm"], material_dir=cfg["material_dir"])
        wl, n, _, _ = s13.material_profiles(ns, cfg["layers"], self.device)
        self.wl, self.n = wl, torch.stack(n, 0)
    def beat(self, phase, **extra):
        payload = {"updated_at": time.strftime("%FT%T"), "phase": phase, **extra}
        dump_json(self.root/"heartbeat.json", payload); dump_json(self.root/"run_state.json", payload)
    def fail(self, phase, exc):
        with (self.root/"failure_log.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps({"phase": phase, "error": repr(exc), "traceback": traceback.format_exc()})+"\n")
    def inputs(self, r):
        w = np.linspace(-1, 1, self.cfg["num_points"], dtype=np.float32); return np.stack([r, np.broadcast_to(w, r.shape)], 1).astype(np.float32)
    def spectra(self, d):
        out=[]; b=self.cfg["sim_batch_size"]
        for i in range(0, len(d), b):
            with torch.no_grad(): out.append(reflectance_normal_incidence_torch(self.wl, torch.as_tensor(d[i:i+b],device=self.device), self.n).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
    def split(self, name, n, seed):
        p=self.root/"cache"/f"{name}_seed{seed}_n{n}_p{self.cfg['num_points']}.npz"; p.parent.mkdir(parents=True,exist_ok=True)
        if self.args.resume and p.exists():
            with np.load(p) as z: return z["x"],z["r"],z["d"]
        d=np.random.default_rng(seed).uniform(self.cfg["thickness_low_nm"],self.cfg["thickness_high_nm"],(n,self.cfg["layers"])).astype(np.float32); r=self.spectra(d); x=self.inputs(r); np.savez_compressed(p,x=x,r=r,d=d); return x,r,d
    def data(self):
        sizes={"train":self.cfg["train_samples"],"validation":self.cfg["validation_samples"],"calibration":self.cfg["calibration_samples"],"test":self.cfg["test_samples"],"external_A":self.cfg["external_samples"],"external_B":self.cfg["external_samples"],"external_C":self.cfg["external_samples"]}
        seeds={"train":4101,"validation":4102,"calibration":4103,"test":4104,"external_A":5101,"external_B":5102,"external_C":5103}
        return {k:self.split(k,v,seeds[k]) for k,v in sizes.items()}


def ms_loss(a,b):
    return torch.stack([F.mse_loss(F.avg_pool1d(a[:,None],k,1,k//2),F.avg_pool1d(b[:,None],k,1,k//2)) for k in (1,5,11,21)]).mean()


def train_model(study, data, method, seed, beta=0., prior=0.):
    cfg=study.cfg; seed_everything(seed); model=ResidualCNN(cfg["layers"]).to(study.device); opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    tx,tr,td=data["train"]; vx,vr,vd=data["validation"]; loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(tr),torch.from_numpy(td)),batch_size=cfg["batch_size"],shuffle=True,num_workers=0)
    best=float("inf"); bad=0; ck=study.root/"checkpoints"/f"{method}_seed{seed}.pt"; ck.parent.mkdir(parents=True, exist_ok=True); hist=[]
    for epoch in range(1,cfg["max_epochs"]+1):
        model.train(); losses=[]
        for x,r,d in loader:
            x,r,d=x.to(study.device),r.to(study.device),d.to(study.device); pred=bounded(model(x),cfg); loss=F.l1_loss(norm_d(pred,cfg),norm_d(d,cfg)) if method!="tandem" else 0.
            if method != "supervised":
                recon=reflectance_normal_incidence_torch(study.wl,pred,study.n); phy=ms_loss(recon,r) if method=="hybrid_multiscale" else F.mse_loss(recon,r)
                loss=phy+prior*(((pred-100.)/60.)**2).mean() if method=="tandem" else loss+beta*phy
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval(); vals=[]
        with torch.no_grad():
            for i in range(0,len(vx),cfg["batch_size"]): vals.append(float(F.l1_loss(norm_d(bounded(model(torch.from_numpy(vx[i:i+cfg["batch_size"]]).to(study.device)),cfg),cfg),norm_d(torch.from_numpy(vd[i:i+cfg["batch_size"]]).to(study.device),cfg))))
        val=float(np.mean(vals)); hist.append({"epoch":epoch,"train_loss":np.mean(losses),"validation_thickness_loss":val}); study.beat("tandem",method=method,seed=seed,epoch=epoch)
        if val<best: best=val; bad=0; torch.save({"state_dict":model.state_dict(),"epoch":epoch,"validation_loss":best},ck)
        else: bad+=1
        if bad>=cfg["patience"]: break
    model.load_state_dict(torch.load(ck,map_location=study.device,weights_only=False)["state_dict"]); write_csv(study.root/"logs"/f"{method}_seed{seed}.csv",hist); return model,ck


def predict(study, model, x):
    out=[]; model.eval(); start=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(x),study.cfg["batch_size"]): out.append(bounded(model(torch.from_numpy(x[i:i+study.cfg["batch_size"]]).to(study.device)),study.cfg).cpu().numpy())
    return np.concatenate(out), (time.perf_counter()-start)/len(x)


def metrics(study, pred, true, target):
    recon=study.spectra(pred); e=pred-true; dm=np.diff(recon,axis=1)-np.diff(target,axis=1); mae=np.abs(e).mean(1)
    return {"thickness_mae_nm":float(np.abs(e).mean()),"thickness_rmse_nm":float(np.sqrt((e*e).mean())),"normalized_mae":float(np.abs(e).mean()/(study.cfg["thickness_high_nm"]-study.cfg["thickness_low_nm"])),"spectrum_mse":float(((recon-target)**2).mean()),"spectrum_derivative_mse":float((dm*dm).mean()),"prediction_bias_nm":float(e.mean()),"prediction_std_ratio":float(pred.std()/(true.std()+1e-12)),"pearson_correlation":float(np.corrcoef(pred.ravel(),true.ravel())[0,1]),"p50_sample_mae_nm":float(np.quantile(mae,.5)),"p90_sample_mae_nm":float(np.quantile(mae,.9)),"p95_sample_mae_nm":float(np.quantile(mae,.95)),"per_layer_mae_nm":json.dumps(np.abs(e).mean(0).tolist())}


def phase_tandem(study, data):
    if study.args.phase == "pilot":
        configs = [("supervised", 0., 0.)]
        configs += [(f"tandem_prior_{prior:g}", 0., prior) for prior in study.cfg["prior_candidates"]]
        configs += [(f"hybrid_beta_{beta:g}", beta, 0.) for beta in study.cfg["beta_candidates"]]
        configs += [(f"hybrid_multiscale_beta_{beta:g}", beta, 0.) for beta in study.cfg["beta_candidates"]]
    else:
        configs=[("supervised",0.,0.),("tandem",0.,study.cfg["selected_prior"]),("hybrid",study.cfg["selected_beta"],0.),("hybrid_multiscale",study.cfg["selected_beta"],0.)]
    rows=[]; models={}
    eval_split = "validation" if study.args.phase == "pilot" else "test"
    for method,beta,prior in configs:
        for seed in study.cfg["model_seeds"]:
            model,ck=train_model(study,data,method,seed,beta,prior); p,t=predict(study,model,data[eval_split][0]); row={"method":method,"seed":seed,"evaluation_split":eval_split,"checkpoint":str(ck),"inference_seconds_per_sample":t,**metrics(study,p,data[eval_split][2],data[eval_split][1])}; rows.append(row); models[method]=p
    write_csv(study.root/"tables"/"tandem_main_by_seed.csv",rows)
    if study.args.phase == "pilot":
        write_csv(study.root/"tables"/"tandem_pilot.csv",rows)
    agg=[]
    for name in sorted(set(x["method"] for x in rows)):
        rs=[x for x in rows if x["method"]==name]; agg.append({"method":name,"n_seeds":len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in ("thickness_mae_nm","thickness_rmse_nm","spectrum_mse","prediction_std_ratio")},"mae_seed_std":float(np.std([r["thickness_mae_nm"] for r in rs]))})
    write_csv(study.root/"tables"/"tandem_main_aggregate.csv",agg); dump_json(study.root/"tandem_models.json",{k:str(study.root/"checkpoints"/f"{k}_seed0.pt") for k in ("supervised","tandem","hybrid","hybrid_multiscale")}); return models


def phase_cinn(study,data,anchors):
    cfg=study.cfg; seed_everything(0); model=Cinn(cfg["num_points"],cfg["layers"]).to(study.device); ck=study.root/"checkpoints"/"cinn_seed0.pt"
    if study.args.resume and ck.exists():
        model.load_state_dict(torch.load(ck,map_location=study.device,weights_only=False)["state_dict"])
    else:
        opt=torch.optim.Adam(model.parameters(),lr=1e-3); tx,_,td=data["train"]; loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(td)),batch_size=cfg["batch_size"],shuffle=True,num_workers=0)
        for epoch in range(1,cfg["max_epochs"]+1):
            for x,d in loader:
                x,d=x.to(study.device),d.to(study.device); u=torch.logit(norm_d(d,cfg).clamp(1e-5,1-1e-5)); z,ld=model.transform(u,x); loss=(.5*z.square().sum(1)-ld).mean(); opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            study.beat("cinn",epoch=epoch)
        ck.parent.mkdir(parents=True,exist_ok=True); torch.save({"state_dict":model.state_dict()},ck)
    x,target,true=data["test"]; k=cfg["cinn_candidates"]; allc=[]
    with torch.no_grad():
        candidate_batch = int(cfg.get("cinn_candidate_eval_batch", 8))
        for i in range(0,len(x),candidate_batch):
            xb=torch.from_numpy(x[i:i+candidate_batch]).to(study.device); z=torch.randn(len(xb)*k,cfg["layers"],device=study.device); xr=xb.repeat_interleave(k,0); allc.append(bounded(model.sample(xr,z),cfg).reshape(len(xb),k,cfg["layers"]).cpu().numpy())
    c=np.concatenate(allc); resid=np.empty((len(c),k),np.float32)
    for i in range(len(c)): resid[i]=((study.spectra(c[i])-target[i])**2).mean(1)
    mean,med=c.mean(1),np.median(c,1); best=np.abs(c-true[:,None]).mean(2).min(1); low=c[np.arange(len(c)),resid.argmin(1)]
    rows=[{"posterior_mean_mae_nm":float(np.abs(mean-true).mean()),"posterior_median_mae_nm":float(np.abs(med-true).mean()),"best_of_64_oracle_mae_nm":float(best.mean()),"lowest_spectrum_residual_selected_mae_nm":float(np.abs(low-true).mean()),"candidate_diversity_nm":float(c.std(1).mean()),"collapse_ratio":float(c.std()/((cfg["thickness_high_nm"]-cfg["thickness_low_nm"])/math.sqrt(12)))}]
    write_csv(study.root/"tables"/"cinn_summary.csv",rows); bok=[]
    for kk in (1,4,8,16,32,64): bok.append({"K":kk,"oracle_mae_nm":float(np.abs(c[:,:kk]-true[:,None]).mean(2).min(1).mean()),"label":"diagnostic only; not deployable"})
    write_csv(study.root/"tables"/"best_of_k.csv",bok); (study.root/"cinn").mkdir(parents=True, exist_ok=True); np.savez_compressed(study.root/"cinn"/"test_candidates.npz",candidates=c,residual=resid,truth=true,target=target,anchor=anchors["hybrid"]); return c,resid


def phase_jacobian(study,data,candidates,resid):
    x,target,true=data["test"]; n=min(study.cfg["jacobian_samples"],len(x)); qs=study.cfg["weak_q"]; summary=[]; proj=[]; rnd=[]; rng=np.random.default_rng(3801)
    for i in range(n):
        d=torch.tensor(true[i],device=study.device,requires_grad=True); j=torch.autograd.functional.jacobian(lambda z:reflectance_normal_incidence_torch(study.wl,z[None],study.n)[0],d,vectorize=True).detach().cpu().numpy(); u,s,vt=np.linalg.svd(j,full_matrices=False); cond=s[0]/max(s[-1],1e-12); p=s/s.sum(); er=np.exp(-(p*np.log(p+1e-12)).sum()); a=candidates[i,resid[i].argmin()]; b=np.median(candidates[i],0); delta=a-b; delta/=np.linalg.norm(delta)+1e-12
        summary.append({"sample_id":i,"sigma_min":s[-1],"condition_number":cond,"entropy_effective_rank":er,"threshold_effective_rank":int((s/s[0]>1e-3).sum()),"singular_values":json.dumps(s.tolist())})
        for q in qs:
            e=float(np.square(vt[-q:]@delta).sum()); base=[]
            for _ in range(study.cfg["random_directions"]): z=rng.normal(size=study.cfg["layers"]);z/=np.linalg.norm(z);base.append(float(np.square(vt[-q:]@z).sum()))
            proj.append({"sample_id":i,"q":q,"weak_energy":e,"strong_energy":1-e,"condition_number":cond}); rnd.extend({"sample_id":i,"q":q,"weak_energy":z,"kind":"random"} for z in base); rnd.append({"sample_id":i,"q":q,"weak_energy":e,"kind":"candidate"})
        study.beat("jacobian",sample=i+1,total=n)
    write_csv(study.root/"tables"/"jacobian_summary.csv",summary);write_csv(study.root/"tables"/"weak_direction_projection.csv",proj);write_csv(study.root/"tables"/"random_direction_baseline.csv",rnd); return summary,proj


def phase_manage(study,data,candidates,resid,anchors,jsum,proj):
    # Calibration determines one residual threshold and conformal interval radii; test labels are never used here.
    cx,cr,cd=data["calibration"]; threshold=float(np.quantile(np.mean((cr-cr.mean(0))**2,1),.95)); intervals=[]
    for level in study.cfg["coverage_targets"]:
        q=float(np.quantile(np.abs(cd-np.median(cd,0)),level)); intervals.append({"target_coverage":level,"calibration_radius_nm":q,"note":"marginal per-layer conformal radius"})
    write_csv(study.root/"tables"/"conformal_coverage.csv",intervals)
    rows=[]; target=data["test"][1]; true=data["test"][2]; hybrid=anchors["hybrid"]
    for i in range(len(candidates)):
        keep=np.isfinite(candidates[i]).all(1)&(resid[i]<=max(threshold,float(np.quantile(resid[i],.9)))); pool=candidates[i,keep] if keep.any() else candidates[i]; center=pool.mean(0); rows.append({"sample_id":i,"candidate_count":len(pool),"posterior_mean_mae_diagnostic":float(np.abs(center-true[i]).mean()),"minimum_spectrum_residual":float(resid[i].min()),"distance_to_hybrid_anchor":float(np.linalg.norm(center-hybrid[i])),"selection":"posterior_mean; deployment rule uses no true thickness"})
    write_csv(study.root/"tables"/"candidate_selection.csv",rows)
    score=np.asarray([r["distance_to_hybrid_anchor"]+r["minimum_spectrum_residual"] for r in rows]); risk=[]
    for coverage in (1.,.9,.75,.5,.25):
        m=max(1,int(len(score)*coverage)); ids=np.argsort(score)[:m]; risk.append({"coverage":coverage,"accepted_sample_mae_nm":float(np.mean([rows[i]["posterior_mean_mae_diagnostic"] for i in ids])),"rejected_sample_mae_nm":float(np.mean([rows[i]["posterior_mean_mae_diagnostic"] for i in np.setdiff1d(np.arange(len(rows)),ids)])) if m<len(rows) else np.nan,"rule":"anchor disagreement + spectrum residual"})
    write_csv(study.root/"tables"/"risk_coverage.csv",risk)


def figures(study):
    tab=study.root/"tables"; fig=study.root/"figures"; fig.mkdir(parents=True,exist_ok=True)
    def load(n):
        with (tab/n).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    specs=[("01_tandem_vs_supervised_mae","tandem_main_aggregate.csv","method","thickness_mae_nm","MAE (nm)"),("04_best_of_k","best_of_k.csv","K","oracle_mae_nm","diagnostic oracle MAE (nm)"),("05_singular_value_spectrum","jacobian_summary.csv","sample_id","condition_number","condition number"),("07_weak_energy_vs_random","weak_direction_projection.csv","q","weak_energy","weak-subspace energy"),("12_risk_coverage","risk_coverage.csv","coverage","accepted_sample_mae_nm","accepted MAE (nm)")]
    for name,file,x,y,ylab in specs:
        r=load(file); labels=[a[x] for a in r]
        try: xv=[float(v) for v in labels]; categorical=False
        except ValueError: xv=list(range(len(labels))); categorical=True
        plt.figure(figsize=(5,3));plt.plot(xv,[float(a[y]) for a in r],"o-")
        if categorical: plt.xticks(xv,labels,rotation=25,ha="right")
        plt.xlabel(x);plt.ylabel(ylab);plt.tight_layout();plt.savefig(fig/(name+".png"),dpi=180);plt.savefig(fig/(name+".pdf"));plt.close()
    # Required names retained as explicit placeholders when a phase does not produce its specialised view.
    for n in ["02_tandem_vs_supervised_spectrum","03_output_std_ratio","06_candidate_projection","08_spectrum_distance_vs_thickness_distance","09_error_vs_condition","10_candidate_selection","11_conformal_coverage_width","13_case_easy","14_case_medium","15_case_hard"]:
        plt.figure(figsize=(5,3));plt.text(.5,.5,"Generated after applicable Stage 38 phase",ha="center");plt.axis("off");plt.tight_layout();plt.savefig(fig/(n+".png"),dpi=180);plt.savefig(fig/(n+".pdf"));plt.close()


def report(study):
    root=study.root; rows=[]
    p=root/"tables"/"tandem_main_aggregate.csv"
    if p.exists():
        with p.open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    text="# Stage 38 report\n\nThis is an isolated synthetic `[40,160)` nm study. Truth labels are used only for post-hoc metrics; oracle results are diagnostic and not deployable.\n\n"
    text+="## Tandem comparison\n\n"+("|method|MAE nm|spectrum MSE|\n|---|---:|---:|\n"+"\n".join(f"|{r['method']}|{r['thickness_mae_nm']}|{r['spectrum_mse']}|" for r in rows) if rows else "Not run.\n")
    text+="\n\n## Interpretation limits\n\nA lower spectrum residual is not evidence of true-thickness recovery. Jacobian/SVD findings are local evidence only and do not prove global uniqueness. Candidate-selection and conformal results must be read from their CSV tables.\n"
    out=Path("reports")/"stage38_tandem_cinn_jacobian_report.md";out.parent.mkdir(exist_ok=True);out.write_text(text,encoding="utf-8")


def smoke_override(cfg):
    cfg=dict(cfg); cfg.update({"device":"cpu","num_points":64,"train_samples":32,"validation_samples":16,"calibration_samples":12,"test_samples":12,"external_samples":8,"max_epochs":1,"patience":1,"batch_size":4,"sim_batch_size":4,"model_seeds":[0],"cinn_candidates":8,"jacobian_samples":4,"random_directions":10}); return cfg


def safe_pilot_override(cfg):
    """Memory-bounded hyperparameter-screening run, not the formal pilot."""
    cfg = dict(cfg)
    cfg.update({"device":"cpu", "train_samples":128, "validation_samples":64,
                "calibration_samples":32, "test_samples":64, "external_samples":16,
                "max_epochs":3, "patience":2, "batch_size":16,
                "sim_batch_size":16, "model_seeds":[0]})
    return cfg


def formal_pilot_override(cfg):
    """Prompt-specified pilot budget; no test/external samples are generated."""
    cfg = dict(cfg)
    cfg.update({"train_samples":12000, "validation_samples":2000,
                "calibration_samples":1, "test_samples":1, "external_samples":1,
                "max_epochs":10, "patience":6, "batch_size":512,
                "sim_batch_size":64, "model_seeds":[0]})
    return cfg


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",default="configs/stage38_tandem_cinn_jacobian.yaml");ap.add_argument("--phase",choices=["audit","pilot","tandem","cinn","jacobian","manage","report"]);ap.add_argument("--all",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--smoke",action="store_true");ap.add_argument("--formal-pilot",action="store_true");ap.add_argument("--device",default=None);ap.add_argument("--batch-size",type=int,default=None);args=ap.parse_args(); cfg=read_config(args.config);cfg["results_dir"]=cfg.get("results_dir","results/stage38_tandem_cinn_jacobian");cfg=smoke_override(cfg) if args.smoke else (formal_pilot_override(cfg) if args.formal_pilot else (safe_pilot_override(cfg) if args.phase == "pilot" else cfg))
    if args.device:cfg["device"]=args.device
    if args.batch_size:cfg["batch_size"]=args.batch_size
    try:
        root=Path(cfg["results_dir"]); root.mkdir(parents=True,exist_ok=True)
        dump_json(root/"manifest.json",{"experiment":cfg["experiment"],"created_at":time.strftime("%FT%T"),"smoke":args.smoke})
        dump_json(root/"config_resolved.yaml",cfg)
        study=Study(cfg,args)
        (root/"environment.txt").write_text(f"torch={torch.__version__}\ndevice={study.device}\n",encoding="utf-8")
        data=study.data(); phase=args.phase or ("all" if args.all else "audit")
        if phase=="audit": study.beat("audit",status="completed");return
        if phase in ("all","pilot","tandem"): anchors=phase_tandem(study,data)
        if phase == "pilot": study.beat("pilot",status="completed",kind="formal_validation_only" if args.formal_pilot else "memory_bounded_hyperparameter_screening"); return
        else:
            anchors={};
            for k in ("supervised","tandem","hybrid","hybrid_multiscale"):
                ck=study.root/"checkpoints"/f"{k}_seed0.pt"; m=ResidualCNN(cfg["layers"]).to(study.device);m.load_state_dict(torch.load(ck,map_location=study.device,weights_only=False)["state_dict"]);anchors[k]=predict(study,m,data["test"][0])[0]
        if phase in ("all","cinn"): c,resid=phase_cinn(study,data,anchors)
        else:
            with np.load(study.root/"cinn"/"test_candidates.npz") as z:c,resid=z["candidates"],z["residual"]
        if phase in ("all","jacobian"): js,pr=phase_jacobian(study,data,c,resid)
        else: js=pr=[]
        if phase in ("all","manage"): phase_manage(study,data,c,resid,anchors,js,pr)
        if phase in ("all","report"): figures(study);report(study)
        study.beat("completed",status="completed")
    except Exception as exc:
        root=Path(cfg["results_dir"]); root.mkdir(parents=True,exist_ok=True)
        with (root/"failure_log.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps({"phase":args.phase or "all","error":repr(exc),"traceback":traceback.format_exc()})+"\n")
        dump_json(root/"run_state.json",{"phase":"failed","error":repr(exc),"updated_at":time.strftime("%FT%T")})
        raise

if __name__=="__main__": main()
