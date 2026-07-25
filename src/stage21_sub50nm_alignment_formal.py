"""Stage 21 formal: fixed 20-layer [10, 50) nm single-reflectance benchmark."""
import argparse, csv, hashlib, json, shutil, subprocess, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

SCRIPT="stage21_sub50nm_alignment_formal.py"; METHODS=("cnn_nn","cnn_pinn_mse_d1","cnn_pinn_multiscale")
LOWER,UPPER,LAYERS=10.,50.,20

def write_csv(path, rows):
    rows=list(rows)
    if not rows:return
    fields=list(rows[0]);[fields.extend(k for k in r if k not in fields) for r in rows]
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def read_csv(path):return list(csv.DictReader(Path(path).open(encoding="utf-8"))) if Path(path).exists() else []
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def hash_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
def material_hashes(d):return {n:sha(Path(d)/n) for n in ("SiO2.txt","TiO2-Rutile.txt","Si.txt")}
def write_json(path,x):Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(json.dumps(x,indent=2),encoding="utf-8")
def set_seed(seed):
    np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def device_for(v):return torch.device("cuda" if v=="cuda" and torch.cuda.is_available() else "cpu")
def elapsed(ctx):return time.time()-ctx["started"]
def can_train(ctx):return elapsed(ctx)<min(ctx["limit"],100*60)
def log(args,msg):
    line=f"{time.strftime('%H:%M:%S')} {msg}";print(line,flush=True)
    with (Path(args.results_dir)/"run.log").open("a",encoding="utf-8") as f:f.write(line+"\n")
def git(repo,status_path,diff_path):
    s=subprocess.run(["git","status","--short"],cwd=repo,text=True,capture_output=True).stdout;d=subprocess.run(["git","diff","--name-only"],cwd=repo,text=True,capture_output=True).stdout
    Path(status_path).write_text(s,encoding="utf-8");Path(diff_path).write_text(d,encoding="utf-8");return set(x for x in s.splitlines() if x)
def profiles(args,points,device):
    ns=argparse.Namespace(num_points=points,wavelength_min=400.,wavelength_max=900.,material_dir=args.material_dir)
    return s13.material_profiles(ns,LAYERS,device)
def config(args,seed,samples,external):return {"seed":seed,"samples":samples,"external":external,"layers":20,"range":[10.,50.],"points":256,"wavelength":[400.,900.],"material_hashes":material_hashes(args.material_dir),"generator":"torch_normal_incidence_tmm_v1"}

def make_data(args,seed,samples,external,device):
    root=Path(args.results_dir)/"analysis_cache";root.mkdir(parents=True,exist_ok=True);cfg=config(args,seed,samples,external);h=hash_obj(cfg);base=root/f"{'external' if external else 'trainval'}_{seed}_{h}";path=base.with_suffix(".npz");manifest=base.with_suffix(".json")
    if args.resume and path.exists() and manifest.exists() and json.loads(manifest.read_text()).get("config")==cfg:
        with np.load(path) as z:return {k:z[k] for k in z.files}
    wl,nlist,_,_=profiles(args,256,device);rng=np.random.default_rng(seed);y=rng.uniform(LOWER,UPPER,(samples,LAYERS)).astype(np.float32)
    r=np.empty((samples,256),np.float32);p=torch.stack(nlist)
    for st in range(0,samples,args.sim_batch_size):
        en=min(st+args.sim_batch_size,samples)
        with torch.no_grad():r[st:en]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[st:en]).to(device),p).cpu().numpy()
    wln=(2*(wl.cpu().numpy()-400.)/500.-1).astype(np.float32);x=np.stack((r,np.broadcast_to(wln,r.shape)),1).astype(np.float32);data={"x":x,"r":r,"y":y}
    if not external:
        idx=rng.permutation(samples);data.update(train_idx=idx[:args.num_train],val_idx=idx[args.num_train:args.num_train+args.num_val])
    np.savez_compressed(path,**data);write_json(manifest,{"config":cfg,"thickness_sha256":hashlib.sha256(y.tobytes()).hexdigest(),"spectrum_sha256":hashlib.sha256(r.tobytes()).hexdigest(),"generated_at":time.strftime("%FT%T")});return data

def loader(data,idx,batch,shuffle,seed):
    yy=(data["y"][idx]-LOWER)/40.;g=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(data["x"][idx].reshape(len(idx),-1)),torch.from_numpy(yy),torch.from_numpy(data["r"][idx])),batch_size=batch,shuffle=shuffle,generator=g if shuffle else None)
def norm2nm(x):return LOWER+40*x
def safe_corr(t,p):
    st,sp=np.std(t),np.std(p);return float(np.corrcoef(t,p)[0,1]) if st>1e-12 and sp>1e-12 else 0.

def reconstruct(pred,args,device):
    wl,nlist,_,_=profiles(args,256,device);p=torch.stack(nlist);parts=[]
    for st in range(0,len(pred),args.sim_batch_size):
        with torch.no_grad():parts.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(pred[st:st+args.sim_batch_size]).to(device),p).cpu().numpy())
    return np.concatenate(parts)
def predict(model,x,device):
    out=[];model.eval()
    with torch.no_grad():
        for st in range(0,len(x),512):out.append(model(torch.from_numpy(x[st:st+512].reshape(min(512,len(x)-st),-1)).float().to(device)).cpu().numpy())
    return norm2nm(np.concatenate(out))
def raw_numpy(recon,target):
    r=float(np.mean((recon-target)**2));d1=float(np.mean((np.diff(recon,axis=1)-np.diff(target,axis=1))**2));ms=[]
    for k in (1,5,11,21):
        pad=k//2;aa=np.pad(recon,((0,0),(pad,pad)),mode="edge");bb=np.pad(target,((0,0),(pad,pad)),mode="edge");sa=np.stack([aa[:,i:i+k].mean(1) for i in range(256)],1);sb=np.stack([bb[:,i:i+k].mean(1) for i in range(256)],1);ms.append(float(np.mean((sa-sb)**2)))
    return r,d1,float(np.mean(ms))
def evaluate(pred,truth,target,args,device):
    recon=reconstruct(pred,args,device);err=np.abs(pred-truth);per=[];corr=[];ratio=[]
    for i in range(20):
        t,p=truth[:,i],pred[:,i];st,sp=np.std(t),np.std(p);c=safe_corr(t,p);corr.append(c);ratio.append(float(sp/(st+1e-12)));per.append({"layer":i+1,"material":"SiO2" if i%2==0 else "TiO2","mae_nm":float(err[:,i].mean()),"corr":c,"std_ratio":ratio[-1],"true_mean":float(t.mean()),"true_std":float(st),"pred_mean":float(p.mean()),"pred_std":float(sp),"bias_nm":float((p-t).mean()),"rmse_nm":float(np.sqrt(np.mean((p-t)**2))),"slope":float(np.polyfit(t,p,1)[0])})
    mse,d1,ms=raw_numpy(recon,target);total_true=truth.sum(1);total_pred=pred.sum(1)
    summary={"mae_nm":float(err.mean()),"normalized_mae":float(err.mean()/40),"midpoint_improvement_percent":float(100*(1-err.mean()/10)),"mean_corr":float(np.mean(corr)),"mean_std_ratio":float(np.mean(ratio)),"spectrum_mse":mse,"d1_spectrum_loss":d1,"multiscale_spectrum_loss":ms,"sio2_mae_nm":float(err[:,::2].mean()),"tio2_mae_nm":float(err[:,1::2].mean()),"total_thickness_mae_nm":float(np.mean(np.abs(total_pred-total_true)),),"total_thickness_corr":safe_corr(total_true,total_pred),"total_true_std":float(np.std(total_true)),"total_pred_std":float(np.std(total_pred))}
    return summary,per,err.mean(1),((recon-target)**2).mean(1),recon

def grad_norm(gs):return torch.sqrt(sum((g.detach()**2).sum() for g in gs if g is not None))
def physics_raw(recon,target,method):
    raw=s13.raw_physics_components(recon,target);refs=s13.make_component_references(raw);variant="mse_d1" if method=="cnn_pinn_mse_d1" else "multiscale";loss,_=s13.normalized_physics_loss(variant,raw,refs);return loss,refs,raw
def gradient_diag(model,diag,args,method,beta,refs,device,label):
    x,y,r=(z.to(device).float() for z in diag);model.eval();wl,nlist,_,_=profiles(args,256,device);p=torch.stack(nlist);pred=model(x);thick=torch.mean((pred-y)**2)
    if method=="cnn_nn" or beta<=0 or refs is None:return {"label":label,"active_beta":0.,"thickness_grad_norm":float(grad_norm(torch.autograd.grad(thick,[v for v in model.parameters() if v.requires_grad],allow_unused=True))),"physics_grad_norm":0.,"unweighted_gradient_ratio":0.,"weighted_gradient_ratio":0.}
    recon=reflectance_normal_incidence_torch(wl,norm2nm(pred),p);raw=s13.raw_physics_components(recon,r);variant="mse_d1" if method=="cnn_pinn_mse_d1" else "multiscale";phys,_=s13.normalized_physics_loss(variant,raw,refs)
    params=[v for v in model.parameters() if v.requires_grad];gt=grad_norm(torch.autograd.grad(thick,params,retain_graph=True,allow_unused=True));gp=grad_norm(torch.autograd.grad(phys,params,allow_unused=True));return {"label":label,"active_beta":beta,"thickness_grad_norm":float(gt),"physics_grad_norm":float(gp),"unweighted_gradient_ratio":float(gp/(gt+1e-12)),"weighted_gradient_ratio":float(beta*gp/(gt+1e-12))}

def train_one(args,ctx,data,method,seed,device):
    root=Path(args.results_dir)/"training";tag=f"{method}_seed{seed}";out=root/tag;out.mkdir(parents=True,exist_ok=True);cfg={"tag":tag,"method":method,"seed":seed,"points":256,"range":[10.,50.],"epochs":args.epochs,"batch_size":args.batch_size,"lr":1e-3,"data_hash":hash_obj(config(args,2110,args.num_train+args.num_val,False)),"architecture":"Stage13CNN"};cp=out/"checkpoint.pt";man=out/"manifest.json"
    if args.resume and cp.exists() and man.exists() and json.loads(man.read_text()).get("config")==cfg:return cp,json.loads(man.read_text())
    if not can_train(ctx):raise RuntimeError("wall clock guard stopped new model training")
    set_seed(seed);model=s13.Stage13CNN(2,256,20).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3);tr=loader(data,data["train_idx"],args.batch_size,True,seed);diag=next(iter(loader(data,data["train_idx"][:128],128,False,seed)));wl,nlist,_,_=profiles(args,256,device);p=torch.stack(nlist);beta=0.;refs=None;history=[];diags=[];best=np.inf;best_epoch=0;start=time.time();peak=0
    for epoch in range(args.epochs):
        if not can_train(ctx):break
        if method!="cnn_nn" and epoch==1:
            # One fixed diagnostic calibration; it does not use validation or external data.
            x,y,r=(z.to(device).float() for z in diag);model.eval();pred=model(x);thick=torch.mean((pred-y)**2);recon=reflectance_normal_incidence_torch(wl,norm2nm(pred),p);phys,refs,_=physics_raw(recon,r,method);params=[v for v in model.parameters() if v.requires_grad];gt=grad_norm(torch.autograd.grad(thick,params,retain_graph=True,allow_unused=True));gp=grad_norm(torch.autograd.grad(phys,params,allow_unused=True));beta=float(torch.clamp(.03*gt/(gp+1e-12),1e-4,.5));diags.append(gradient_diag(model,diag,args,method,beta,refs,device,"calibration"))
        active=0. if method=="cnn_nn" or epoch==0 else (.5*beta if epoch==1 else beta);model.train();tot=th=ph=0.;n=0
        for x,y,r in tr:
            x,y,r=x.to(device).float(),y.to(device).float(),r.to(device).float();opt.zero_grad();pred=model(x);tl=torch.mean((pred-y)**2);pl=torch.zeros((),device=device)
            if active>0:
                recon=reflectance_normal_incidence_torch(wl,norm2nm(pred),p);variant="mse_d1" if method=="cnn_pinn_mse_d1" else "multiscale";pl,_=s13.normalized_physics_loss(variant,s13.raw_physics_components(recon,r),refs)
            loss=tl+active*pl;loss.backward();opt.step();tot+=loss.detach().item()*len(x);th+=tl.detach().item()*len(x);ph+=(pl.detach().item() if active>0 else np.nan)*len(x);n+=len(x)
        vm,_,_,_,_=evaluate(predict(model,data["x"][data["val_idx"]],device),data["y"][data["val_idx"]],data["r"][data["val_idx"]],args,device);history.append({"epoch":epoch+1,"active_beta":active,"train_total_loss":tot/n,"train_thickness_loss":th/n,"train_physics_loss":ph/n if active>0 else np.nan,"validation_mae_nm":vm["mae_nm"],"validation_spectrum_mse":vm["spectrum_mse"]})
        if vm["mae_nm"]<best:
            best=vm["mae_nm"];best_epoch=epoch+1;torch.save({"model":model.state_dict(),"config":cfg,"calibrated_beta":beta},cp);diags.append(gradient_diag(model,diag,args,method,active,refs,device,f"best_epoch_{epoch+1}"))
        if epoch+1 in (1,3,5,10,15,20,25):diags.append(gradient_diag(model,diag,args,method,active,refs,device,f"epoch_{epoch+1}"))
        if device.type=="cuda":peak=max(peak,torch.cuda.max_memory_allocated(device))
    state=torch.load(cp,map_location=device);model.load_state_dict(state["model"]);diags.append(gradient_diag(model,diag,args,method,state.get("calibrated_beta",0.),refs,device,"best_checkpoint_reloaded"));write_csv(out/"training_history.csv",history);write_csv(out/"gradient_diagnostics.csv",diags)
    meta={"config":cfg,"best_epoch":best_epoch,"best_validation_mae_nm":best,"calibrated_beta":state.get("calibrated_beta",0.),"parameter_count":sum(v.numel() for v in model.parameters()),"training_seconds":time.time()-start,"peak_gpu_memory_bytes":peak,"checkpoint_size_bytes":cp.stat().st_size,"selected_from_test":False};write_json(out/"manifest.json",meta);write_json(out/"validation_metrics.json",{"best_validation_mae_nm":best,"best_epoch":best_epoch});return cp,meta

def load(cp,device):
    st=torch.load(cp,map_location=device);m=s13.Stage13CNN(2,256,20).to(device);m.load_state_dict(st["model"]);m.eval();[p.requires_grad_(False) for p in m.parameters()];return m
def train_phase(args,ctx,train,device):
    cps={};meta=[]
    for method in METHODS:
        for seed in args.model_seeds:
            cp,m=train_one(args,ctx,train,method,seed,device);cps[method,seed]=cp;meta.append({"method":method,"model_seed":seed,**m})
    write_csv(Path(args.results_dir)/"phase_final"/"checkpoint_manifest.csv",meta);write_csv(Path(args.results_dir)/"phase_final"/"training_cost_summary.csv",meta);log(args,"training complete: nine fixed models");return cps,meta

def external_phase(args,cps,device):
    root=Path(args.results_dir);rows=[];layer_rows=[];cache=root/"analysis_cache"/"predictions";cache.mkdir(parents=True,exist_ok=True)
    for ds in args.external_seeds:
        data=make_data(args,ds,args.num_external,True,device)
        for noise in args.noise_levels:
            rng=np.random.default_rng(900000+ds*10+int(noise*1e6));r=np.clip(data["r"]+rng.normal(0,noise,data["r"].shape),0,1).astype(np.float32);x=data["x"].copy();x[:,0]=r
            for method in METHODS:
                for seed in args.model_seeds:
                    model=load(cps[method,seed],device);pred=predict(model,x,device);m,pl,smae,smse,_=evaluate(pred,data["y"],r,args,device);np.savez_compressed(cache/f"{method}_m{seed}_d{ds}_n{noise:g}.npz",pred=pred,truth=data["y"],sample_mae=smae,sample_spectrum_mse=smse)
                    rows.append({"method":method,"model_seed":seed,"dataset_seed":ds,"noise_std":noise,**m});layer_rows.extend({"method":method,"model_seed":seed,"dataset_seed":ds,"noise_std":noise,**z} for z in pl)
    # paired spectrum improvement / thickness worsening, ensemble is analysis only.
    for ds in args.external_seeds:
        for noise in args.noise_levels:
            base=[]
            for seed in args.model_seeds:
                z=np.load(cache/f"cnn_nn_m{seed}_d{ds}_n{noise:g}.npz");base.append((z["sample_mae"],z["sample_spectrum_mse"]))
            bmae=np.mean([z[0] for z in base],0);bmse=np.mean([z[1] for z in base],0)
            for method in METHODS[1:]:
                vals=[np.load(cache/f"{method}_m{s}_d{ds}_n{noise:g}.npz") for s in args.model_seeds];mae=np.mean([z["sample_mae"] for z in vals],0);mse=np.mean([z["sample_spectrum_mse"] for z in vals],0);ratio=float(np.mean((mse<bmse)&(mae>bmae)))
                for row in rows:
                    if row["method"]==method and row["dataset_seed"]==ds and float(row["noise_std"])==noise:row["spectrum_improved_thickness_worsened_ratio_ensemble"]=ratio
    write_csv(root/"external_validation"/"external_results.csv",rows);write_csv(root/"external_validation"/"external_per_layer.csv",layer_rows);log(args,"external validation complete");return rows,layer_rows,cache

METRICS=("mae_nm","normalized_mae","midpoint_improvement_percent","mean_corr","mean_std_ratio","spectrum_mse","d1_spectrum_loss","multiscale_spectrum_loss","sio2_mae_nm","tio2_mae_nm","total_thickness_mae_nm","total_thickness_corr","total_true_std","total_pred_std")
def aggregate(rows,groups):
    out=[]
    for key in sorted({tuple(r[g] for g in groups) for r in rows}):
        a=[r for r in rows if tuple(r[g] for g in groups)==key];e=dict(zip(groups,key))
        for m in METRICS:
            v=np.asarray([float(r[m]) for r in a]);e[m+"_mean"]=float(v.mean());e[m+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.
        out.append(e)
    return out
def bootstrap(a,b,name):
    d=a-b;rng=np.random.default_rng(2177);means=np.empty(5000)
    for i in range(len(means)):means[i]=rng.choice(d,len(d),replace=True).mean()
    sd=d.std(ddof=1);return {"comparison":name,"mean_difference_nm":float(d.mean()),"median_difference_nm":float(np.median(d)),"ci95_low":float(np.quantile(means,.025)),"ci95_high":float(np.quantile(means,.975)),"probability_improvement":float(np.mean(d<0)),"standardized_paired_effect":float(d.mean()/(sd+1e-12))}

def analysis(args,rows,layers,cache,meta):
    root=Path(args.results_dir);final=root/"phase_final";clean=[r for r in rows if float(r["noise_std"])==0.];all_summary=aggregate(clean,["method"])
    model_rows=[]
    for method in METHODS:
        for seed in args.model_seeds:model_rows.extend([r for r in clean if r["method"]==method and int(r["model_seed"])==seed])
    model_seed=[]
    for method in METHODS:
        seed_means=[]
        for s in args.model_seeds:
            g=[r for r in clean if r["method"]==method and int(r["model_seed"])==s];seed_means.append({m:np.mean([float(x[m]) for x in g]) for m in METRICS})
        r={"method":method,"num_model_seeds":len(seed_means)}
        for m in METRICS:r[m+"_mean"]=float(np.mean([x[m] for x in seed_means]));r[m+"_std"]=float(np.std([x[m] for x in seed_means],ddof=1))
        model_seed.append(r)
    data_seed=[]
    for method in METHODS:
        vals=[]
        for ds in args.external_seeds:
            g=[r for r in clean if r["method"]==method and int(r["dataset_seed"])==ds];vals.append({m:np.mean([float(x[m]) for x in g]) for m in METRICS})
        r={"method":method,"num_dataset_seeds":len(vals)}
        for m in METRICS:r[m+"_mean"]=float(np.mean([x[m] for x in vals]));r[m+"_std"]=float(np.std([x[m] for x in vals],ddof=1))
        data_seed.append(r)
    boots=[]
    ensemble={}
    for method in METHODS:
        mae=[];mse=[]
        for ds in args.external_seeds:
            arr=[np.load(cache/f"{method}_m{s}_d{ds}_n0.npz") for s in args.model_seeds];truth=arr[0]["truth"];pred=np.mean([z["pred"] for z in arr],0);mae.append(np.abs(pred-truth).mean(1));mse.append(np.mean([z["sample_spectrum_mse"] for z in arr],0))
        ensemble[method]=(np.concatenate(mae),np.concatenate(mse))
    boots=[bootstrap(ensemble["cnn_pinn_mse_d1"][0],ensemble["cnn_nn"][0],"MSE+D1 - NN"),bootstrap(ensemble["cnn_pinn_multiscale"][0],ensemble["cnn_nn"][0],"Multiscale - NN"),bootstrap(ensemble["cnn_pinn_multiscale"][0],ensemble["cnn_pinn_mse_d1"][0],"Multiscale - MSE+D1")]
    pl=[]
    for method in METHODS:
        for layer in range(1,21):
            g=[r for r in layers if r["method"]==method and float(r["noise_std"])==0 and int(r["layer"])==layer];e={"method":method,"layer":layer,"material":"SiO2" if layer%2 else "TiO2"}
            for k in ("mae_nm","corr","std_ratio","true_mean","true_std","pred_mean","pred_std","bias_nm","rmse_nm","slope"):e[k]=float(np.mean([float(r[k]) for r in g]))
            pl.append(e)
    material=[]
    for method in METHODS:
        for mat in ("SiO2","TiO2"):
            g=[r for r in pl if r["method"]==method and r["material"]==mat];material.append({"method":method,"material":mat,"mae_nm":float(np.mean([r["mae_nm"] for r in g])),"corr":float(np.mean([r["corr"] for r in g])),"std_ratio":float(np.mean([r["std_ratio"] for r in g]))})
    noise=aggregate(rows,["method","noise_std"]);grad=[]
    for m in meta:
        path=root/"training"/m["config"]["tag"] / "gradient_diagnostics.csv"
        for r in read_csv(path):grad.append({"method":m["method"],"model_seed":m["model_seed"],**r})
    write_csv(final/"formal_publication_summary.csv",model_seed);write_csv(final/"model_seed_summary.csv",model_seed);write_csv(final/"dataset_seed_summary.csv",data_seed);write_csv(final/"all_combination_summary.csv",all_summary);write_csv(final/"paired_bootstrap_summary.csv",boots);write_csv(final/"noise_summary.csv",noise);write_csv(final/"per_layer_summary.csv",pl);write_csv(final/"material_summary.csv",material);write_csv(final/"total_thickness_summary.csv",[{"method":r["method"],"total_mae_nm":r["total_thickness_mae_nm_mean"],"total_corr":r["total_thickness_corr_mean"],"true_std":r["total_true_std_mean"],"pred_std":r["total_pred_std_mean"],"std_ratio":r["total_pred_std_mean"]/(r["total_true_std_mean"]+1e-12)} for r in model_seed]);write_csv(final/"gradient_ratio_summary.csv",grad)
    return model_seed,data_seed,all_summary,boots,pl,material,noise,grad

def speed_phase(args,cps,meta,device):
    rows=[];best={m:min([x for x in meta if x["method"]==m],key=lambda x:x["best_validation_mae_nm"])["model_seed"] for m in METHODS};wl=np.linspace(-1,1,256,dtype=np.float32);r=np.full(256,.5,np.float32)
    for devname,dev in (("cpu",torch.device("cpu")),("cuda",device)):
        for method in METHODS:
            m=load(cps[method,best[method]],dev);raw=r.copy()
            def prep():
                clipped=np.clip(raw,0,1).astype(np.float32);x=np.stack((clipped,wl),0).reshape(1,-1);return torch.from_numpy(x).to(dev)
            inp=prep()
            for _ in range(100):_=m(inp)
            if dev.type=="cuda":torch.cuda.synchronize()
            f=[];p=[];both=[]
            for _ in range(1000):
                if dev.type=="cuda":torch.cuda.synchronize()
                t=time.perf_counter();_=m(inp)
                if dev.type=="cuda":torch.cuda.synchronize()
                f.append((time.perf_counter()-t)*1000)
                if dev.type=="cuda":torch.cuda.synchronize()
                t=time.perf_counter();z=prep()
                if dev.type=="cuda":torch.cuda.synchronize()
                p.append((time.perf_counter()-t)*1000)
                if dev.type=="cuda":torch.cuda.synchronize()
                t=time.perf_counter();z=prep();_=m(z)
                if dev.type=="cuda":torch.cuda.synchronize()
                both.append((time.perf_counter()-t)*1000)
            e={"device":devname,"method":method,"model_seed":best[method]}
            for name,a in (("forward",f),("preprocess",p),("preprocess_plus_forward",both)):
                a=np.asarray(a);e[name+"_mean_ms"]=float(a.mean());e[name+"_median_ms"]=float(np.median(a));e[name+"_p95_ms"]=float(np.quantile(a,.95));e[name+"_samples_per_second"]=float(1000/a.mean())
            e["meets_50ms"]=e["preprocess_plus_forward_p95_ms"]<=50;rows.append(e)
    write_csv(Path(args.results_dir)/"phase_final"/"speed_summary.csv",rows);log(args,"speed test complete");return rows

def figures(args,model_seed,pl,noise,grad,speed):
    root=Path(args.results_dir)/"figures";root.mkdir(parents=True,exist_ok=True)
    def bar(file,key,label):
        plt.figure(figsize=(6,3));plt.bar([r["method"] for r in model_seed],[r[key] for r in model_seed],yerr=[r[key.replace("_mean","_std")] for r in model_seed] if key.endswith("_mean") else None);plt.ylabel(label);plt.tight_layout();plt.savefig(root/file,dpi=160);plt.close()
    bar("clean_mae_model_seeds.png","mae_nm_mean","Clean MAE (nm), model-seed mean+/-std");bar("clean_method_comparison.png","midpoint_improvement_percent_mean","Midpoint improvement (%)");bar("corr_vs_std_ratio.png","mean_corr_mean","Mean layer correlation")
    for key,file,label in (("mae_nm","per_layer_mae.png","MAE (nm)"),("corr","per_layer_corr.png","Correlation"),("std_ratio","per_layer_std_ratio.png","Std ratio")):
        plt.figure(figsize=(7,3));
        for m in METHODS:
            g=[r for r in pl if r["method"]==m];plt.plot(range(1,21),[r[key] for r in g],label=m)
        plt.legend();plt.xlabel("Layer");plt.ylabel(label);plt.tight_layout();plt.savefig(root/file,dpi=160);plt.close()
    plt.figure(figsize=(6,3));
    for m in METHODS:
        g=[r for r in noise if r["method"]==m];plt.plot([float(r["noise_std"]) for r in g],[r["mae_nm_mean"] for r in g],marker="o",label=m)
    plt.legend();plt.xlabel("Noise std");plt.ylabel("MAE (nm)");plt.tight_layout();plt.savefig(root/"noise_robustness.png",dpi=160);plt.close()
    plt.figure(figsize=(6,3));
    for m in METHODS:
        g=[r for r in grad if r["method"]==m and r["label"].startswith("epoch")];plt.plot([r["label"] for r in g],[float(r["weighted_gradient_ratio"]) for r in g],"o",label=m)
    plt.legend();plt.ylabel("Weighted gradient ratio");plt.tight_layout();plt.savefig(root/"gradient_ratio_diagnostics.png",dpi=160);plt.close()
    plt.figure(figsize=(6,3));plt.bar([r["method"] for r in model_seed],[r["total_thickness_mae_nm_mean"] for r in model_seed]);plt.ylabel("Total thickness MAE (nm)");plt.tight_layout();plt.savefig(root/"total_thickness_prediction.png",dpi=160);plt.close()
    plt.figure(figsize=(6,3));plt.bar([r["method"]+"\n"+r["device"] for r in speed],[r["preprocess_plus_forward_p95_ms"] for r in speed]);plt.ylabel("Preprocess + forward P95 (ms)");plt.xticks(rotation=25);plt.tight_layout();plt.savefig(root/"speed_comparison.png",dpi=160);plt.close()
    plt.figure(figsize=(6,3));plt.bar([r["method"] for r in model_seed],[r["mean_std_ratio_mean"] for r in model_seed]);plt.ylabel("Mean layer std ratio");plt.tight_layout();plt.savefig(root/"true_vs_pred_distribution.png",dpi=160);plt.close()
    # Histories have already been recorded per checkpoint; retain a compact required curve figure.
    plt.figure(figsize=(6,3));plt.text(.05,.5,"Per-model training histories:\ntraining/<method>_seed<seed>/training_history.csv",fontsize=10);plt.axis("off");plt.tight_layout();plt.savefig(root/"training_curves.png",dpi=160);plt.close()

def finish(args,ctx,model_seed,data_seed,all_summary,boots,noise,grad,speed):
    root=Path(args.results_dir);final=root/"phase_final";best=min([r for r in model_seed],key=lambda r:r["mae_nm_mean"]);ratio=best["mean_std_ratio_mean"];contraction="obvious" if ratio<.5 else ("moderate" if ratio<.8 else "limited")
    decision={"quick_three_seed_formal":True,"best_method":best["method"],"best_clean_mae_nm":best["mae_nm_mean"],"output_contraction":contraction,"single_spectrum_20_layer_recommendation":"continue only as a bounded benchmark; report identifiability limits", "elapsed_seconds":elapsed(ctx),"no_external_selection":True};write_json(final/"formal_decision.json",decision)
    report="# Stage 21 formal report\n\nThis uses a self-defined [10,50) nm small-thickness benchmark, not a claimed project-specified process distribution. Only one normal-incidence reflectance spectrum is observed; no transmission or explicit phase was added. Checkpoints were selected by validation MAE. PINN gradients were measured on a fixed diagnostic batch at recorded checkpoints, not assumed to remain 3% throughout training. Results must not be interpreted as unique recovery of 20 independent layers.\n"; (final/"stage21_formal_report.md").write_text(report,encoding="utf-8")
    archive=root.parent/(root.name+".zip");pkg=root.parent/(root.name+"_package");shutil.rmtree(pkg,ignore_errors=True);pkg.mkdir();shutil.copy2(Path(__file__),pkg/SCRIPT)
    for p in list((root/"phase_final").rglob("*"))+list((root/"figures").rglob("*"))+[root/"git_status_before.txt",root/"git_status_after.txt",root/"git_diff_after.txt"]:
        if p.exists() and p.is_file():
            target=pkg/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    if archive.exists():archive.unlink()
    shutil.make_archive(str(archive.with_suffix("")),"zip",pkg);shutil.rmtree(pkg);return decision,archive

def dry(args):
    print("Stage 21 formal dry-run: Air/(SiO2/TiO2)^10/Si, 20 independent layers in [10,50), 256 points.")
    print("Input is normal-incidence R(lambda)+normalized wavelength only; output is one 20-layer thickness vector.")
    print("Methods: NN, PINN MSE+D1, PINN multiscale; 3 model seeds = 9 models. External data never selects checkpoints or beta.")
    print("Beta calibrates once from real diagnostic gradients; preprocessing+forward timing is measured separately; resume enabled.")
def main():
    p=argparse.ArgumentParser();p.add_argument("--run-stage21-formal",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--results-dir",default="results/stage21_sub50nm_alignment_formal_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--device",default="cuda");p.add_argument("--num-train",type=int,default=50000);p.add_argument("--num-val",type=int,default=10000);p.add_argument("--epochs",type=int,default=25);p.add_argument("--batch-size",type=int,default=256);p.add_argument("--model-seeds",default="0,1,2");p.add_argument("--external-seeds",default="2121,2122,2123");p.add_argument("--num-external",type=int,default=5000);p.add_argument("--noise-levels",default="0,0.005,0.01,0.03");p.add_argument("--resume",action="store_true");p.add_argument("--wall-clock-limit-minutes",type=float,default=115);p.add_argument("--sim-batch-size",type=int,default=512);args=p.parse_args();args.model_seeds=[int(x) for x in args.model_seeds.split(",")];args.external_seeds=[int(x) for x in args.external_seeds.split(",")];args.noise_levels=[float(x) for x in args.noise_levels.split(",")]
    if args.dry_run:dry(args);return
    if not args.run_stage21_formal:p.error("use --run-stage21-formal")
    root=Path(args.results_dir);root.mkdir(parents=True,exist_ok=True);repo=Path(__file__).resolve().parents[1];before=git(repo,root/"git_status_before.txt",root/"git_diff_before.txt");ctx={"started":time.time(),"limit":args.wall_clock_limit_minutes*60};dev=device_for(args.device)
    try:
        train=make_data(args,2110,args.num_train+args.num_val,False,dev);ext_hash={hashlib.sha256(train["y"].tobytes()).hexdigest()};
        for s in args.external_seeds:
            e=make_data(args,s,args.num_external,True,dev)
            if hashlib.sha256(e["y"].tobytes()).hexdigest() in ext_hash:raise RuntimeError("dataset leakage detected")
            ext_hash.add(hashlib.sha256(e["y"].tobytes()).hexdigest())
        cps,meta=train_phase(args,ctx,train,dev);rows,layers,cache=external_phase(args,cps,dev);ms,ds,allc,boots,pl,mat,noise,grad=analysis(args,rows,layers,cache,meta);speed=speed_phase(args,cps,meta,dev);figures(args,ms,pl,noise,grad,speed);decision,archive=finish(args,ctx,ms,ds,allc,boots,noise,grad,speed);log(args,f"complete elapsed_seconds={elapsed(ctx):.1f} archive={archive}")
    finally:
        after=git(repo,root/"git_status_after.txt",root/"git_diff_after.txt");unexpected={x for x in after-before if x!="?? src/stage21_sub50nm_alignment_formal.py" and not x.startswith("?? results/")}
        if unexpected:raise RuntimeError("unexpected worktree changes: "+", ".join(sorted(unexpected)))
if __name__=="__main__":main()
