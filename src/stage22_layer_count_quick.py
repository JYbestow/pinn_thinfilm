"""Stage 22 quick layer-count diagnostic: direct single-spectrum inversion only."""
import argparse,csv,hashlib,json,shutil,subprocess,time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

SCRIPT="stage22_layer_count_quick.py"; METHODS=("cnn_nn","cnn_pinn_mse_d1");LOWER,UPPER=10.,50.
def csvw(path,rows):
 rows=list(rows)
 if not rows:return
 ks=list(rows[0]);[ks.extend(k for k in r if k not in ks) for r in rows];Path(path).parent.mkdir(parents=True,exist_ok=True)
 with Path(path).open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=ks);w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256();h.update(Path(p).read_bytes());return h.hexdigest()
def hobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
def seed(s):np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
def dev(v):return torch.device("cuda" if v=="cuda" and torch.cuda.is_available() else "cpu")
def elapsed(c):return time.time()-c["start"]
def log(a,s):
 print(s,flush=True)
 with (Path(a.results_dir)/"run.log").open("a",encoding="utf-8") as f:f.write(f"{time.strftime('%H:%M:%S')} {s}\n")
def git(repo,path):
 s=subprocess.run(["git","status","--short"],cwd=repo,text=True,capture_output=True).stdout;d=subprocess.run(["git","diff","--name-only"],cwd=repo,text=True,capture_output=True).stdout;Path(path).write_text(s+"\n-- diff --\n"+d,encoding="utf-8");return set(s.splitlines())
def profiles(a,n,d):
 ns=argparse.Namespace(num_points=256,wavelength_min=400.,wavelength_max=900.,material_dir=a.material_dir);return s13.material_profiles(ns,n,d)
def data(a,n,sd,num,external,d):
 root=Path(a.results_dir)/"cache";root.mkdir(parents=True,exist_ok=True);cfg={"layers":n,"seed":sd,"num":num,"external":external,"range":[10.,50.],"points":256,"materials":{x:sha(Path(a.material_dir)/x) for x in ("SiO2.txt","TiO2-Rutile.txt","Si.txt")}};base=root/f"{n}_{sd}_{hobj(cfg)}";npz=base.with_suffix('.npz');js=base.with_suffix('.json')
 if a.resume and npz.exists() and js.exists() and json.loads(js.read_text())["config"]==cfg:
  with np.load(npz) as z:return {k:z[k] for k in z.files}
 wl,nl,_,_=profiles(a,n,d);rng=np.random.default_rng(sd);y=rng.uniform(10,50,(num,n)).astype(np.float32);r=np.empty((num,256),np.float32);p=torch.stack(nl)
 for st in range(0,num,512):
  with torch.no_grad():r[st:st+512]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[st:st+512]).to(d),p).cpu().numpy()
 w=(2*(wl.cpu().numpy()-400)/500-1).astype(np.float32);x=np.stack((r,np.broadcast_to(w,r.shape)),1);out={"x":x.astype(np.float32),"r":r,"y":y}
 if not external:out["tr"],out["va"]=np.arange(a.num_train),np.arange(a.num_train,a.num_train+a.num_val)
 np.savez_compressed(npz,**out);js.write_text(json.dumps({"config":cfg,"thickness_hash":hashlib.sha256(y.tobytes()).hexdigest(),"spectrum_hash":hashlib.sha256(r.tobytes()).hexdigest()}));return out
def loader(dat,idx,batch,shuffle,s):
 g=torch.Generator().manual_seed(s);return DataLoader(TensorDataset(torch.from_numpy(dat["x"][idx].reshape(len(idx),-1)),torch.from_numpy((dat["y"][idx]-10)/40),torch.from_numpy(dat["r"][idx])),batch_size=batch,shuffle=shuffle,generator=g if shuffle else None)
def norm(x):return 10+40*x
def gnorm(gs):return torch.sqrt(sum((x.detach()**2).sum() for x in gs if x is not None))
def pred(m,x,d):
 m.eval();o=[]
 with torch.no_grad():
  for st in range(0,len(x),512):o.append(m(torch.from_numpy(x[st:st+512].reshape(min(512,len(x)-st),-1)).float().to(d)).cpu().numpy())
 return norm(np.concatenate(o))
def recon(a,n,predv,d):
 wl,nl,_,_=profiles(a,n,d);pp=torch.stack(nl);out=[]
 for st in range(0,len(predv),512):
  with torch.no_grad():out.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(predv[st:st+512]).to(d),pp).cpu().numpy())
 return np.concatenate(out)
def metric(a,n,p,t,r,d):
 rr=recon(a,n,p,d);e=np.abs(p-t);per=[];cs=[];ss=[]
 for i in range(n):
  st,sp=np.std(t[:,i]),np.std(p[:,i]);c=float(np.corrcoef(t[:,i],p[:,i])[0,1]) if st>1e-10 and sp>1e-10 else 0.;cs.append(c);ss.append(sp/(st+1e-12));per.append({"layer":i+1,"material":"SiO2" if i%2==0 else "TiO2","mae_nm":float(e[:,i].mean()),"corr":c,"std_ratio":ss[-1]})
 d1=float(np.mean((np.diff(rr,axis=1)-np.diff(r,axis=1))**2));mse=float(np.mean((rr-r)**2));tot_t=t.sum(1);tot_p=p.sum(1);tc=float(np.corrcoef(tot_t,tot_p)[0,1])
 return {"mae_nm":float(e.mean()),"normalized_mae":float(e.mean()/40),"midpoint_improvement_percent":float(100*(1-e.mean()/10)),"mean_corr":float(np.mean(cs)),"mean_std_ratio":float(np.mean(ss)),"sio2_mae_nm":float(e[:,::2].mean()),"tio2_mae_nm":float(e[:,1::2].mean()),"total_thickness_mae_nm":float(np.abs(tot_p-tot_t).mean()),"total_thickness_corr":tc,"spectrum_mse":mse,"d1_spectrum_loss":d1},per,e.mean(1),((rr-r)**2).mean(1)
def train(a,ctx,dat,n,method,s,d):
 root=Path(a.results_dir)/"training"/f"n{n}_{method}_s{s}";root.mkdir(parents=True,exist_ok=True);cp=root/"checkpoint.pt";mf=root/"manifest.json";cfg={"n":n,"method":method,"seed":s,"epochs":a.epochs,"batch":a.batch_size,"range":[10,50],"architecture":"Stage13CNN"}
 if a.resume and cp.exists() and mf.exists() and json.loads(mf.read_text())["config"]==cfg:return cp,json.loads(mf.read_text())
 if elapsed(ctx)>25*60:raise RuntimeError("wall guard prevented new model")
 seed(s);m=s13.Stage13CNN(2,256,n).to(d);op=torch.optim.Adam(m.parameters(),lr=1e-3);tr=loader(dat,dat["tr"],a.batch_size,True,s);diag=next(iter(loader(dat,dat["tr"][:128],128,False,s)));wl,nl,_,_=profiles(a,n,d);pp=torch.stack(nl);beta=0;refs=None;best=1e9;be=0;hist=[]
 for ep in range(a.epochs):
  if elapsed(ctx)>29*60:break
  if method!="cnn_nn" and ep==1:
   x,y,r=[z.to(d).float() for z in diag];m.eval();q=m(x);tl=((q-y)**2).mean();raw=s13.raw_physics_components(reflectance_normal_incidence_torch(wl,norm(q),pp),r);refs=s13.make_component_references(raw);pl,_=s13.normalized_physics_loss("mse_d1",raw,refs);ps=[v for v in m.parameters() if v.requires_grad];beta=float(torch.clamp(.03*gnorm(torch.autograd.grad(tl,ps,retain_graph=True,allow_unused=True))/(gnorm(torch.autograd.grad(pl,ps,allow_unused=True))+1e-12),1e-4,.5))
  active=0 if method=="cnn_nn" or ep==0 else (.5*beta if ep==1 else beta);m.train()
  for x,y,r in tr:
   x,y,r=x.to(d).float(),y.to(d).float(),r.to(d).float();op.zero_grad();q=m(x);tl=((q-y)**2).mean();pl=torch.zeros((),device=d)
   if active:pl,_=s13.normalized_physics_loss("mse_d1",s13.raw_physics_components(reflectance_normal_incidence_torch(wl,norm(q),pp),r),refs)
   (tl+active*pl).backward();op.step()
  vm,_,_,_=metric(a,n,pred(m,dat["x"][dat["va"]],d),dat["y"][dat["va"]],dat["r"][dat["va"]],d);hist.append({"epoch":ep+1,"active_beta":active,"val_mae_nm":vm["mae_nm"]})
  if vm["mae_nm"]<best:best=vm["mae_nm"];be=ep+1;torch.save({"model":m.state_dict(),"beta":beta},cp)
 csvw(root/"training_history.csv",hist);meta={"config":cfg,"best_validation_mae_nm":best,"best_epoch":be,"calibrated_beta":beta,"parameter_count":sum(x.numel() for x in m.parameters())};mf.write_text(json.dumps(meta,indent=2));return cp,meta
def load(cp,n,d):
 z=torch.load(cp,map_location=d);m=s13.Stage13CNN(2,256,n).to(d);m.load_state_dict(z["model"]);m.eval();return m
def dry(a):print("Stage22 dry-run: 6/10/20 layers, [10,50), normal-incidence R only, NN and MSE+D1, seeds 0/1: 12 models. No T/phase/TFNN/test optimization.")
def main():
 p=argparse.ArgumentParser();p.add_argument("--run-stage22-quick",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--results-dir",default="results/stage22_layer_count_quick_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--device",default="cuda");p.add_argument("--layer-counts",default="6,10,20");p.add_argument("--num-train",type=int,default=15000);p.add_argument("--num-val",type=int,default=3000);p.add_argument("--num-external",type=int,default=3000);p.add_argument("--epochs",type=int,default=12);p.add_argument("--batch-size",type=int,default=256);p.add_argument("--model-seeds",default="0,1");p.add_argument("--external-seed",type=int,default=2231);p.add_argument("--resume",action="store_true");p.add_argument("--wall-clock-limit-minutes",type=float,default=32);a=p.parse_args();a.layers=[int(x) for x in a.layer_counts.split(',')];a.seeds=[int(x) for x in a.model_seeds.split(',')]
 if a.dry_run:dry(a);return
 if not a.run_stage22_quick:p.error("use --run-stage22-quick")
 root=Path(a.results_dir);root.mkdir(parents=True,exist_ok=True);repo=Path(__file__).resolve().parents[1];before=git(repo,root/"git_status_before.txt");ctx={"start":time.time()};d=dev(a.device);seeds={6:2206,10:2210,20:2220};cps={};metas=[]
 try:
  for n in a.layers:
   dat=data(a,n,seeds[n],a.num_train+a.num_val,False,d)
   for method in METHODS:
    for s in a.seeds:
     cp,meta=train(a,ctx,dat,n,method,s,d);cps[n,method,s]=cp;metas.append({"layers":n,"method":method,"model_seed":s,**meta})
  log(a,"12 models processed")
  rows=[];pls=[];store={}
  for n in a.layers:
   ex=data(a,n,a.external_seed+n, a.num_external,True,d)
   for method in METHODS:
    for s in a.seeds:
     pp=pred(load(cps[n,method,s],n,d),ex["x"],d);mm,pl,ma,se=metric(a,n,pp,ex["y"],ex["r"],d);rows.append({"layers":n,"method":method,"model_seed":s,**mm});pls.extend({"layers":n,"method":method,"model_seed":s,**x} for x in pl);store[n,method,s]=(ma,se)
  for n in a.layers:
   bma=np.mean([store[n,"cnn_nn",s][0] for s in a.seeds],0);bse=np.mean([store[n,"cnn_nn",s][1] for s in a.seeds],0)
   ma=np.mean([store[n,"cnn_pinn_mse_d1",s][0] for s in a.seeds],0);se=np.mean([store[n,"cnn_pinn_mse_d1",s][1] for s in a.seeds],0);ratio=float(np.mean((se<bse)&(ma>bma)))
   for r in rows:
    if r["layers"]==n and r["method"]=="cnn_pinn_mse_d1":r["spectrum_improved_thickness_worsened_ratio"]=ratio
  final=root/"phase_final";summary=[]
  for n in a.layers:
   for method in METHODS:
    g=[r for r in rows if r["layers"]==n and r["method"]==method];e={"layers":n,"method":method,"num_model_seeds":len(g)}
    for k in ("mae_nm","normalized_mae","midpoint_improvement_percent","mean_corr","mean_std_ratio","sio2_mae_nm","tio2_mae_nm","total_thickness_mae_nm","total_thickness_corr","spectrum_mse","d1_spectrum_loss"):
     v=np.array([r[k] for r in g]);e[k+"_mean"]=float(v.mean());e[k+"_std"]=float(v.std(ddof=1))
    summary.append(e)
  per=[]
  for n in a.layers:
   for method in METHODS:
    for i in range(1,n+1):
     g=[r for r in pls if r["layers"]==n and r["method"]==method and r["layer"]==i];per.append({"layers":n,"method":method,"layer":i,"material":"SiO2" if i%2 else "TiO2","mae_nm":float(np.mean([r["mae_nm"] for r in g])),"corr":float(np.mean([r["corr"] for r in g])),"std_ratio":float(np.mean([r["std_ratio"] for r in g]))})
  csvw(final/"layer_count_quick_summary.csv",summary);csvw(final/"model_seed_summary.csv",rows);csvw(final/"per_layer_summary.csv",per);csvw(final/"total_thickness_summary.csv",[{"layers":r["layers"],"method":r["method"],"total_mae_nm":r["total_thickness_mae_nm_mean"],"total_corr":r["total_thickness_corr_mean"]} for r in summary]);decision={"quick_two_seed":True,"night_formal_recommended":any(r["layers"]==6 and r["mean_corr_mean"]>=.7 and r["mean_std_ratio_mean"]>=.7 and r["mae_nm_mean"]<9 for r in summary)};(final/"quick_decision.json").write_text(json.dumps(decision,indent=2));(final/"stage22_layer_count_quick_report.md").write_text("# Stage 22 quick report\n\nSingle normal-incidence reflectance only; two model seeds are a quick diagnostic, not formal stability evidence.\n")
  for key,file,label in (("mae_nm_mean","mae_vs_layer_count.png","MAE (nm)"),("mean_corr_mean","corr_vs_layer_count.png","Mean corr"),("mean_std_ratio_mean","std_ratio_vs_layer_count.png","Mean std ratio")):
   plt.figure(figsize=(6,3));
   for m in METHODS:
    g=[r for r in summary if r["method"]==m];plt.plot([r["layers"] for r in g],[r[key] for r in g],marker='o',label=m)
   plt.legend();plt.xlabel("Independent layers");plt.ylabel(label);plt.tight_layout();plt.savefig(root/file,dpi=160);plt.close()
  plt.figure(figsize=(6,3));plt.bar([f"{r['layers']}\n{r['method']}" for r in summary],[r["total_thickness_mae_nm_mean"] for r in summary]);plt.ylabel("Total thickness MAE (nm)");plt.tight_layout();plt.savefig(root/"total_vs_per_layer.png",dpi=160);plt.close()
  gains=[]
  for n in a.layers:gains.append(next(r for r in summary if r["layers"]==n and r["method"]=="cnn_pinn_mse_d1")["mae_nm_mean"]-next(r for r in summary if r["layers"]==n and r["method"]=="cnn_nn")["mae_nm_mean"])
  plt.figure(figsize=(5,3));plt.bar(a.layers,gains);plt.ylabel("PINN - NN MAE (nm)");plt.tight_layout();plt.savefig(root/"pinn_gain_vs_layer_count.png",dpi=160);plt.close()
  pkg=root.parent/(root.name+"_package");shutil.rmtree(pkg,ignore_errors=True);pkg.mkdir();shutil.copy2(Path(__file__),pkg/SCRIPT)
  for pth in list(final.rglob('*'))+[root/"git_status_before.txt"]:
   if pth.is_file():q=pkg/pth.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(pth,q)
  after=git(repo,root/"git_status_after.txt");shutil.copy2(root/"git_status_after.txt",pkg/"git_status_after.txt");arch=root.parent/(root.name+".zip");arch.unlink() if arch.exists() else None;shutil.make_archive(str(arch.with_suffix('')),'zip',pkg);shutil.rmtree(pkg);log(a,f"complete elapsed={elapsed(ctx):.1f}s")
 finally:
  after=git(repo,root/"git_status_after.txt");bad={x for x in after-before if x!="?? src/stage22_layer_count_quick.py" and not x.startswith("?? results/")}
  if bad:raise RuntimeError("unexpected changes: "+str(bad))
if __name__=="__main__":main()
