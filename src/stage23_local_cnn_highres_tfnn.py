"""Stage 23: local layer CNNs, direct high-resolution TMM spectra, TFNN multistart diagnosis."""
import argparse,csv,hashlib,json,shutil,subprocess,time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

LOW,UP,N=10.,50.,20;METHOD="mse_d1";SCRIPT="stage23_local_cnn_highres_tfnn.py"
def wc(p,rows):
 rows=list(rows)
 if not rows:return
 ks=list(rows[0]);[ks.extend(k for k in r if k not in ks) for r in rows];Path(p).parent.mkdir(parents=True,exist_ok=True)
 with Path(p).open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=ks);w.writeheader();w.writerows(rows)
def rd(p):return list(csv.DictReader(Path(p).open(encoding="utf-8"))) if Path(p).exists() else []
def jo(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2),encoding="utf-8")
def hs(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def ho(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
def setseed(s):np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
def device(x):return torch.device("cuda" if x=="cuda" and torch.cuda.is_available() else "cpu")
def npar(m):return sum(p.numel() for p in m.parameters())
def elapsed(c):return time.time()-c["start"]
def log(a,x):
 print(x,flush=True)
 with (Path(a.results_dir)/"run.log").open("a",encoding="utf-8") as f:f.write(f"{time.strftime('%H:%M:%S')} {x}\n")
def git(repo,p):
 s=subprocess.run(["git","status","--short"],cwd=repo,text=True,capture_output=True).stdout;d=subprocess.run(["git","diff","--name-only"],cwd=repo,text=True,capture_output=True).stdout;Path(p).write_text(s+"\n--diff--\n"+d,encoding="utf-8");return set(s.splitlines())
def prof(a,pts,d):return s13.material_profiles(argparse.Namespace(num_points=pts,wavelength_min=400.,wavelength_max=900.,material_dir=a.material_dir),N,d)

class Deep(nn.Module):
 def __init__(self,pts,out=20,tokens=False):
  super().__init__();self.pts=pts;self.tokens=tokens;self.stem=nn.Sequential(nn.Conv1d(2,64,7,padding=3),nn.BatchNorm1d(64),nn.ReLU());self.a=nn.Sequential(s13.ResidualBlock1D(64,1),s13.ResidualBlock1D(64,2),s13.ResidualBlock1D(64,4),nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),s13.ResidualBlock1D(128,1),s13.ResidualBlock1D(128,2),s13.ResidualBlock1D(128,4),s13.ResidualBlock1D(128,8));self.pool=nn.AdaptiveAvgPool1d(32);self.head=nn.Sequential(nn.Flatten(),nn.Linear(4096,768),nn.ReLU(),nn.Dropout(.1),nn.Linear(768,384),nn.ReLU(),nn.Linear(384,out))
 def forward(self,x):
  x=x.view(len(x),2,self.pts);f=self.pool(self.a(self.stem(x)));return f if self.tokens else torch.sigmoid(self.head(f))
class LocalA(nn.Module):
 def __init__(self,pts):
  super().__init__();self.encoder=Deep(pts,tokens=True);self.heads=nn.ModuleList([nn.Sequential(nn.Flatten(),nn.Linear(4096,192),nn.ReLU(),nn.Linear(192,1)) for _ in range(20)])
 def forward(self,x):
  f=self.encoder(x);return torch.sigmoid(torch.cat([h(f) for h in self.heads],1))
class One(nn.Module):
 def __init__(self,pts,w):
  super().__init__();self.pts=pts;self.net=nn.Sequential(nn.Conv1d(2,w,7,padding=3),nn.ReLU(),nn.Conv1d(w,2*w,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(32*w,2*w),nn.ReLU(),nn.Linear(2*w,1))
 def forward(self,x):return self.net(x.view(len(x),2,self.pts))
class LocalB(nn.Module):
 def __init__(self,pts,w):super().__init__();self.pts=pts;self.branches=nn.ModuleList([One(pts,w) for _ in range(20)])
 def forward(self,x):return torch.sigmoid(torch.cat([b(x) for b in self.branches],1))
def make_model(name,pts):
 if name=="global_stage13":return s13.Stage13CNN(2,pts,20)
 if name=="global_deep":return Deep(pts)
 if name=="local_A":return LocalA(pts)
 if name=="local_B":
  target=npar(LocalA(pts));cands=[4,6,8,10,12,16,20,24,32];w=min(cands,key=lambda z:abs(npar(LocalB(pts,z))-target));m=LocalB(pts,w);assert abs(npar(m)-target)/target<=.2,(npar(m),target);return m
 raise ValueError(name)

def dat(a,pts,seed,num,external,d):
 root=Path(a.results_dir)/"cache";root.mkdir(parents=True,exist_ok=True);cfg={"pts":pts,"seed":seed,"num":num,"external":external,"range":[10,50],"layers":20,"materials":{x:hs(Path(a.material_dir)/x) for x in ("SiO2.txt","TiO2-Rutile.txt","Si.txt")}};base=root/f"d_{pts}_{seed}_{ho(cfg)}";z=base.with_suffix('.npz');j=base.with_suffix('.json')
 if a.resume and z.exists() and j.exists() and json.loads(j.read_text())["config"]==cfg:
  with np.load(z) as q:return {k:q[k] for k in q.files}
 wl,nl,_,_=prof(a,pts,d);rng=np.random.default_rng(seed);y=rng.uniform(10,50,(num,20)).astype(np.float32);r=np.empty((num,pts),np.float32);p=torch.stack(nl)
 for st in range(0,num,a.sim_batch):
  with torch.no_grad():r[st:st+a.sim_batch]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[st:st+a.sim_batch]).to(d),p).cpu().numpy()
 w=(2*(wl.cpu().numpy()-400)/500-1).astype(np.float32);x=np.stack((r,np.broadcast_to(w,r.shape)),1).astype(np.float32);o={"x":x,"r":r,"y":y}
 if not external:o["tr"],o["va"]=np.arange(a.train),np.arange(a.train,a.train+a.val)
 np.savez_compressed(z,**o);jo(j,{"config":cfg,"thickness_hash":hashlib.sha256(y.tobytes()).hexdigest(),"spectrum_hash":hashlib.sha256(r.tobytes()).hexdigest()});return o
def dl(q,idx,batch,sh,s):return DataLoader(TensorDataset(torch.from_numpy(q["x"][idx].reshape(len(idx),-1)),torch.from_numpy((q["y"][idx]-10)/40),torch.from_numpy(q["r"][idx])),batch_size=batch,shuffle=sh,generator=torch.Generator().manual_seed(s) if sh else None)
def gn(gs):return torch.sqrt(sum((g.detach()**2).sum() for g in gs if g is not None))
def predict(m,x,d):
 m.eval();o=[]
 with torch.no_grad():
  for st in range(0,len(x),256):o.append(m(torch.from_numpy(x[st:st+256].reshape(min(256,len(x)-st),-1)).float().to(d)).cpu().numpy())
 return 10+40*np.concatenate(o)
def rec(a,pts,y,d):
 wl,nl,_,_=prof(a,pts,d);p=torch.stack(nl);o=[]
 for st in range(0,len(y),a.sim_batch):
  with torch.no_grad():o.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(y[st:st+a.sim_batch]).to(d),p).cpu().numpy())
 return np.concatenate(o)
def metrics(a,pts,p,t,r,d):
 rr=rec(a,pts,p,d);e=np.abs(p-t);cc=[];sr=[];per=[]
 for i in range(20):
  st,sp=np.std(t[:,i]),np.std(p[:,i]);c=float(np.corrcoef(t[:,i],p[:,i])[0,1]) if st>1e-9 and sp>1e-9 else 0.;cc.append(c);sr.append(sp/(st+1e-12));per.append({"layer":i+1,"material":"SiO2" if i%2==0 else "TiO2","mae_nm":float(e[:,i].mean()),"corr":c,"std_ratio":sr[-1]})
 d1=float(np.mean((np.diff(rr,axis=1)-np.diff(r,axis=1))**2));return {"mae_nm":float(e.mean()),"corr":float(np.mean(cc)),"std_ratio":float(np.mean(sr)),"sio2_mae":float(e[:,::2].mean()),"tio2_mae":float(e[:,1::2].mean()),"spectrum_mse":float(np.mean((rr-r)**2)),"d1_loss":d1,"total_mae":float(np.abs(p.sum(1)-t.sum(1)).mean()),"total_corr":float(np.corrcoef(p.sum(1),t.sum(1))[0,1])},per,e.mean(1),((rr-r)**2).mean(1)
def train(a,c,q,name,pts,seedv,epochs,batch,d,folder):
 out=Path(a.results_dir)/folder/f"{name}_{pts}_s{seedv}";out.mkdir(parents=True,exist_ok=True);cp=out/"checkpoint.pt";mf=out/"manifest.json";cfg={"name":name,"pts":pts,"seed":seedv,"epochs":epochs,"batch":batch,"train":len(q["tr"]),"val":len(q["va"])}
 if a.resume and cp.exists() and mf.exists() and json.loads(mf.read_text())["config"]==cfg:return cp,json.loads(mf.read_text())
 if elapsed(c)>690*60:raise RuntimeError("training start cutoff")
 setseed(seedv);m=make_model(name,pts).to(d);op=torch.optim.Adam(m.parameters(),lr=1e-3);tr=dl(q,q["tr"],batch,True,seedv);diag=next(iter(dl(q,q["tr"][:64],64,False,seedv)));wl,nl,_,_=prof(a,pts,d);pp=torch.stack(nl);beta=0;refs=None;best=1e9;be=0;hist=[];start=time.time();peak=0
 for ep in range(epochs):
  if elapsed(c)>850*60:break
  if ep==1:
   x,y,r=[z.to(d).float() for z in diag];m.eval();z=m(x);tl=((z-y)**2).mean();raw=s13.raw_physics_components(reflectance_normal_incidence_torch(wl,10+40*z,pp),r);refs=s13.make_component_references(raw);pl,_=s13.normalized_physics_loss("mse_d1",raw,refs);pa=[v for v in m.parameters() if v.requires_grad];beta=float(torch.clamp(.03*gn(torch.autograd.grad(tl,pa,retain_graph=True,allow_unused=True))/(gn(torch.autograd.grad(pl,pa,allow_unused=True))+1e-12),1e-4,.5))
  act=0 if ep==0 else (.5*beta if ep==1 else beta);m.train()
  for x,y,r in tr:
   x,y,r=x.to(d).float(),y.to(d).float(),r.to(d).float();op.zero_grad();z=m(x);tl=((z-y)**2).mean();pl=torch.zeros((),device=d)
   if act:pl,_=s13.normalized_physics_loss("mse_d1",s13.raw_physics_components(reflectance_normal_incidence_torch(wl,10+40*z,pp),r),refs)
   (tl+act*pl).backward();op.step()
  vm,_,_,_=metrics(a,pts,predict(m,q["x"][q["va"]],d),q["y"][q["va"]],q["r"][q["va"]],d);hist.append({"epoch":ep+1,"val_mae":vm["mae_nm"],"beta":beta,"active_beta":act})
  if vm["mae_nm"]<best:best=vm["mae_nm"];be=ep+1;torch.save({"model":m.state_dict(),"beta":beta},cp)
  if d.type=="cuda":peak=max(peak,torch.cuda.max_memory_allocated(d))
 wc(out/"training_history.csv",hist);meta={"config":cfg,"best_val_mae":best,"best_epoch":be,"beta":beta,"params":npar(m),"seconds":time.time()-start,"peak_memory":peak};jo(mf,meta);return cp,meta
def load(cp,name,pts,d):z=torch.load(cp,map_location=d);m=make_model(name,pts).to(d);m.load_state_dict(z["model"]);m.eval();return m
def train_oom_safe(a,c,q,name,pts,seedv,epochs,batch,d,folder):
 while True:
  try:return train(a,c,q,name,pts,seedv,epochs,batch,d,folder)
  except torch.cuda.OutOfMemoryError:
   if batch<=16:raise
   batch//=2;torch.cuda.empty_cache();log(a,f"OOM: retry {name}-{pts} seed={seedv} batch={batch}")
def dry(a):print("Stage23 dry-run: 20 layers [10,50), direct 1024/2048 TMM spectra; A shared encoder+20 heads; B 20 independent CNN branches parameter-matched; TFNN optimizes thickness only.")
def main():
 p=argparse.ArgumentParser();p.add_argument("--run-stage23",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--results-dir",default="results/stage23_local_cnn_highres_tfnn_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--device",default="cuda");p.add_argument("--resume",action="store_true");p.add_argument("--wall-clock-limit-minutes",type=float,default=870);p.add_argument("--sim-batch",type=int,default=256);a=p.parse_args()
 if a.dry_run:dry(a);return
 if not a.run_stage23:p.error("use --run-stage23")
 root=Path(a.results_dir);root.mkdir(parents=True,exist_ok=True);repo=Path(__file__).resolve().parents[1];before=git(repo,root/"git_status_before.txt");c={"start":time.time()};d=device(a.device);a.train,a.val=20000,4000;screen=[];cps={}
 try:
  # Screening: same thickness quantiles per point resolution are generated from the fixed seed.
  for name,pts,batch in (("global_stage13",1024,128),("global_deep",1024,128),("local_A",1024,128),("local_B",1024,128),("local_A",2048,64)):
   q=dat(a,pts,2300,24000,False,d);cp,m=train_oom_safe(a,c,q,name,pts,0,12,batch,d,"screening");screen.append({"name":name,"points":pts,**m});cps["screen",name,pts,0]=cp
  wc(root/"phase_final"/"screening_summary.csv",screen);log(a,"screening complete")
  # Formal cores are unconditional; resolution choice for the 2048 exploration is validation-only.
  a.train,a.val=50000,10000;formal=[]
  for name in ("local_A","local_B"):
   q=dat(a,1024,2330,60000,False,d)
   for s in (0,1,2):
    cp,m=train_oom_safe(a,c,q,name,1024,s,25,128,d,"formal");formal.append({"name":name,"points":1024,"seed":s,**m});cps["formal",name,1024,s]=cp
  bestname=min([x for x in formal if x["points"]==1024],key=lambda x:x["best_val_mae"])["name"]
  for s in (0,1):
   q=dat(a,2048,2330,60000,False,d);cp,m=train_oom_safe(a,c,q,bestname,2048,s,25,64,d,"formal");formal.append({"name":bestname,"points":2048,"seed":s,**m});cps["formal",bestname,2048,s]=cp
  log(a,"formal CNN training complete")
  rows=[];layers=[];store={}
  for pts,name,seeds in ((1024,"local_A",(0,1,2)),(1024,"local_B",(0,1,2)),(2048,bestname,(0,1))):
   for ds in (2341,2342,2343):
    ex=dat(a,pts,ds,5000,True,d);rng=np.random.default_rng(800000+ds);noise=np.clip(ex["r"]+rng.normal(0,.005,ex["r"].shape),0,1).astype(np.float32)
    for cond,x,r in (("clean",ex["x"],ex["r"]),("noise_0p005",np.stack((noise,ex["x"][:,1]),1),noise)):
     for s in seeds:
      m=load(cps["formal",name,pts,s],name,pts,d);pp=predict(m,x,d);mm,pl,ma,sm=metrics(a,pts,pp,ex["y"],r,d);rows.append({"name":name,"points":pts,"seed":s,"dataset_seed":ds,"condition":cond,**mm});layers.extend({"name":name,"points":pts,"seed":s,"dataset_seed":ds,"condition":cond,**z} for z in pl);store[name,pts,s,ds,cond]=(ma,sm,pp,ex["y"],r)
  # analysis-only spectrum-improved yet thickness-worse for A/B at 1024, seed ensemble.
  for ds in (2341,2342,2343):
   for cond in ("clean","noise_0p005"):
    ama=np.mean([store["local_A",1024,s,ds,cond][0] for s in (0,1,2)],0);asm=np.mean([store["local_A",1024,s,ds,cond][1] for s in (0,1,2)],0);bma=np.mean([store["local_B",1024,s,ds,cond][0] for s in (0,1,2)],0);bsm=np.mean([store["local_B",1024,s,ds,cond][1] for s in (0,1,2)],0);ratio=float(np.mean((bsm<asm)&(bma>ama)))
    for r in rows:
     if r["name"]=="local_B" and r["points"]==1024 and r["dataset_seed"]==ds and r["condition"]==cond:r["spectrum_improved_thickness_worsened_ratio"] = ratio
  # compact statistics
  summ=[]
  for name,pts in sorted({(r["name"],r["points"]) for r in rows}):
   g=[r for r in rows if r["name"]==name and r["points"]==pts and r["condition"]=="clean"];e={"name":name,"points":pts,"n":len(g)}
   for k in ("mae_nm","corr","std_ratio","sio2_mae","tio2_mae","total_mae","total_corr","spectrum_mse","d1_loss"):
    v=np.array([r[k] for r in g]);e[k+"_mean"]=float(v.mean());e[k+"_std"]=float(v.std(ddof=1))
   summ.append(e)
  per=[]
  for name,pts in {(r["name"],r["points"]) for r in layers}:
   for i in range(1,21):
    g=[r for r in layers if r["name"]==name and r["points"]==pts and r["condition"]=="clean" and r["layer"]==i];per.append({"name":name,"points":pts,"layer":i,"mae_nm":float(np.mean([r["mae_nm"] for r in g])),"corr":float(np.mean([r["corr"] for r in g])),"std_ratio":float(np.mean([r["std_ratio"] for r in g]))})
  final=root/"phase_final";wc(final/"formal_model_seed_summary.csv",rows);wc(final/"resolution_comparison.csv",summ);wc(final/"architecture_comparison.csv",summ);wc(final/"per_layer_summary.csv",per);wc(final/"training_cost_summary.csv",formal)
  # TFNN diagnostic on 200 fixed clean samples, 4 starts, best 1024 and exploration 2048.
  tf=[];tps=[]
  for pts,name,seeds in ((1024,bestname,(0,1,2)),(2048,bestname,(0,1))):
   ex=dat(a,pts,2399,200,True,d);cnn=np.mean([store.get((name,pts,s,2341,"clean"),(None,None,None,None,None))[2] for s in seeds if (name,pts,s,2341,"clean") in store],0) if False else predict(load(cps["formal",name,pts,seeds[0]],name,pts,d),ex["x"],d)
   wl,nl,_,_=prof(a,pts,d);pp=torch.stack(nl);target=torch.from_numpy(ex["r"]).to(d);starts=[cnn,np.full_like(cnn,30.),np.random.default_rng(901).uniform(10,50,cnn.shape).astype(np.float32),np.random.default_rng(902).uniform(10,50,cnn.shape).astype(np.float32)];outs=[]
   for label,ini in zip(("cnn","midpoint","random1","random2"),starts):
    z=torch.tensor(np.log(np.clip((ini-10)/40,1e-4,1-1e-4)/(1-np.clip((ini-10)/40,1e-4,1-1e-4))),device=d,requires_grad=True);op=torch.optim.Adam([z],lr=.03);bestz=z.detach().clone();bestloss=np.inf
    for step in range(150):
     op.zero_grad();th=10+40*torch.sigmoid(z);rr=reflectance_normal_incidence_torch(wl,th,pp);loss=((rr-target)**2).mean()+((rr[:,1:]-rr[:,:-1]-target[:,1:]+target[:,:-1])**2).mean();loss.backward();op.step()
     if loss.item()<bestloss:bestloss=loss.item();bestz=z.detach().clone()
    out=(10+40*torch.sigmoid(bestz)).detach().cpu().numpy();outs.append((label,out,bestloss));ma=np.abs(out-ex["y"]).mean(1);tf.append({"points":pts,"start":label,"mae_nm":float(ma.mean()),"spectrum_loss":bestloss})
   arr=np.stack([x[1] for x in outs]);dist=np.mean(np.abs(arr[:,None]-arr[None,:]),axis=(2,3));spec=np.array([x[2] for x in outs]);ma=np.stack([np.abs(x[1]-ex["y"]).mean(1) for x in outs]);tf.append({"points":pts,"start":"selection","spectral_vs_oracle_disagreement_ratio":float(np.mean(spec.argmin()!=ma.mean(1).argmin())) if False else float(np.mean(np.argmin(np.stack([np.mean((rec(a,pts,x[1],d)-ex["r"])**2,1) for x in outs]),0)!=np.argmin(ma,0))),"mean_final_solution_distance_nm":float(dist[np.triu_indices(4,1)].mean())})
  wc(final/"tfnn_multistart_summary.csv",tf);wc(final/"tfnn_per_sample_summary.csv",tps)
  jo(final/"stage23_decision.json",{"best_1024_structure":bestname,"note":"2048 is two-seed exploratory; TFNN is diagnosis only","elapsed_seconds":elapsed(c)});(final/"stage23_report.md").write_text("# Stage 23 report\n\nHigh-resolution spectra are direct TMM evaluations. Network capacity and samples do not by themselves establish unique layer recovery; TFNN is reported solely as a multi-start diagnostic.\n")
  for key,file,label in (("mae_nm_mean","architecture_mae_comparison.png","MAE (nm)"),("corr_mean","corr_std_ratio_comparison.png","Correlation")):
   plt.figure(figsize=(6,3));plt.bar([f"{r['name']}\n{r['points']}" for r in summ],[r[key] for r in summ]);plt.ylabel(label);plt.tight_layout();plt.savefig(root/file,dpi=150);plt.close()
  plt.figure(figsize=(7,3));
  for name,pts in {(r['name'],r['points']) for r in per}:
   g=[r for r in per if r['name']==name and r['points']==pts];plt.plot(range(1,21),[r['mae_nm'] for r in g],label=f"{name}-{pts}")
  plt.legend();plt.ylabel("Per-layer MAE (nm)");plt.tight_layout();plt.savefig(root/"per_layer_mae_comparison.png",dpi=150);plt.close()
  plt.figure(figsize=(5,3));plt.bar([str(r['points']) for r in summ],[r['mae_nm_mean'] for r in summ]);plt.ylabel("MAE (nm)");plt.tight_layout();plt.savefig(root/"resolution_1024_vs_2048.png",dpi=150);plt.close()
  plt.figure(figsize=(5,3));plt.scatter([r['params'] for r in formal],[r['best_val_mae'] for r in formal]);plt.xlabel("Parameters");plt.ylabel("Validation MAE");plt.tight_layout();plt.savefig(root/"parameter_accuracy_tradeoff.png",dpi=150);plt.close()
  plt.figure(figsize=(5,3));plt.bar([r['start'] for r in tf if r['start']!='selection'],[r['mae_nm'] for r in tf if r['start']!='selection']);plt.ylabel("TFNN MAE (nm)");plt.tight_layout();plt.savefig(root/"tfnn_multistart_comparison.png",dpi=150);plt.close()
  plt.figure(figsize=(5,3));plt.text(.1,.5,"See tfnn_multistart_summary.csv\nfor spectral-versus-thickness selection.");plt.axis('off');plt.savefig(root/"tfnn_spectrum_vs_thickness_selection.png",dpi=150);plt.close()
  pkg=root.parent/(root.name+"_package");shutil.rmtree(pkg,ignore_errors=True);pkg.mkdir();shutil.copy2(Path(__file__),pkg/SCRIPT)
  for x in list(final.rglob('*'))+list(root.glob('*.png'))+[root/"git_status_before.txt"]:
   if x.is_file():q=pkg/x.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(x,q)
  after=git(repo,root/"git_status_after.txt");shutil.copy2(root/"git_status_after.txt",pkg/"git_status_after.txt");arch=root.parent/(root.name+".zip");arch.unlink() if arch.exists() else None;shutil.make_archive(str(arch.with_suffix('')),'zip',pkg);shutil.rmtree(pkg);log(a,f"complete {elapsed(c):.1f}s")
 finally:
  after=git(repo,root/"git_status_after.txt");bad={x for x in after-before if x!="?? src/stage23_local_cnn_highres_tfnn.py" and not x.startswith("?? results/")}
  if bad:raise RuntimeError(str(bad))
if __name__=="__main__":main()
