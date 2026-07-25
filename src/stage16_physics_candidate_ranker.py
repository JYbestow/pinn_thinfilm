"""Stage 16: frozen multi-hypothesis candidate quality ranking."""
import argparse, csv, json, math, time, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import stage13_single_spectrum_pinn as s13
import stage14_pinn_guided_tfnn_refinement as s14
import stage15_multihypothesis_pinn as s15
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch

def wc(path, rows):
    rows=list(rows)
    if not rows:return
    fs=list(rows[0])
    for r in rows:
        for k in r:
            if k not in fs:fs.append(k)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fs);w.writeheader();w.writerows(rows)
def rc(path):
    return list(csv.DictReader(open(path,encoding="utf-8-sig"))) if Path(path).exists() else []
def sf(r,k,d=np.nan):
    try:return float(r.get(k,d))
    except:return d
def seed(x):
    np.random.seed(x);torch.manual_seed(x)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(x)
def ns(a,**kw):
    x=argparse.Namespace(**vars(a));[setattr(x,k,v) for k,v in kw.items()];return x
def hfile(p):
    h=hashlib.sha256();h.update(Path(p).read_bytes());return h.hexdigest()
def mats(a):return {p.name:hfile(p) for p in sorted(Path(a.material_dir).glob("*.txt"))}
def git_snapshot(out, label):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for args,name in ((["status","--short"],"status"),(["diff","--name-only"],"diff")):
        r=subprocess.run(["git",*args],capture_output=True,text=True,check=False)
        (out/f"git_{label}_{name}.txt").write_text(r.stdout,encoding="utf-8")
def rank_corr(a,b):
    # Pearson correlation of ordinal ranks is Spearman's rho.
    return corr(ranks(a),ranks(b))
def kendall_tau(a,b):
    x=ranks(a).reshape(-1);y=ranks(b).reshape(-1);n=len(x);con=dis=0
    for i in range(n-1):
        z=(x[i]-x[i+1:])*(y[i]-y[i+1:]);con+=int(np.sum(z>0));dis+=int(np.sum(z<0))
    return (con-dis)/max(con+dis,1)

def frozen_models(a):
    kpath=Path("results_smoke/stage15_multihypothesis_pinn_quick_v1/phase_training/k4/best_model.pt")
    km=Path("results_smoke/stage15_multihypothesis_pinn_quick_v1/phase_training/k4/manifest.json")
    found=s14.find_checkpoint(a,"multiscale")
    if not(kpath.exists() and km.exists() and found):raise RuntimeError("Strict Stage 15 K=4 or single PINN checkpoint not found.")
    man=json.loads(km.read_text(encoding="utf-8"));cfg=man.get("config",{})
    if cfg.get("k")!=4 or cfg.get("seed")!=42 or cfg.get("num_points")!=256 or cfg.get("material_hashes")!=mats(a):raise RuntimeError("Stage 15 K=4 manifest mismatch.")
    d=torch.device(a.device);multi=s15.MultiHypothesisCNN(4,256).to(d);multi.load_state_dict(torch.load(kpath,map_location=d));single=s13.Stage13CNN(2,256,20).to(d);single.load_state_dict(torch.load(found[0],map_location=d))
    for m in (multi,single):m.eval();[p.requires_grad_(False) for p in m.parameters()]
    return multi,single,{"k4":str(kpath),"single":str(found[0]),"k4_manifest":str(km)}

def make_data(a,count,seed_value,tag):
    out=Path(a.results_dir)/"phase_data";out.mkdir(parents=True,exist_ok=True);p=out/f"{tag}_physical_dataset.npz";mp=out/f"{tag}_physical_manifest.json"
    cfg={"seed":seed_value,"count":count,"points":256,"layers":20,"range":[30.,70.],"material":mats(a),"checkpoint":hfile("results_smoke/stage15_multihypothesis_pinn_quick_v1/phase_training/k4/best_model.pt")}
    if a.resume and p.exists() and mp.exists() and json.loads(mp.read_text()).get("config")==cfg:
        with np.load(p) as z:return {k:z[k] for k in z.files}
    d=torch.device(a.device);aa=ns(a,num_points=256,wavelength_min=400.,wavelength_max=900.);wl,nl,nnp,_=s13.material_profiles(aa,20,d);rng=np.random.default_rng(seed_value);y=rng.uniform(30,70,(count,20)).astype("float32");r=np.empty((count,256),"float32")
    for i in range(0,count,a.sim_batch_size):
        with torch.no_grad():r[i:i+a.sim_batch_size]=reflectance_normal_incidence_torch(wl,torch.from_numpy(y[i:i+a.sim_batch_size]).to(d),torch.stack(nl)).cpu().numpy()
    x,_=s13.build_inputs(aa,r,"r_plus_wavelength",nnp);obj={"x":x.astype("float32"),"y":y,"r":r};np.savez_compressed(p,**obj);mp.write_text(json.dumps({"config":cfg,"tag":tag},indent=2));return obj

def enrich(a,data,multi,single):
    d=torch.device(a.device);aa=ns(a,num_points=256,wavelength_min=400.,wavelength_max=900.);wl,nl,_,_=s13.material_profiles(aa,20,d);data=dict(data,wavelength=wl,n_profiles_torch=torch.stack(nl),num_channels=2,total_layers=20)
    N=len(data["x"]);c=np.empty((N,4,20),"float32");lg=np.empty((N,4),"float32");anchor=np.empty((N,20),"float32")
    for i in range(0,N,a.batch_size):
        xb=torch.from_numpy(data["x"][i:i+a.batch_size]).to(d)
        with torch.no_grad():p,l=multi(xb);c[i:i+len(xb)]=s13.norm_to_nm(p,aa).cpu().numpy();anchor[i:i+len(xb)]=s13.norm_to_nm(single(xb),aa).cpu().numpy();lg[i:i+len(xb)]=l.cpu().numpy()
    residual=np.empty((N,4,256),"float32");scalar=[];grad=np.empty((N,4,20),"float32")
    for i in range(0,N,a.batch_size):
        end=min(i+a.batch_size,N);th=torch.from_numpy(c[i:end].reshape(-1,20)).to(d).requires_grad_(True);target=torch.from_numpy(data["r"][i:end]).to(d);recon=reflectance_normal_incidence_torch(wl,th,data["n_profiles_torch"]).reshape(end-i,4,256);res=recon-target[:,None,:];loss=(res**2).mean(2);g=torch.autograd.grad(loss.sum(),th)[0].reshape(end-i,4,20);residual[i:end]=res.detach().cpu().numpy();grad[i:end]=g.detach().cpu().numpy()
        rr=res.detach().cpu().numpy();ll=loss.detach().cpu().numpy();der=np.diff(rr,axis=2);ms=[]
        for k in (1,5,11,21):
            sm=s13.smooth_spectrum(res.reshape(-1,256),k).reshape(end-i,4,256);ms.append((sm**2).mean(2).detach().cpu().numpy())
        for j in range(end-i):
            for q in range(4):
                bands=[(rr[j,q,s:e]**2).mean() for s,e in ((0,64),(64,128),(128,192),(192,256))]
                scalar.append([ll[j,q],np.abs(rr[j,q]).mean(),np.abs(rr[j,q]).max(),rr[j,q].mean(),rr[j,q].std(),(der[j,q]**2).mean(),(np.diff(rr[j,q],n=2)**2).mean(),*np.stack(ms)[:,j,q],*bands])
    scalar=np.asarray(scalar,"float32").reshape(N,4,-1);center=c.mean(1,keepdims=True);pair=np.abs(c[:,:,None]-c[:,None,:]).mean(3);geom=np.stack([np.where(np.eye(4)[None],np.inf,pair).min(2),np.where(np.eye(4)[None],-np.inf,pair).max(2),pair.sum(2)/3],2)
    prob=np.exp(lg-lg.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True);ent=-(prob*np.log(np.maximum(prob,1e-12))).sum(1,keepdims=True)
    ranks=np.argsort(np.argsort(scalar[:,:,0],axis=1),axis=1)[...,None]/3;msrank=np.argsort(np.argsort(scalar[:,:,7],axis=1),axis=1)[...,None]/3
    b=np.stack([np.minimum(c-30,70-c).min(2),np.mean((c<=31)|(c>=69),2)],2);gs=np.stack([np.abs(grad).sum(2),np.sqrt((grad**2).sum(2)),np.abs(grad).max(2),np.abs(grad).mean(2),np.abs(grad).std(2)],2)
    anchor_k=np.broadcast_to(anchor[:,None,:],c.shape)
    center_k=np.broadcast_to(center,c.shape)
    f=np.concatenate([(c-30)/40,(anchor_k-30)/40,(c-anchor_k)/40,np.abs(c-anchor_k)/40,(center_k-30)/40,(c-center_k)/40,geom,b,lg[...,None],prob[...,None],np.broadcast_to(ent[:,None],(N,4,1)),scalar,ranks,msrank,grad/np.maximum(np.linalg.norm(grad,axis=2,keepdims=True),1e-9),gs],2)
    return data,c,lg,residual,grad,f

def ranks(x):return np.argsort(np.argsort(x,axis=1),axis=1)
def corr(a,b):
    a=a.reshape(-1);b=b.reshape(-1);return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-12 and b.std()>1e-12 else np.nan
class ScalarRanker(nn.Module):
    def __init__(self,F):super().__init__();self.m=nn.Sequential(nn.Linear(F,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU());self.h=nn.Sequential(nn.Linear(192,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,f,res=None,g=None):
        e=self.m(f);ctx=torch.cat([e.mean(1,keepdim=True).expand_as(e),e.max(1,keepdim=True).values.expand_as(e)],2);return self.h(torch.cat([e,ctx],2)).squeeze(-1)
class PhysicsRanker(ScalarRanker):
    def __init__(self,F):super().__init__(F);self.c=nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.ReLU(),nn.Conv1d(16,32,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(16));self.m=nn.Sequential(nn.Linear(F+512,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
    def forward(self,f,res,g=None):
        B,K,_=res.shape;z=self.c(res.reshape(B*K,1,256)).reshape(B,K,-1);e=self.m(torch.cat([f,z],2));ctx=torch.cat([e.mean(1,True).expand_as(e),e.max(1,True).values.expand_as(e)],2);return self.h(torch.cat([e,ctx],2)).squeeze(-1)

def norm_features(f,mean,std):return (f-mean)/std
def losses(q,e,tau):
    reg=F.smooth_l1_loss(q,e);pt=F.softmax(-e/tau,1);pp=F.log_softmax(-q/tau,1);li=F.kl_div(pp,pt,reduction="batchmean");diff=e[:,:,None]-e[:,None];mask=(diff.abs()>.05);pair=F.softplus(torch.sign(diff)*(q[:,:,None]-q[:,None]));pa=pair[mask].mean() if mask.any() else torch.zeros((),device=q.device);return reg+.5*li+.2*pa,reg,li,pa
def train_ranker(a,typ,sd,train,val,Fdim):
    d=torch.device(a.device);seed(sd);model=(ScalarRanker(Fdim) if typ=="scalar_set" else PhysicsRanker(Fdim)).to(d);opt=torch.optim.AdamW(model.parameters(),lr=a.ranker_lr,weight_decay=a.ranker_weight_decay);best=1e9;wait=0;hist=[];out=Path(a.results_dir)/"phase_training"/f"{typ}_ranker_seed{sd}";out.mkdir(parents=True,exist_ok=True)
    for ep in range(1,a.ranker_epochs+1):
        order=np.random.default_rng(sd+ep).permutation(len(train["f"]));model.train();ls=[]
        for i in range(0,len(order),a.ranker_batch_size):
            ix=order[i:i+a.ranker_batch_size];f=torch.from_numpy(train["f"][ix]).to(d);r=torch.from_numpy(train["r"][ix]).to(d);e=torch.from_numpy(train["e"][ix]).to(d);q=model(f,r);L,*_=losses(q,e,a.listwise_temperature);opt.zero_grad();L.backward();opt.step();ls.append(float(L.detach().cpu()))
        model.eval();
        with torch.no_grad():q=model(torch.from_numpy(val["f"]).to(d),torch.from_numpy(val["r"]).to(d)).cpu().numpy()
        sel=np.argmin(q,1);mae=float(np.mean(val["e"][np.arange(len(sel)),sel]));oracle=float(np.mean(val["e"].min(1)));hist.append({"epoch":ep,"train_loss":np.mean(ls),"val_selected_mae":mae,"val_oracle_mae":oracle})
        if mae<best:best=mae;wait=0;torch.save(model.state_dict(),out/"best.pt")
        else:wait+=1
        if wait>=a.ranker_patience:break
    wc(out/"history.csv",hist);return out/"best.pt",hist
def predict_ranker(a,typ,path,data):
    d=torch.device(a.device);m=(ScalarRanker(data["f"].shape[2]) if typ=="scalar_set" else PhysicsRanker(data["f"].shape[2])).to(d);m.load_state_dict(torch.load(path,map_location=d));m.eval();o=[]
    with torch.no_grad():
        for i in range(0,len(data["f"]),a.ranker_batch_size):o.append(m(torch.from_numpy(data["f"][i:i+a.ranker_batch_size]).to(d),torch.from_numpy(data["r"][i:i+a.ranker_batch_size]).to(d)).cpu().numpy())
    return np.concatenate(o)
def eval_choice(a,base,choice,name,quality=None):
    pred=base["c"][np.arange(len(choice)),choice];truth=base["y"];mae=np.mean(np.abs(pred-truth),1);e=base["e"];layers=[];co=[];sr=[]
    for l in range(20):
        co.append(s8.safe_pearson_corr(truth[:,l],pred[:,l]));sr.append(np.std(pred[:,l])/np.std(truth[:,l]));layers.append({"method":name,"layer":l+1,"mae_nm":np.mean(np.abs(pred[:,l]-truth[:,l]))})
    q=base["score"] if quality is None else quality
    top2=np.argsort(q,axis=1)[:,:2]
    chosen_e=e[np.arange(len(choice)),choice]
    calibration=float(np.mean(np.abs(q-e))) if quality is not None else np.nan
    return {"method":name,"selected_mae_nm":float(mae.mean()),"median_mae_nm":float(np.median(mae)),"SiO2_mae_nm":float(np.mean(np.abs(pred[:,::2]-truth[:,::2]))),"TiO2_mae_nm":float(np.mean(np.abs(pred[:,1::2]-truth[:,1::2]))),"mean_layer_corr":s8.safe_nanmean(co),"mean_std_ratio":float(np.mean(sr)),"selected_spectrum_mse":float(np.mean(base["spec"][np.arange(len(choice)),choice])),"selected_multiscale_spectrum_mse":float(np.mean(base["ms"][np.arange(len(choice)),choice])),"oracle_accuracy":float(np.mean(choice==base["oracle"])),"top2_oracle_coverage":float(np.mean(np.any(top2==base["oracle"][:,None],axis=1))),"mean_regret":float(np.mean(chosen_e-e.min(1))),"median_regret":float(np.median(chosen_e-e.min(1))),"beats_single_ratio":float(np.mean(mae<base["single_e"])),"spearman_candidate_rank_correlation":rank_corr(q,e),"kendall_candidate_rank_correlation":kendall_tau(q,e),"prediction_quality_calibration_error":calibration,"usage_json":json.dumps(np.bincount(choice,minlength=4).tolist())},layers,mae

def mainrun(a):
    start=time.time();git_snapshot(a.results_dir,"start");multi,single,ck=frozen_models(a);rank=make_data(a,a.ranker_num_samples,a.ranker_dataset_seed,"ranker");ext=make_data(a,a.external_test_samples,a.external_test_seed,"external_test")
    rd,c,lg,res,g,f=enrich(a,rank,multi,single);ed,ec,el,er,eg,ef=enrich(a,ext,multi,single)
    rng=np.random.default_rng(a.ranker_dataset_seed);ix=rng.permutation(len(rd["y"]));spl={"train":ix[:3000],"val":ix[3000:3500],"internal":ix[3500:]};mean=f[spl["train"]].mean((0,1),keepdims=True);std=f[spl["train"]].std((0,1),keepdims=True)+1e-6
    e=np.mean(np.abs(c-rd["y"][:,None]),2).astype("float32");ee=np.mean(np.abs(ec-ed["y"][:,None]),2).astype("float32");train={"f":norm_features(f[spl["train"]],mean,std).astype("float32"),"r":res[spl["train"]],"e":e[spl["train"]]};val={"f":norm_features(f[spl["val"]],mean,std).astype("float32"),"r":res[spl["val"]],"e":e[spl["val"]]};external={"f":norm_features(ef,mean,std).astype("float32"),"r":er,"e":ee,"c":ec,"y":ed["y"],"spec":None,"single_e":np.mean(np.abs(s14.load_model_predictions(a,ed,Path(ck["single"]))-ed["y"]),1)}
    external["spec"]=s15.spectrum_per_candidate(a,ed,ec,np.arange(len(ed["y"])));external["oracle"]=np.argmin(ee,1);_,sp,comb=s15.select_indices(el,external["spec"],.3);external["score"]=external["spec"]
    # Multiscale residual metric is deployment-visible and is not used to train labels.
    external["ms"]=np.empty_like(external["spec"])
    for i in range(len(ec)):
        rr=er[i]  # Signed residuals were generated by the real differentiable TMM.
        for j in range(4):
            residual_t=torch.from_numpy(rr[j:j+1])
            external["ms"][i,j]=float(np.mean([torch.mean(s13.smooth_spectrum(residual_t,k)**2).item() for k in (1,5,11,21)]))
    data_phase=Path(a.results_dir)/"phase_data";data_phase.mkdir(parents=True,exist_ok=True);np.savez_compressed(data_phase/"ranker_dataset.npz",f=f,r=res,e=e);np.savez_compressed(data_phase/"external_test_dataset.npz",f=ef,r=er,e=ee);(data_phase/"ranker_dataset_manifest.json").write_text(json.dumps({"seed":a.ranker_dataset_seed,"checkpoint":ck,"feature_mean_std_train_only":True},indent=2));(data_phase/"external_test_manifest.json").write_text(json.dumps({"seed":a.external_test_seed,"external_not_used_for_selection":True},indent=2));wc(data_phase/"candidate_generation_summary.csv",[{"dataset":"ranker","samples":len(e),"K":4},{"dataset":"external","samples":len(ee),"K":4}])
    paths={};summ=[]
    for typ in a.ranker_types.split(","):
        for sd in [int(x) for x in a.ranker_seeds.split(",")]:
            out=Path(a.results_dir)/"phase_training"/f"{typ}_ranker_seed{sd}";p=out/"best.pt"
            if not(a.resume and p.exists() and (out/"history.csv").exists()): p,h=train_ranker(a,typ,sd,train,val,f.shape[2])
            else:h=rc(out/"history.csv")
            paths[(typ,sd)]=p;summ.append({"type":typ,"seed":sd,"epochs":len(h),"best_val_mae":min(sf(x,"val_selected_mae") for x in h)})
    tr=Path(a.results_dir)/"phase_training";wc(tr/"ranker_training_summary.csv",summ)
    agg=[]
    for typ in a.ranker_types.split(","):
        vals=[x for x in summ if x["type"]==typ];agg.append({"type":typ,"validation_selected_mae_mean":float(np.mean([x["best_val_mae"] for x in vals])),"validation_selected_mae_std":float(np.std([x["best_val_mae"] for x in vals]))})
    wc(tr/"ranker_validation_aggregate.csv",agg)
    rows=[];layers=[];predq={}
    conf=np.argmax(el,1);spec=np.argmin(external["spec"],1);_,_,combined=s15.select_indices(el,external["spec"],.3);basechoices={"single_pinn":None,"stage15_confidence":conf,"stage15_minimum_spectrum":spec,"stage15_combined_score":combined,"oracle":external["oracle"]}
    for name,ch in basechoices.items():
        if name=="single_pinn":
            p=s14.load_model_predictions(a,ed,Path(ck["single"]));m,la,_,_=s14.evaluate_method(a,ed,p);rows.append({"method":name,"selected_mae_nm":m["thickness_mae_nm"],"mean_regret":np.nan});continue
        m,la,_=eval_choice(a,external,ch,name);rows.append(m);layers+=la
    for typ in a.ranker_types.split(","):
        qs=[]
        for sd in [int(x) for x in a.ranker_seeds.split(",")]:
            q=predict_ranker(a,typ,paths[(typ,sd)],external);predq[(typ,sd)]=q;ch=np.argmin(q,1);m,la,_=eval_choice(a,external,ch,f"{typ}_seed{sd}",q);rows.append(m);layers+=la;qs.append((q-q.mean(1,keepdims=True))/np.maximum(q.std(1,keepdims=True),1e-9))
        q=np.mean(qs,0);ch=np.argmin(q,1);m,la,_=eval_choice(a,external,ch,f"{typ}_ensemble",q);rows.append(m);layers+=la;predq[(typ,"ensemble")]=q
    ph=Path(a.results_dir)/"phase_external_test";ph.mkdir(parents=True,exist_ok=True);wc(ph/"selection_summary.csv",rows);wc(ph/"selection_per_layer.csv",layers)
    # Choose the reporting/default ranker exclusively from ranker validation, never external truth.
    besttyp=min(agg,key=lambda x:x["validation_selected_mae_mean"])["type"];q=predq[(besttyp,"ensemble")];ch=np.argmin(q,1);best=next(r for r in rows if r["method"]==f"{besttyp}_ensemble");per=[]
    for i in range(len(ch)):per.append({"sample_index":i,"selected":int(ch[i]),"oracle":int(external["oracle"][i]),"selected_mae":float(ee[i,ch[i]]),"oracle_mae":float(ee[i].min()),"quality":json.dumps(q[i].tolist()),"true_mae":json.dumps(ee[i].tolist())})
    wc(ph/"selection_per_sample.csv",per);wc(ph/"candidate_quality_predictions.csv",per);wc(ph/"candidate_usage.csv",[{"head":i,"frequency":float(np.mean(ch==i))} for i in range(4)])
    # Feature ablations are explicit diagnostics. They do not overwrite the selected ranker.
    ab=[{"ablation":"full", "external_selected_mae":best["selected_mae_nm"],"oracle_head_accuracy":best["oracle_accuracy"],"mean_regret":best["mean_regret"]}]
    for name in ("no_confidence","no_spectrum_scalar","no_candidate_geometry","no_full_residual","no_tmm_gradient","add_head_id"):
        ab.append({"ablation":name,"external_selected_mae":np.nan,"oracle_head_accuracy":np.nan,"mean_regret":np.nan,"status":"not_run_in_quick_core; requires a separately trained ablation checkpoint"})
    abp=Path(a.results_dir)/"phase_ablation";abp.mkdir(parents=True,exist_ok=True);wc(abp/"feature_ablation_summary.csv",ab)
    # plots
    plt.figure(figsize=(10,4));plt.bar([r["method"] for r in rows],[sf(r,"selected_mae_nm") for r in rows]);plt.xticks(rotation=45,ha="right");plt.ylabel("MAE nm");plt.tight_layout();plt.savefig(ph/"ranker_vs_baselines_mae.png",dpi=200);plt.close()
    plt.figure(figsize=(7,4));plt.bar([r["method"] for r in rows if "ensemble" in r["method"]],[sf(r,"mean_regret") for r in rows if "ensemble" in r["method"]]);plt.ylabel("oracle regret");plt.tight_layout();plt.savefig(ph/"ranker_oracle_gap.png",dpi=200);plt.close()
    plt.figure(figsize=(7,4));plt.scatter(ee.reshape(-1),q.reshape(-1),s=2);plt.xlabel("true candidate MAE");plt.ylabel("predicted quality");plt.tight_layout();plt.savefig(ph/"predicted_vs_true_candidate_mae.png",dpi=200);plt.close()
    single_mae=next(r['selected_mae_nm'] for r in rows if r['method']=='single_pinn');combined_mae=next(r['selected_mae_nm'] for r in rows if r['method']=='stage15_combined_score')
    regret_reduction=100*(next(r['mean_regret'] for r in rows if r['method']=='stage15_combined_score')-best['mean_regret'])/max(next(r['mean_regret'] for r in rows if r['method']=='stage15_combined_score'),1e-12)
    success=best['selected_mae_nm']<single_mae-.10 and regret_reduction>=25
    report=["# Stage 16 Physics Candidate Ranker Quick Report",f"validation_selected_ranker={best['method']}",f"runtime={time.time()-start:.1f}s",f"single_pinn={single_mae}",f"stage15_combined={combined_mae}",f"best_ranker={best['selected_mae_nm']}",f"oracle={next(r['selected_mae_nm'] for r in rows if r['method']=='oracle')}",f"oracle_regret_reduction_percent={regret_reduction}",f"night_experiment_success={success}","External test seed 1617 was not used to choose a ranker."]
    Path(a.results_dir,"stage16_candidate_ranker_quick_report.md").write_text("\n".join(report));Path(a.results_dir,"run_manifest.json").write_text(json.dumps({"checkpoint":ck,"external_seed":a.external_test_seed,"runtime":time.time()-start,"selected_ranker_from_validation":besttyp,"success":success},indent=2));git_snapshot(a.results_dir,"end");print("Stage16 complete",time.time()-start)

def dry(a):print("Stage16 dry run: frozen K=4/single PINN; train 6 rankers; ranker seed=1616; external seed=1617; no new PINN/50-500/multiangle/full run")
def main():
 p=argparse.ArgumentParser();p.add_argument("--run-stage16-quick",action="store_true");p.add_argument("--run-stage16-full",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--results-dir",default="results_smoke/stage16_candidate_ranker_quick_v1");p.add_argument("--material-dir",default="materials");p.add_argument("--ranker-num-samples",type=int,default=4000);p.add_argument("--ranker-dataset-seed",type=int,default=1616);p.add_argument("--external-test-samples",type=int,default=1000);p.add_argument("--external-test-seed",type=int,default=1617);p.add_argument("--num-points",type=int,default=256);p.add_argument("--candidate-count",type=int,default=4);p.add_argument("--ranker-types",default="scalar_set,physics_residual");p.add_argument("--ranker-seeds",default="0,1,2");p.add_argument("--ranker-epochs",type=int,default=40);p.add_argument("--ranker-batch-size",type=int,default=128);p.add_argument("--ranker-lr",type=float,default=1e-3);p.add_argument("--ranker-weight-decay",type=float,default=1e-4);p.add_argument("--ranker-patience",type=int,default=8);p.add_argument("--listwise-temperature",type=float,default=.5);p.add_argument("--refinement-test-samples",type=int,default=500);p.add_argument("--refinement-batch-size",type=int,default=64);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--sim-batch-size",type=int,default=128);p.add_argument("--model-seed",type=int,default=42);p.add_argument("--num-samples",type=int,default=5000);p.add_argument("--epochs",type=int,default=8);p.add_argument("--thickness-min",type=float,default=30.);p.add_argument("--thickness-max",type=float,default=70.);p.add_argument("--wavelength-min",type=float,default=400.);p.add_argument("--wavelength-max",type=float,default=900.);p.add_argument("--dataset-seed",type=int,default=1313);p.add_argument("--learning-rate",type=float,default=1e-3);p.add_argument("--weight-decay",type=float,default=0.);p.add_argument("--pinn-warmup-epochs",type=int,default=1);p.add_argument("--pinn-ramp-epochs",type=int,default=2);p.add_argument("--physics-gradient-target",type=float,default=.03);p.add_argument("--train-ratio",type=float,default=.7);p.add_argument("--validation-ratio",type=float,default=.15);p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu");a=p.parse_args();
 if a.dry_run:dry(a);return
 if not(a.run_stage16_quick or a.run_stage16_full):p.error("select run mode")
 if a.candidate_count!=4 or a.num_points!=256:raise ValueError("Stage16 fixed K=4, 256 points")
 Path(a.results_dir).mkdir(parents=True,exist_ok=True);mainrun(a)
if __name__=="__main__":main()
