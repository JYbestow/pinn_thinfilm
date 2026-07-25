"""Stage42: supervised inversion of independent deviations about one frozen nominal stack.

Only M0 (the imported Stage13CNN) is used.  No clipping, TMM loss, tandem
network, or Stage41 architecture is used; TMM appears only to generate/evaluate
synthetic spectra and to diagnose local identifiability.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
import matplotlib.pyplot as plt
import stage13_single_spectrum_pinn as s13
from stage13_single_spectrum_pinn import Stage13CNN
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT=Path(__file__).resolve().parents[1]; WIDTHS=(20.,10.,5.,2.); P=2048; L=20
def js(p,x): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def csvw(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True); rows=list(rows); keys=list(rows[0]) if rows else ['status']
 with p.open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def assets(dev):
 a=argparse.Namespace(num_points=P,wavelength_min=400.,wavelength_max=900.,material_dir=str(ROOT/'materials'))
 w,profiles,*_=s13.material_profiles(a,L,dev);return w,torch.stack(profiles)
def inputs(r):
 wl=np.linspace(-1,1,P,dtype=np.float32);return np.stack([r,np.broadcast_to(wl,r.shape)],1).astype(np.float32)
def nominal(dev):
 w,n=assets(dev); i=int(torch.argmin((w-700.).abs())); nr=n[1:3,i].real.abs().cpu().numpy(); one=700./(4*nr);d0=np.tile(one,10).astype(np.float32)
 if not np.all((d0>=60)&(d0<=140)):raise RuntimeError(f'700 nm quarter-wave d0 violates required range: {d0}')
 return d0,n,w
def audit(root):
 c=json.loads((ROOT/'configs/stage40_literature_guided_structure_prior.yaml').read_text())
 d0=json.loads((ROOT/'results/stage40_literature_guided/data/nominal_design.json').read_text())
 out={'stage40_nominal_d0_nm':d0['d0_nm'],'stage40_generation':'theta manufacturing map + Normal(0,1.5), then np.clip[40,160)','stage40_sizes':c['manufacturing_sizes'],'stage40_seeds':c['data_seeds'],'stage40_m0':'direct Stage13CNN; absolute thickness normalized (d-40)/120; sigmoid output mapped to 40+120*u','stage40_m0_2_04_nm':'manufacturing-prior M0 pilot result; reference only, not Stage42-comparable','reuse':{'can_reuse':['material files','differentiable TMM implementation','exact Stage13CNN source'], 'cannot_reuse':['Stage40 manufacturing_prior.npz','Stage40 nominal d0 (TiO2=46.54 nm violates Stage42 d0>=60)','M0=2.04 nm because target distribution/map/clip differ']}}
 js(root/'stage40_prior_reuse_audit.json',out);(root/'stage40_prior_reuse_audit.md').write_text('# Stage40 reuse audit\n\nStage42 may reuse only material/TMM code and the exact `Stage13CNN` implementation. Stage40 uses a 550 nm nominal design containing TiO2=46.54 nm, a 7-parameter correlated manufacturing map, additive noise, and clipping. These violate Stage42 independent `d=d0+a*u` without clipping; its 2.04 nm M0 is reference-only.\n',encoding='utf8')
def generate(root,dev,ntrain=12000,nval=2000,ntest=2000):
 d0,n,w=nominal(dev);g=np.random.default_rng(4201);u_all=g.uniform(-1,1,(ntrain+nval+ntest,L)).astype(np.float32);out={}
 for a in WIDTHS:
  d=d0[None]+a*u_all
  if not np.all((d>=40)&(d<160)):raise RuntimeError('forbidden clip would be required')
  rr=[]
  for j in range(0,len(d),256):
   with torch.no_grad():rr.append(reflectance_normal_incidence_torch(w,torch.from_numpy(d[j:j+256]).to(dev),n).cpu().numpy())
  r=np.concatenate(rr).astype(np.float32);out[str(int(a))]={'u':u_all,'d':d,'r':r}
 np.savez_compressed(root/'stage42_data.npz',**{f'{k}_{q}':v for k,z in out.items() for q,v in z.items()});np.savetxt(root/'nominal_design.csv',np.c_[np.arange(1,21),d0],delimiter=',',header='layer,d0_nm',comments='')
 (root/'nominal_design_source.md').write_text('# Frozen nominal design\n\nNo existing Stage40 nominal design satisfies the required 60–140 nm rule. Therefore Stage42 uses a 700 nm quarter-wave design computed from the project material dispersion files: `d0=lambda0/(4*n(lambda0))`, alternating SiO2/TiO2 ten times. No clipping is applied; with a=20 nm the entire support remains inside [40,160) nm.\n',encoding='utf8')
 js(root/'dataset_manifest.json',{'seed':4201,'u_shared_across_widths':True,'sizes':{'train':ntrain,'validation':nval,'test':ntest},'widths_nm':WIDTHS,'no_clip':True,'nominal_sha256':sha(root/'nominal_design.csv'),'materials':{x:sha(ROOT/'materials'/x) for x in ('SiO2.txt','TiO2-Rutile.txt','Si.txt')}});return out,d0,n,w
def jacobian(root,dev,d0,n,w,data,samples_per_width=100):
 rows=[];svrows=[]
 def calc(d,tag):
  dt=torch.tensor(d[None],device=dev,requires_grad=True);J=torch.autograd.functional.jacobian(lambda x:reflectance_normal_incidence_torch(w,x,n).squeeze(0),dt).squeeze(1).detach().cpu().numpy();s=np.linalg.svd(J,compute_uv=False);rows.append({'scope':tag,'condition_number':float(s[0]/max(s[-1],1e-12)),'effective_rank_entropy':float(np.exp(-np.sum((s/s.sum())*np.log(np.maximum(s/s.sum(),1e-12))))),'numerical_rank':int((s>s[0]*1e-6).sum()),'minimum_singular_value':float(s[-1]),'mean_column_norm':float(np.linalg.norm(J,axis=0).mean())});svrows.extend({'scope':tag,'index':i+1,'singular_value':float(x)} for i,x in enumerate(s));return J
 J0=calc(d0,'nominal')
 for a in WIDTHS:
  for d in (d0[None]+a*data[str(int(a))]['u'][:samples_per_width]):calc(d,f'a={int(a)}')
 csvw(root/'jacobian_nominal_metrics.csv',[rows[0]]);csvw(root/'jacobian_neighborhood_metrics.csv',rows[1:]);csvw(root/'jacobian_singular_values.csv',svrows)
 plt.figure();q=np.linalg.svd(J0,compute_uv=False);plt.semilogy(range(1,21),q,'o-');plt.xlabel('singular-value index');plt.ylabel('singular value');plt.tight_layout();plt.savefig(root/'jacobian_singular_values.png',dpi=160);plt.close()
 np.savetxt(root/'jacobian_column_correlation.csv',np.corrcoef(J0.T),delimiter=',')
def train_one(z,a,root,dev):
 tr,va,te=slice(0,12000),slice(12000,14000),slice(14000,16000);x=inputs(z['r']);u=z['u'];torch.manual_seed(0);m=Stage13CNN(2,P,L).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4);sc=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda');best=1e9;state=None
 for ep in range(1,21):
  m.train();ld=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(u[tr])),batch_size=128,shuffle=True,num_workers=0)
  for xb,yb in ld:
   xb,yb=xb.to(dev),yb.to(dev)
   with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):loss=F.mse_loss(torch.tanh(m.head(m.blocks(m.stem(xb)))),yb)
   opt.zero_grad(set_to_none=True);sc.scale(loss).backward();sc.step(opt);sc.update()
  with torch.no_grad():p=[]
  for j in range(12000,14000,128):
   xb=torch.from_numpy(x[j:j+128]).to(dev);p.append(torch.tanh(m.head(m.blocks(m.stem(xb)))).cpu())
  mae=float((torch.cat(p).numpy()-u[va]).__abs__().mean()*a)
  if mae<best:best=mae;state={k:v.cpu() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();pp=[]
 with torch.no_grad():
  for j in range(14000,16000,128):
   xb=torch.from_numpy(x[j:j+128]).to(dev);pp.append(torch.tanh(m.head(m.blocks(m.stem(xb)))).cpu())
 ph=np.concatenate([q.numpy() for q in pp]);true=u[te];err=(ph-true)*a;mae=float(np.abs(err).mean());base=float(np.abs(true*a).mean());corr=float(np.corrcoef(ph.ravel(),true.ravel())[0,1]);sr=float(ph.std()/true.std());return {'width_nm':a,'d0_baseline_mae_nm':base,'theoretical_baseline_mae_nm':a/2,'cnn_deviation_mae_nm':mae,'rmse_nm':float(np.sqrt((err**2).mean())),'PriorGain':1-mae/base,'corr':corr,'std_ratio':sr,'validation_mae_nm':best},np.abs(err).mean(0),np.abs(err).mean(1)
def collisions(root,data):
 rows=[]
 for a in WIDTHS:
  z=data[str(int(a))];r=z['r'][-2000::8][:250];d=z['d'][-2000::8][:250];# fixed predeclared spectral threshold: 1e-5 MSE
  # nearest-neighbour search in manageable chunks
  nn=[];dist=[]
  for i in range(len(r)):
   q=np.mean((r-r[i])**2,axis=1);q[i]=np.inf;j=int(q.argmin());nn.append(q[j]);dist.append(np.abs(d[i]-d[j]).mean())
  rows.append({'width_nm':a,'nearest_spectrum_mse_mean':float(np.mean(nn)),'nearest_thickness_l1_nm_mean':float(np.mean(dist)),'collision_like_rate_threshold_1e-5':float(np.mean(np.asarray(nn)<1e-5)),'mean_near_equivalent_candidates':float(np.mean(np.asarray(nn)<1e-5))})
 csvw(root/'collision_metrics.csv',rows);plt.figure();plt.plot([x['width_nm'] for x in rows],[x['collision_like_rate_threshold_1e-5'] for x in rows],'o-');plt.xlabel('a (nm)');plt.ylabel('collision-like rate');plt.tight_layout();plt.savefig(root/'collision_rate_vs_width.png',dpi=160);plt.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results-dir',default='results/stage42_nominal_thickness_deviation');ap.add_argument('--device',default='cuda');ap.add_argument('--smoke',action='store_true');ap.add_argument('--pilot',action='store_true');a=ap.parse_args();root=ROOT/a.results_dir;root.mkdir(parents=True,exist_ok=True);dev=torch.device(a.device if a.device!='cuda' or torch.cuda.is_available() else 'cpu');audit(root);data,d0,n,w=generate(root,dev,64 if a.smoke else 12000,16 if a.smoke else 2000,16 if a.smoke else 2000);jacobian(root,dev,d0,n,w,data,3 if a.smoke else 100);collisions(root,data)
 if a.smoke: return
 if a.pilot:
  rows=[];layers=[];samples=[]
  for width in WIDTHS:
   r,pl,ps=train_one(data[str(int(width))],width,root,dev);rows.append(r);layers.extend({'width_nm':width,'layer':i+1,'mae_nm':float(v)} for i,v in enumerate(pl));samples.extend({'width_nm':width,'sample_id':i,'mae_nm':float(v)} for i,v in enumerate(ps))
  csvw(root/'pilot_width_sweep.csv',rows);csvw(root/'prior_baselines.csv',[{'width_nm':x['width_nm'],'theoretical_mae_nm':x['theoretical_baseline_mae_nm'],'empirical_mae_nm':x['d0_baseline_mae_nm']} for x in rows]);csvw(root/'per_layer_metrics.csv',layers);csvw(root/'sample_level_metrics.csv',samples)
  dec={str(int(x['width_nm'])):{'formal_recommended':bool(x['PriorGain']>=.1 and x['corr']>0 and x['std_ratio']>=.8),'PriorGain':x['PriorGain'],'corr':x['corr'],'std_ratio':x['std_ratio']} for x in rows};js(root/'pilot_decision.json',{'formal_not_run':True,'criteria':'PriorGain>=10%, corr>0, std_ratio>=0.8','a10_a5':{k:dec[k] for k in ('10','5')}})
  plt.figure();plt.plot([x['width_nm'] for x in rows],[x['cnn_deviation_mae_nm'] for x in rows],'o-',label='CNN');plt.plot([x['width_nm'] for x in rows],[x['d0_baseline_mae_nm'] for x in rows],'o--',label='d0');plt.legend();plt.xlabel('a (nm)');plt.ylabel('MAE (nm)');plt.tight_layout();plt.savefig(root/'mae_vs_width.png',dpi=160);plt.close();plt.figure();plt.plot([x['width_nm'] for x in rows],[x['PriorGain'] for x in rows],'o-');plt.axhline(.1,color='r',ls='--');plt.xlabel('a (nm)');plt.ylabel('PriorGain');plt.tight_layout();plt.savefig(root/'prior_gain_vs_width.png',dpi=160);plt.close()
  (root/'stage42_report.md').write_text('# Stage42 nominal-thickness deviation pilot\n\nStage40 data/results were not reused because their clipped correlated manufacturing map differs. Stage42 trains exact M0 only on independent normalized deviations with no clipping. Formal was not run automatically. See `pilot_width_sweep.csv` and `pilot_decision.json`.\n',encoding='utf8')
if __name__=='__main__':main()
