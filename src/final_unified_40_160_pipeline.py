"""Resumable GPU entry point for the v2 unified [40,160) nm protocol.

Phases deliberately persist artifacts before advancing; no historical result
directory is read or overwritten as a source of final metrics.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np, torch
import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT=Path(__file__).resolve().parents[1]
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def put(p,x): Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
class Run:
 def __init__(self,c):
  self.c=c;self.root=ROOT/c['results_dir'];self.root.mkdir(parents=True,exist_ok=True)
  if not torch.cuda.is_available():
   put(self.root/'preflight/gpu_failure.md',{'error':'CUDA unavailable'});raise RuntimeError('CUDA is required')
  self.dev=torch.device('cuda:0');ns=argparse.Namespace(num_points=c['num_points'],wavelength_min=c['wavelength_min_nm'],wavelength_max=c['wavelength_max_nm'],material_dir=c['material_dir'])
  self.wl,self.n,*_=s13.material_profiles(ns,c['layers'],self.dev);self.n=torch.stack(self.n)
 def beat(self,phase,**kw): put(self.root/'heartbeat.json',{'updated_at':time.strftime('%FT%T'),'phase':phase,**kw})
 def x(self,r):
  w=np.linspace(-1,1,self.c['num_points'],dtype=np.float32);return np.stack([r,np.broadcast_to(w,r.shape)],1).astype(np.float32)
 def spec(self,d):
  out=[]
  for i in range(0,len(d),64):
   with torch.no_grad():out.append(reflectance_normal_incidence_torch(self.wl,torch.as_tensor(d[i:i+64],device=self.dev),self.n).cpu().numpy())
  return np.concatenate(out).astype(np.float32)
 def data(self):
  ans={}; folder=self.root/'data';folder.mkdir(exist_ok=True)
  for name,n in self.c['sizes'].items():
   p=folder/f'{name}_seed{self.c["seeds"][name]}_p{self.c["num_points"]}.npz'
   if not p.exists():
    d=np.random.default_rng(self.c['seeds'][name]).uniform(self.c['thickness_low_nm'],self.c['thickness_high_nm'],(n,self.c['layers'])).astype(np.float32);r=self.spec(d);np.savez_compressed(p,d=d,r=r,x=self.x(r));self.beat('data',split=name,samples=n)
   with np.load(p) as z:ans[name]={k:z[k] for k in z.files}
  put(self.root/'tables/02_dataset_manifest.json',{k:{'samples':len(v['d']),'d_sha256':digest(v['d']),'r_sha256':digest(v['r']),'x_sha256':digest(v['x'])} for k,v in ans.items()});return ans
 def preflight(self):
  os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True');put(self.root/'environment.txt',{'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda})
  d=self.data()['train']['d'][:256];r=self.data()['train']['r'][:256];got=self.spec(d);err=np.abs(got-r);row={'samples':256,'mean_mse':float(((got-r)**2).mean()),'max_abs_error':float(err.max()),'pass':bool(((got-r)**2).mean()<=1e-12 and err.max()<=1e-8)};put(self.root/'tables/03_tmm_closure.json',row)
  if not row['pass']:raise RuntimeError('TMM closure failed')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/final_unified_40_160_v2.yaml');ap.add_argument('--phase',choices=['preflight','data']);ap.add_argument('--all',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--time-budget-hours',type=float,default=23);a=ap.parse_args();c=load(ROOT/a.config);r=Run(c);put(r.root/'config_resolved.yaml',c);put(r.root/'manifest.json',{'created_at':time.strftime('%FT%T'),'protocol':'Air/(SiO2/TiO2)^10/Si; 20 independent Uniform[40,160) nm layers'})
 if a.all or a.phase=='preflight':r.preflight()
 elif a.phase=='data':r.data()
 put(r.root/'run_state.json',{'status':'preflight_complete','next_required_phase':'pilot_main_validate'})
if __name__=='__main__':main()
