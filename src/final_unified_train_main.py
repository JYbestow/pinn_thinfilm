"""P0 纯监督 CNN 训练入口（只使用冻结的 v2 训练/验证数据）。

网络定义在 :class:`stage13_single_spectrum_pinn.Stage13CNN`。本脚本的目标
是建立 CNN 基线：输入两通道反射光谱，直接最小化预测膜厚与标签膜厚的
L1/MAE 损失；它不会调用 TMM，也不会读取 test 或 external 数据。
"""
from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset
from stage13_single_spectrum_pinn import Stage13CNN
ROOT=Path(__file__).resolve().parents[1]
def js(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2),encoding='utf8')
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',default='configs/final_unified_40_160_v2.yaml');a.add_argument('--resume',action='store_true');a.add_argument('--seed',type=int,default=0);z=a.parse_args();c=json.loads((ROOT/z.config).read_text());root=ROOT/c['results_dir'];dev=torch.device('cuda:0')
 def get(n):
  p=root/'data'/f'{n}_seed{c["seeds"][n]}_p{c["num_points"]}.npz'
  with np.load(p) as q:return q['x'],q['d']
 # x 是展平的两通道光谱，d 是真实膜厚（nm）。Stage13CNN 内部会将 x
 # 恢复为 [batch, 2, wavelength_points]，并输出每层的 [0,1] 归一化厚度。
 x,d=get('train');vx,vd=get('validation');torch.manual_seed(z.seed);torch.cuda.manual_seed_all(z.seed);m=Stage13CNN(2,c['num_points'],c['layers']).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);sc=torch.amp.GradScaler('cuda');bs=next(b for b in c['batch_candidates'] if b<=256);loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(d)),batch_size=bs,shuffle=True,pin_memory=True,num_workers=0);best=1e9;bad=0;hist=[];ck=root/'checkpoints'/f'cnn_supervised_seed{z.seed}.pt';ck.parent.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True);(root/'main').mkdir(exist_ok=True)
 for ep in range(1,c['max_epochs']+1):
  m.train()
  for xb,yb in loader:
   xb,yb=xb.to(dev,non_blocking=True),yb.to(dev,non_blocking=True)
   # 标签先归一化到 [0,1]；L1 损失对应逐层绝对误差，验证时再换回 nm 报告。
   with torch.autocast('cuda'):loss=F.l1_loss(m(xb),((yb-c['thickness_low_nm'])/120))
   opt.zero_grad(set_to_none=True);sc.scale(loss).backward();sc.step(opt);sc.update()
  m.eval();out=[]
  with torch.no_grad():
   for i in range(0,len(vx),bs):out.append(m(torch.from_numpy(vx[i:i+bs]).to(dev)).cpu())
  mae=float((torch.cat(out)*120+c['thickness_low_nm']-torch.from_numpy(vd)).abs().mean());hist.append({'epoch':ep,'validation_mae_nm':mae});js(root/'heartbeat.json',{'updated_at':time.strftime('%FT%T'),'phase':'main','model':'cnn_supervised','seed':z.seed,'epoch':ep,'validation_mae_nm':mae})
  if mae<best:best=mae;bad=0;torch.save({'state_dict':m.state_dict(),'epoch':ep,'validation_mae_nm':mae},ck)
  else:bad+=1
  if ep>=c['min_epochs'] and bad>=c['patience']:break
 with (root/'logs'/f'cnn_supervised_seed{z.seed}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=hist[0]);w.writeheader();w.writerows(hist)
 js(root/'main'/f'cnn_supervised_seed{z.seed}.json',{'best_validation_mae_nm':best,'checkpoint':str(ck),'epochs':len(hist),'batch_size':bs})
if __name__=='__main__':main()
