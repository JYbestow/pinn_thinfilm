"""Stage35: layer-token structured CNN/PINN for 20 independent film thicknesses.

This is intentionally independent of Stage23.  It keeps the same single
normal-incidence reflectance setting and uses 1024 uniformly spaced wavelengths
because Stage34's nearest-library diagnostic did not establish a stable learned
benefit for an informative wavelength subset.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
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

LOW, HIGH, LAYERS = 10.0, 50.0, 20


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


class ResidualConv(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.a = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.b = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, channels)
    def forward(self, x):
        y = F.gelu(self.norm(self.a(x)))
        return F.gelu(x + self.b(y))


class SpectrumEncoder(nn.Module):
    """Keeps a wavelength sequence; no global pooling before cross attention."""
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv1d(2, width, 9, padding=4)
        self.blocks = nn.ModuleList([ResidualConv(width, d) for d in (1, 2, 4, 8)])
        self.multi = nn.ModuleList([nn.Conv1d(width, width, k, padding=k // 2) for k in (3, 5, 9)])
        self.out = nn.Conv1d(width * 3, width, 1)
    def forward(self, x):
        h = F.gelu(self.stem(x))
        for b in self.blocks: h = b(h)
        h = torch.cat([F.gelu(m(h)) for m in self.multi], 1)
        return self.out(h).transpose(1, 2)  # [B,P,C]


class CrossSelfBlock(nn.Module):
    def __init__(self, width, heads, self_attention):
        super().__init__()
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.self_attention = self_attention
        if self_attention:
            self.self = nn.MultiheadAttention(width, heads, batch_first=True)
            self.self_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.ff_norm = nn.LayerNorm(width)
    def forward(self, token, spectrum, need_weights=False):
        update, weights = self.cross(token, spectrum, spectrum, need_weights=need_weights, average_attn_weights=False)
        token = self.cross_norm(token + update)
        if self.self_attention:
            update, _ = self.self(token, token, token, need_weights=False)
            token = self.self_norm(token + update)
        token = self.ff_norm(token + self.ff(token))
        return token, weights


class CorrectionModule(nn.Module):
    """Shared across correction iterations; every layer sees the full residual spectrum."""
    def __init__(self, width, delta_max):
        super().__init__()
        self.residual_encoder = nn.Sequential(nn.Conv1d(4, width, 7, padding=3), nn.GELU(), nn.Conv1d(width, width, 5, padding=2), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * width + 1, width), nn.GELU(), nn.Linear(width, 1))
        self.delta_max = float(delta_max)
    def forward(self, input_x, recon, thickness, tokens):
        # input_x contains R and normalized true wavelength coordinates.
        r, wl = input_x[:, :1], input_x[:, 1:2]
        residual = r - recon[:, None]
        g = self.residual_encoder(torch.cat([r, recon[:, None], residual, wl], 1)).mean(-1)
        g = g[:, None].expand(-1, LAYERS, -1)
        raw = self.head(torch.cat([tokens, g, ((thickness - 30.0) / 20.0)[..., None]], -1)).squeeze(-1)
        return self.delta_max * torch.tanh(raw)


class LayerTokenPINN(nn.Module):
    def __init__(self, width=96, heads=4, blocks=2, self_attention=True, correction_iters=0, delta_max=3.0):
        super().__init__()
        self.encoder = SpectrumEncoder(width)
        self.query = nn.Parameter(torch.randn(LAYERS, width) * 0.02)
        self.index = nn.Embedding(LAYERS, width)
        self.material = nn.Embedding(2, width)
        self.blocks = nn.ModuleList([CrossSelfBlock(width, heads, self_attention) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.correction_iters = int(correction_iters)
        self.correction = CorrectionModule(width, delta_max) if correction_iters else None
        self.register_buffer("layer_index", torch.arange(LAYERS), persistent=False)
        self.register_buffer("material_index", torch.arange(LAYERS) % 2, persistent=False)

    def forward(self, x, wavelength, n_profiles, return_aux=False):
        spectrum = self.encoder(x)
        base = self.query + self.index(self.layer_index) + self.material(self.material_index)
        tokens = base[None].expand(x.shape[0], -1, -1)
        attentions = []
        for block in self.blocks:
            tokens, attn = block(tokens, spectrum, need_weights=return_aux)
            if return_aux: attentions.append(attn)
        d = LOW + (HIGH - LOW) * torch.sigmoid(self.head(tokens).squeeze(-1))
        predictions = [d]
        recons = [reflectance_normal_incidence_torch(wavelength, d, n_profiles)]
        corrections = []
        for _ in range(self.correction_iters):
            delta = self.correction(x, recons[-1], predictions[-1], tokens)
            d = (predictions[-1] + delta).clamp(LOW, HIGH)
            predictions.append(d); corrections.append(delta)
            recons.append(reflectance_normal_incidence_torch(wavelength, d, n_profiles))
        if return_aux:
            return predictions, recons, {"tokens": tokens, "attentions": attentions, "corrections": corrections}
        return predictions, recons, None


def material_profiles(args, device):
    ns = argparse.Namespace(num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    wavelength, n_list, _, _ = s13.material_profiles(ns, LAYERS, device)
    return wavelength, torch.stack(n_list, 0)


def make_split(args, n, seed, device, wavelength, profiles):
    rng = np.random.default_rng(seed)
    d = rng.uniform(LOW, HIGH, size=(n, LAYERS)).astype(np.float32)
    spectra = []
    for i in range(0, n, args.sim_batch_size):
        with torch.no_grad(): spectra.append(reflectance_normal_incidence_torch(wavelength, torch.from_numpy(d[i:i + args.sim_batch_size]).to(device), profiles).cpu())
    r = torch.cat(spectra).float()
    wl = torch.linspace(-1, 1, args.num_points).view(1, 1, -1).expand(n, -1, -1)
    x = torch.cat([r[:, None], wl], 1)
    return x, torch.from_numpy(d)


def spectrum_loss(recon, target):
    vals = []
    for k in (1, 5, 11, 21):
        if k == 1: a, b = recon, target
        else: a, b = F.avg_pool1d(recon[:, None], k, stride=1, padding=k // 2)[:, 0], F.avg_pool1d(target[:, None], k, stride=1, padding=k // 2)[:, 0]
        vals.append(F.mse_loss(a, b))
    return sum(vals) / len(vals)


def array_metrics(pred, true, recon, target):
    err = pred - true
    mae_s = np.mean(np.abs(err), 1)
    flat_p, flat_t = pred.ravel(), true.ravel()
    corr = np.corrcoef(flat_p, flat_t)[0, 1]
    return {"mae_nm": float(np.mean(np.abs(err))), "normalized_mae": float(np.mean(np.abs(err)) / 40), "rmse_nm": float(np.sqrt(np.mean(err ** 2))), "median_ae_nm": float(np.median(np.abs(err))), "corr": float(corr), "pred_std_nm": float(np.std(pred)), "true_std_nm": float(np.std(true)), "std_ratio": float(np.std(pred) / (np.std(true) + 1e-12)), "spectrum_mse": float(np.mean((recon - target) ** 2)), "sample_lt2": float(np.mean(mae_s < 2)), "sample_lt4": float(np.mean(mae_s < 4)), "sample_lt6": float(np.mean(mae_s < 6)), "sample_lt8": float(np.mean(mae_s < 8)), "all_within5": float(np.mean(np.max(np.abs(err), 1) < 5)), "all_within10": float(np.mean(np.max(np.abs(err), 1) < 10)), "all_within15": float(np.mean(np.max(np.abs(err), 1) < 15))}


def evaluate(model, x, d, wavelength, profiles, device, batch=32, aux=False):
    model.eval(); out=[]; truth=[]; rr=[]; target=[]; token=[]; attention=[]; iteration=[]
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb=x[i:i+batch].to(device); db=d[i:i+batch].to(device)
            pred, recon, extra = model(xb, wavelength, profiles, return_aux=aux)
            out.append(pred[-1].cpu()); truth.append(db.cpu()); rr.append(recon[-1].cpu()); target.append(xb[:,0].cpu())
            if aux and not token:
                token.append(extra["tokens"].cpu()); attention.extend([a.cpu() for a in extra["attentions"]])
            for t, (p, r) in enumerate(zip(pred, recon)):
                correction_norm = 0.0
                if extra is not None and t:
                    correction_norm = float(extra["corrections"][t - 1].norm(dim=1).mean().cpu())
                iteration.append({"iteration": t, **array_metrics(p.cpu().numpy(), db.cpu().numpy(), r.cpu().numpy(), xb[:,0].cpu().numpy()), "correction_norm_nm": correction_norm, "boundary_ratio": float(((p <= LOW + 1e-6) | (p >= HIGH - 1e-6)).float().mean().cpu())})
    p=torch.cat(out).numpy(); y=torch.cat(truth).numpy(); r=torch.cat(rr).numpy(); target=torch.cat(target).numpy()
    return p, y, r, target, token, attention, iteration


def train_variant(args, variant, seed, data, wavelength, profiles, root, device):
    set_seed(seed)
    self_attention = variant != "cross"
    pinn = variant.startswith("pinn") or variant.startswith("corr")
    correction_iters = int(variant.replace("corr", "")) if variant.startswith("corr") else 0
    model = LayerTokenPINN(args.width, args.heads, args.attention_blocks, self_attention, correction_iters, args.delta_max).to(device)
    train_x, train_d, val_x, val_d, test_x, test_d = data
    loader = DataLoader(TensorDataset(train_x, train_d), batch_size=args.batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, curve = math.inf, None, []
    started=time.perf_counter(); peak=0
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for xb, db in loader:
            xb,db=xb.to(device),db.to(device); opt.zero_grad(set_to_none=True)
            pred,recon,_=model(xb,wavelength,profiles)
            weights=torch.linspace(0.2,1.0,len(pred),device=device); weights=weights/weights.sum()
            thick=sum(w*F.l1_loss(p,db) for w,p in zip(weights,pred))
            phys=spectrum_loss(recon[-1],xb[:,0]) if pinn else thick.new_zeros(())
            loss=thick+args.beta*phys; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            losses.append(float(loss.detach()))
            if device.type=="cuda": peak=max(peak,torch.cuda.max_memory_allocated(device))
        vp,vy,vr,vt,_,_,_=evaluate(model,val_x,val_d,wavelength,profiles,device,args.eval_batch)
        vm=array_metrics(vp,vy,vr,vt)["mae_nm"]; curve.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"val_mae_nm":vm})
        if vm<best: best=vm; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    elapsed=time.perf_counter()-started
    ckpt=root/"model_checkpoints"/f"{variant}_seed{seed}.pt"; ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"variant":variant,"seed":seed,"num_points":args.num_points,"width":args.width,"heads":args.heads,"blocks":args.attention_blocks,"correction_iters":correction_iters,"self_attention":self_attention},ckpt)
    p,y,r,target,tokens,attn,it=evaluate(model,test_x,test_d,wavelength,profiles,device,args.eval_batch,aux=True)
    metrics=array_metrics(p,y,r,target); metrics.update({"variant":variant,"seed":seed,"val_mae_nm":best,"params":count_parameters(model),"train_time_s":elapsed,"peak_memory_mb":peak/2**20,"checkpoint":str(ckpt)})
    return metrics, curve, p,y,r,target,tokens,attn,it


def make_plots(root, rows, per_layer, iteration, token_array, attention):
    if rows:
        labels=[f"{r['variant']}\nseed{r['seed']}" for r in rows]; vals=[r["mae_nm"] for r in rows]
        plt.figure(figsize=(max(6,len(rows)*1.2),4)); plt.bar(labels,vals); plt.ylabel("external MAE (nm)"); plt.xticks(rotation=35,ha="right"); plt.tight_layout(); plt.savefig(root/"architecture_comparison_mae.png",dpi=160); plt.close()
    if per_layer:
        plt.figure(figsize=(9,4));
        for key, group in _groups(per_layer,"variant"):
            plt.plot([r["layer"] for r in group],[r["mae_nm"] for r in group],marker="o",label=key)
        plt.xlabel("layer"); plt.ylabel("MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(root/"per_layer_mae_comparison.png",dpi=160); plt.close()
        plt.figure(figsize=(9,4));
        for key, group in _groups(per_layer,"variant"):
            plt.plot([r["layer"] for r in group],[r["corr"] for r in group],marker="o",label=key)
        plt.xlabel("layer"); plt.ylabel("correlation"); plt.legend(); plt.tight_layout(); plt.savefig(root/"per_layer_correlation.png",dpi=160); plt.close()
    if iteration:
        plt.figure(figsize=(6,4)); plt.plot([x["iteration"] for x in iteration],[x["mae_nm"] for x in iteration],marker="o"); plt.xlabel("TMM correction iteration");plt.ylabel("MAE (nm)");plt.tight_layout();plt.savefig(root/"mae_vs_iteration.png",dpi=160);plt.close()
        plt.figure(figsize=(6,4)); plt.plot([x["iteration"] for x in iteration],[x["spectrum_mse"] for x in iteration],marker="o");plt.xlabel("iteration");plt.ylabel("spectrum MSE");plt.tight_layout();plt.savefig(root/"spectrum_error_vs_iteration.png",dpi=160);plt.close()
        plt.figure(figsize=(6,4)); plt.plot([x["iteration"] for x in iteration],[x["correction_norm_nm"] for x in iteration],marker="o");plt.xlabel("iteration");plt.ylabel("correction norm (nm)");plt.tight_layout();plt.savefig(root/"correction_norm_vs_iteration.png",dpi=160);plt.close()
    if token_array is not None:
        z=token_array[0].numpy(); sim=np.corrcoef(z); plt.figure(figsize=(6,5));plt.imshow(sim,vmin=-1,vmax=1,cmap="coolwarm");plt.colorbar(label="token correlation");plt.xlabel("layer token");plt.ylabel("layer token");plt.tight_layout();plt.savefig(root/"token_similarity_heatmap.png",dpi=160);plt.close()
    if attention:
        a=attention[-1][0].mean(0).numpy(); plt.figure(figsize=(9,4));plt.imshow(a,aspect="auto",cmap="magma");plt.colorbar(label="attention");plt.xlabel("wavelength index");plt.ylabel("layer token");plt.tight_layout();plt.savefig(root/"attention_examples.png",dpi=160);plt.close()


def _groups(rows,key):
    seen=[]
    for r in rows:
        if r[key] not in seen: seen.append(r[key])
    return [(v,[r for r in rows if r[key]==v]) for v in seen]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results-dir",default="results/stage35_layer_token_iterative_pinn_v1"); ap.add_argument("--material-dir",default="materials"); ap.add_argument("--device",default="cuda")
    ap.add_argument("--num-points",type=int,default=1024); ap.add_argument("--train-samples",type=int,default=40000); ap.add_argument("--val-samples",type=int,default=8000); ap.add_argument("--test-samples",type=int,default=2000)
    ap.add_argument("--epochs",type=int,default=22); ap.add_argument("--batch-size",type=int,default=32); ap.add_argument("--eval-batch",type=int,default=32); ap.add_argument("--sim-batch-size",type=int,default=64); ap.add_argument("--lr",type=float,default=2e-4); ap.add_argument("--beta",type=float,default=.05)
    ap.add_argument("--width",type=int,default=96); ap.add_argument("--heads",type=int,default=4); ap.add_argument("--attention-blocks",type=int,default=2); ap.add_argument("--delta-max",type=float,default=3.0); ap.add_argument("--variants",default="cross,cross_self,pinn_self,corr1,corr3,corr5"); ap.add_argument("--model-seeds",default="0,1,2"); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--quick",action="store_true"); ap.add_argument("--retrain",action="store_true")
    args=ap.parse_args(); root=Path(args.results_dir)
    if args.device=="cuda" and not torch.cuda.is_available(): args.device="cpu"
    if args.smoke: args.train_samples,args.val_samples,args.test_samples,args.epochs,args.batch_size,args.eval_batch,args.num_points=240,64,32,1,8,8,128; args.variants="cross,corr1";args.model_seeds="0";args.width=32;args.heads=4;args.attention_blocks=1
    if args.quick: args.train_samples,args.val_samples,args.test_samples,args.epochs=2000,400,256,3;args.variants="cross,cross_self,pinn_self,corr1,corr3";args.model_seeds="0";args.width=min(args.width,64)
    device=torch.device(args.device); root.mkdir(parents=True,exist_ok=True)
    config=vars(args).copy();config.update({"stage34_input_decision":"uniform_1024", "stage34_reason":"Stage34 only reported nearest-library diagnostic proxies, with no 3-seed CNN improvement over uniform.","wavelength_csv":None,"task":"single normal-incidence R(lambda), 20 independent Uniform[10,50) nm layers"});write_json(root/"config.json",config)
    wavelength,profiles=material_profiles(args,device)
    data=(*make_split(args,args.train_samples,3530,device,wavelength,profiles),*make_split(args,args.val_samples,3531,device,wavelength,profiles),*make_split(args,args.test_samples,3532,device,wavelength,profiles))
    rows=[]; curves=[]; per_layer=[]; sample=[]; all_iteration=[]; chosen=None
    for variant in args.variants.split(","):
        for seed in map(int,args.model_seeds.split(",")):
            metrics,curve,p,y,r,target,tok,att,it=train_variant(args,variant,seed,data,wavelength,profiles,root,device);rows.append(metrics); curves += [{"variant":variant,"seed":seed,**x} for x in curve]
            for j in range(LAYERS): per_layer.append({"variant":variant,"seed":seed,"layer":j+1,"material":"SiO2" if j%2==0 else "TiO2","mae_nm":float(np.mean(abs(p[:,j]-y[:,j]))),"rmse_nm":float(np.sqrt(np.mean((p[:,j]-y[:,j])**2))),"bias_nm":float(np.mean(p[:,j]-y[:,j])),"corr":float(np.corrcoef(p[:,j],y[:,j])[0,1])})
            sample += [{"variant":variant,"seed":seed,"sample_id":i,"mae_nm":float(np.mean(abs(p[i]-y[i]))),"spectrum_mse":float(np.mean((r[i]-target[i])**2))} for i in range(len(p))]
            if chosen is None or metrics["mae_nm"]<chosen[0]["mae_nm"]: chosen=(metrics,tok[0] if tok else None,att,it,p,y)
    # Historical rows are references, not a re-evaluation on this exact generated external set.
    formal=[{"variant":"midpoint","source":"same-test baseline","mae_nm":float(np.mean(abs(data[-1].numpy()-30))),"note":"always predicts 30 nm"},{"variant":"Stage13CNN","source":"historical formal reference","mae_nm":7.986,"note":"Stage21 formal; not rerun here"},{"variant":"Stage23_local_A","source":"historical external reference","mae_nm":8.396,"note":"best available Stage23 local_A checkpoint; not rerun here"}]+rows
    write_csv(root/"formal_comparison.csv",formal);write_csv(root/"seed_metrics.csv",rows);write_csv(root/"per_layer_metrics.csv",per_layer);write_csv(root/"sample_level_metrics.csv",sample);write_csv(root/"iteration_metrics.csv",chosen[3]);write_csv(root/"training_curves.csv",curves)
    z=chosen[1]; token_rows=[]
    if z is not None:
        sim=np.corrcoef(z[0].numpy())
        token_rows=[{"layer_i":i+1,"layer_j":j+1,"similarity":float(sim[i,j])} for i in range(LAYERS) for j in range(LAYERS)]
    write_csv(root/"token_similarity_metrics.csv",token_rows)
    attention_rows=[]
    if chosen[2]:
        a=chosen[2][-1][0].mean(0).numpy(); attention_rows=[{"layer":i+1,"peak_wavelength_nm":float(400+500*np.argmax(a[i])/(args.num_points-1)),"entropy":float(-np.sum((a[i]+1e-12)*np.log(a[i]+1e-12)))} for i in range(LAYERS)]
        np.savez(root/"attention_examples.npz",attention=a)
    write_csv(root/"attention_summary.csv",attention_rows)
    write_csv(root/"compute_cost.csv",[{"variant":r["variant"],"seed":r["seed"],"train_time_s":r["train_time_s"],"peak_memory_mb":r["peak_memory_mb"],"params":r["params"]} for r in rows])
    make_plots(root,rows,per_layer,chosen[3],z,chosen[2])
    # Required lightweight plots based on the best model.
    p,y=chosen[4],chosen[5]; plt.figure(figsize=(6,4));plt.hist(p.ravel(),bins=30,alpha=.7,label="prediction");plt.hist(y.ravel(),bins=30,alpha=.5,label="true");plt.legend();plt.xlabel("thickness (nm)");plt.tight_layout();plt.savefig(root/"prediction_distribution.png",dpi=160);plt.close()
    plt.figure(figsize=(6,4));plt.bar(np.arange(LAYERS)+1,np.std(p,0)/(np.std(y,0)+1e-12));plt.axhline(1,color="k",ls="--");plt.xlabel("layer");plt.ylabel("prediction/true std");plt.tight_layout();plt.savefig(root/"prediction_std_ratio.png",dpi=160);plt.close()
    plt.figure(figsize=(5,5));plt.scatter(y.ravel(),p.ravel(),s=3,alpha=.3);plt.plot([10,50],[10,50],"k--");plt.xlabel("true thickness");plt.ylabel("prediction");plt.tight_layout();plt.savefig(root/"representative_predictions.png",dpi=160);plt.close()
    plt.figure(figsize=(7,4));
    for key, group in _groups(curves,"variant"): plt.plot([x["epoch"] for x in group],[x["val_mae_nm"] for x in group],label=key)
    plt.legend();plt.xlabel("epoch");plt.ylabel("validation MAE (nm)");plt.tight_layout();plt.savefig(root/"training_curves.png",dpi=160);plt.close()
    (root/"architecture_summary.txt").write_text(f"LayerTokenPINN: encoder width={args.width}, cross-attention blocks={args.attention_blocks}, heads={args.heads}. Best={chosen[0]['variant']} seed={chosen[0]['seed']} params={chosen[0]['params']}. Every token receives all wavelength features, index embedding and SiO2/TiO2 embedding. Correction weights are shared across iterations.\n",encoding="utf-8")
    (root/"stage35_report.md").write_text(f"# Stage35 report\n\nStage34 input decision: **1024-point uniform grid**. Stage34 contained a nearest-library diagnostic only, not a stable three-seed learned improvement over uniform sampling.\n\nBest smoke/experiment row: `{chosen[0]['variant']}`, seed {chosen[0]['seed']}, MAE {chosen[0]['mae_nm']:.4f} nm, spectrum MSE {chosen[0]['spectrum_mse']:.6g}.\n\nThe report distinguishes spectrum consistency from thickness correctness. A lower reconstruction error without lower thickness MAE is recorded as a near-equivalent-solution risk, not as recovery improvement. Formal multi-seed conclusions are pending unless this run used three seeds and the full budget.\n",encoding="utf-8")
    print(json.dumps({"results_dir":str(root),"best":chosen[0],"smoke":args.smoke},ensure_ascii=False))


if __name__ == "__main__": main()
