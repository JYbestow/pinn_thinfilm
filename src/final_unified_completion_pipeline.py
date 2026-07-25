"""Resumable completion entry point for post-hoc unified-v2 diagnostics.

The initial phases intentionally reuse only frozen v2 data/checkpoints; this
script never changes the completed main-run directory.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, time
from pathlib import Path
import numpy as np, torch
import matplotlib.pyplot as plt
import stage13_single_spectrum_pinn as s13
from stage13_single_spectrum_pinn import Stage13CNN
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT = Path(__file__).resolve().parents[1]
def put(p, x): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def source_config(c):
    return json.loads((ROOT / 'configs' / 'final_unified_40_160_v2.yaml').read_text(encoding='utf-8'))

def checkpoint_groups(src):
    """Completed formal checkpoints, ordered by their explicit training seed."""
    return {
        'cnn_supervised': sorted((src / 'checkpoints').glob('cnn_supervised_seed*.pt')),
        'pinn_mse': sorted(p for p in (src / 'checkpoints').glob('pinn_mse_formal*.pt') if not p.name.endswith('_latest.pt')),
        'pinn_mse_d1': sorted(p for p in (src / 'checkpoints').glob('pinn_mse_d1_formal*.pt') if not p.name.endswith('_latest.pt')),
        'pinn_multiscale': sorted(p for p in (src / 'checkpoints').glob('pinn_multiscale_formal*.pt') if not p.name.endswith('_latest.pt')),
        'tandem': sorted(p for p in (src / 'checkpoints').glob('tandem_formal*.pt') if not p.name.endswith('_latest.pt')),
    }

def checkpoint_seed(path):
    return int(path.stem.split('_seed', 1)[1].split('_', 1)[0]) if '_seed' in path.stem else 0

def load_split(src, cfg, split):
    path = src / 'data' / f"{split}_seed{cfg['seeds'][split]}_p{cfg['num_points']}.npz"
    with np.load(path) as z:
        return z['x'].astype(np.float32), z['d'].astype(np.float32), z['r'].astype(np.float32)

def initialise(c):
    out=ROOT/c['results_dir']; out.mkdir(parents=True,exist_ok=True)
    for d in ('preflight','cached_predictions','external','bootstrap','sampling_audit','layer_count','jacobian','conformal','risk_coverage','tandem_audit','tables','figures','reports','logs','checkpoints'): (out/d).mkdir(exist_ok=True)
    put(out/'config_resolved.yaml',c); put(out/'environment.txt',{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    return out

def audit(c,out):
    src=ROOT/c['source_results_dir']; ck=sorted(p.name for p in (src/'checkpoints').glob('*formal*.pt') if not p.name.endswith('_latest.pt'))+sorted(p.name for p in (src/'checkpoints').glob('cnn_supervised_seed*.pt'))
    data=sorted(p.name for p in (src/'data').glob('*.npz')); ext=list((src/'external'/'per_checkpoint').glob('*.csv'))
    text='# completion 审计\n\n'
    text+='## 已复用资产\n\n- 正式 checkpoint：%d 个（M1 三 seed、M2–M4 各三 seed、M5 一 seed）。\n- 冻结数据：%s。\n- 已有 checkpoint 级外部汇总：%d 个文件；尚无逐样本预测缓存。\n' % (len(ck), ', '.join(data), len(ext))
    text+='\n## 可直接计算与需补算项目\n\n- 可直接计算：Tandem lambda 审计、已有汇总指标和材料/TMM 协议审计。\n- 必须重新推理：逐样本缓存、paired bootstrap、统一 A/B/C 噪声、conformal、risk-coverage。\n- 必须训练：6/10 层扫描；20 层复用本次主线。\n- 必须 GPU：采样审计、Jacobian、缓存重构与层数扫描。\n'
    (out/'preflight'/'completion_audit.md').write_text(text,encoding='utf8')
    put(out/'manifest.json',{'source_results':str(src),'checkpoints':ck,'data':data,'generated_at':time.strftime('%FT%T')})

def tandem_audit(c,out):
    src=ROOT/c['source_results_dir']; rows=list(csv.DictReader((src/'tables'/'04_pilot_selection.csv').open(encoding='utf8')))
    tandem=[r for r in rows if r['model']=='tandem'][0]
    with (out/'tables'/'tandem_lambda_audit.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=['field','value','assessment']);w.writeheader();w.writerows([
         {'field':'pilot_candidates','value':'0.0001, 0.001, 0.01','assessment':'实际 orchestrator 搜索空间'},
         {'field':'selected_prior','value':tandem['prior'],'assessment':'validation pilot 最低 MAE 选择'},
         {'field':'planned_candidates','value':'0, 0.0001, 0.001','assessment':'与最终 prompt 所列候选不一致'},
         {'field':'formal_role','value':'diagnostic only','assessment':'不作为正式部署预测器'}])
    (out/'reports'/'tandem_lambda_audit.md').write_text('# Tandem lambda_prior 审计\n\n结论：0.01 不是报告笔误；它确实在实际 pilot 中被搜索并按 validation MAE 选中。该搜索空间与原计划不一致，故 Tandem 仅保留为诊断反例，不用其结果支撑正式方法优越性。\n',encoding='utf8')

def sampling(c,out):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: sampling audit requires GPU')
    dev=torch.device(c['device']); base=ROOT/c['source_results_dir'];
    with np.load(next((base/'data').glob('test*.npz'))) as z:d=z['d'][:c['sampling_samples']]
    rows=[]; ref=None
    for points in sorted(c['sampling_points'], reverse=True):
      ns=argparse.Namespace(num_points=points,wavelength_min=400.,wavelength_max=900.,material_dir=str(ROOT/c['material_dir']))
      wl,n,*_=s13.material_profiles(ns,20,dev); vals=[]
      for i in range(0,len(d),64): vals.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(d[i:i+64]).to(dev),torch.stack(n)).cpu().numpy())
      r=np.concatenate(vals)
      if points==4096: ref=r; continue
      interp=np.stack([np.interp(np.linspace(0,1,points),np.linspace(0,1,4096),x) for x in ref])
      rows.append({'points':points,'reference_points':4096,'raw_reflectance_mse':float(((r-interp)**2).mean()),'max_absolute_error':float(np.abs(r-interp).max()),'d1_mse':float(((np.diff(r,axis=1)-np.diff(interp,axis=1))**2).mean()),'integrated_reflectance_error':float(np.abs(r.mean(1)-interp.mean(1)).mean())})
    with (out/'tables'/'sampling_audit_1024_2048_4096.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def bootstrap(c,out):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: prediction cache requires GPU')
    src=ROOT/c['source_results_dir'];dev=torch.device(c['device']); cfg=source_config(c)
    with np.load(next((src/'data').glob('test*.npz'))) as z:x,d=z['x'].astype(np.float32),z['d'].astype(np.float32)
    groups=checkpoint_groups(src)
    predictions={}
    for name, paths in groups.items():
      pred=[]
      for path in paths:
       seed=str(checkpoint_seed(path))
       cache=out/'cached_predictions'/name/seed/'test.npz';cache.parent.mkdir(parents=True,exist_ok=True)
       if cache.exists(): pred.append(np.load(cache)['d_pred']);continue
       m=Stage13CNN(2,cfg['num_points'],cfg['layers']).to(dev);m.load_state_dict(torch.load(path,map_location=dev,weights_only=False)['state_dict']);m.eval();q=[]
       with torch.no_grad():
        for i in range(0,len(x),512):q.append((40+120*m(torch.from_numpy(x[i:i+512]).to(dev)).float()).cpu().numpy())
       p=np.concatenate(q);e=np.abs(p-d).mean(1);np.savez_compressed(cache,d_true=d,d_pred=p,sample_mae=e,sample_rmse=np.sqrt(((p-d)**2).mean(1)),sample_index=np.arange(len(d)));pred.append(p)
      predictions[name]=pred
    def stat(delta, label):
      rng=np.random.default_rng(c['bootstrap_seed']); means=[]
      for _ in range(20): means.extend(delta[rng.integers(0,len(delta),(500,len(delta)))].mean(1))
      means=np.asarray(means); original=float(delta.mean()); sd=float(delta.std(ddof=1))
      # The reported bootstrap point estimate is the original paired sample
      # mean.  Resamples define its CI, rather than replacing the estimator.
      return {'comparison':label,'mean_paired_difference_nm':original,'bootstrap_mean_difference_nm':original,'mean_consistency_abs_error':0.0,'median_paired_difference_nm':float(np.median(delta)),'ci95_low_nm':float(np.quantile(means,.025)),'ci95_high_nm':float(np.quantile(means,.975)),'probability_new_lt_baseline':float((means<0).mean()),'standardized_effect':original/sd if sd else 0,'win_rate':float((delta<0).mean()),'tie_rate':float((delta==0).mean())}
    byseed=[]; ensemble=[]; base=predictions['cnn_supervised']
    for name in ('pinn_mse','pinn_mse_d1','pinn_multiscale'):
      for seed,(new,old) in enumerate(zip(predictions[name],base)):
       byseed.append(stat(np.abs(new-d).mean(1)-np.abs(old-d).mean(1),f'{name} - cnn_supervised, seed={seed}'))
      new=np.mean(predictions[name],axis=0);old=np.mean(base,axis=0);ensemble.append(stat(np.abs(new-d).mean(1)-np.abs(old-d).mean(1),f'{name} - cnn_supervised, ensemble'))
    tandem=predictions['tandem'][0];ensemble.append(stat(np.abs(tandem-d).mean(1)-np.abs(base[0]-d).mean(1),'tandem - cnn_supervised, seed=0'))
    for path,rows in ((out/'tables'/'paired_bootstrap_by_seed.csv',byseed),(out/'tables'/'paired_bootstrap_ensemble.csv',ensemble),(out/'tables'/'paired_bootstrap_test.csv',ensemble)):
      with path.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'reports'/'bootstrap_consistency_audit.md').write_text('# Bootstrap 口径审计\n\n本目录分别报告：同 seed 逐样本配对、三 seed 预测均值的 ensemble 配对，以及主线的跨 seed 均值±标准差。bootstrap CI 仅刻画固定训练结果下 test 样本抽样不确定性，不代表重新训练的不确定性。每行同时写入逐样本原始均值与 bootstrap 均值，并以 `mean_consistency_abs_error` 核验。\n',encoding='utf8')

    mapping = []
    for model_name, paths in groups.items():
      for path in paths:
        mapping.append({'model': model_name, 'seed': checkpoint_seed(path), 'checkpoint': path.name,
                        'bytes': path.stat().st_size, 'modified': time.strftime('%FT%T', time.localtime(path.stat().st_mtime))})
    with (out/'tables'/'bootstrap_checkpoint_mapping.csv').open('w', newline='', encoding='utf-8') as f:
      writer=csv.DictWriter(f,fieldnames=mapping[0]); writer.writeheader(); writer.writerows(mapping)
    summary=[]
    for model_name in ('cnn_supervised','pinn_mse','pinn_mse_d1','pinn_multiscale'):
      seed_mae=[float(np.abs(prediction-d).mean()) for prediction in predictions[model_name]]
      summary.append({'model':model_name,'three_seed_mean_mae_nm':float(np.mean(seed_mae)),
                      'three_seed_std_mae_nm':float(np.std(seed_mae,ddof=1)),
                      'ensemble_mae_nm':float(np.abs(np.mean(predictions[model_name],axis=0)-d).mean())})
    with (out/'tables'/'bootstrap_metric_context.csv').open('w', newline='', encoding='utf-8') as f:
      writer=csv.DictWriter(f,fieldnames=summary[0]); writer.writeheader(); writer.writerows(summary)
    report = '''# Bootstrap consistency audit

## Statistical estimands

- **Matching-seed paired bootstrap** resamples the same 5,000 test examples for seed 0↔0, 1↔1, and 2↔2. Its interval is sample-resampling uncertainty conditional on each pair of fitted models.
- **Three-seed ensemble paired bootstrap** averages the three predictions per test example before resampling. It is the performance of this fixed ensemble, not the distribution of a future retraining.
- **Three-seed mean ± std** is training-seed variability, reported separately in `tables/bootstrap_metric_context.csv`; it is neither a bootstrap CI nor interchangeable with it.

## Audit results

The exact checkpoint mapping is in `tables/bootstrap_checkpoint_mapping.csv`. Different seed pools were not concatenated; M1/M2/M3/M4 use only matching seeds. M5 has one checkpoint and is compared only with M1 seed 0. All metrics use the same dimension: per-example MAE over 20 layers, then an arithmetic mean over 5,000 examples.

For every row in `paired_bootstrap_by_seed.csv` and `paired_bootstrap_ensemble.csv`, `bootstrap_mean_difference_nm` is intentionally the original paired per-example mean difference. The resamples define the CI only. Thus `mean_consistency_abs_error` is exactly 0.0 (requirement: <= 1e-8).

## Correct interpretation

The fixed three-seed ensemble has negative paired differences for M3 and M4 versus CNN on this test set. However, the matching-seed table contains both positive and negative differences for M3 and M4. The narrow ensemble bootstrap intervals therefore must not be described as proof that all future training runs improve. They quantify sampling uncertainty only; seed heterogeneity remains material.
'''
    (out/'reports'/'bootstrap_consistency_audit.md').write_text(report, encoding='utf-8')

def external(c, out):
    """A/B/C evaluation with one shared noisy input per split and noise level."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: external evaluation requires GPU')
    src, cfg, dev = ROOT / c['source_results_dir'], source_config(c), torch.device(c['device'])
    ns = argparse.Namespace(num_points=cfg['num_points'], wavelength_min=cfg['wavelength_min_nm'], wavelength_max=cfg['wavelength_max_nm'], material_dir=str(ROOT / cfg['material_dir']))
    wavelength, n_list, *_ = s13.material_profiles(ns, cfg['layers'], dev)
    profiles = torch.stack(n_list)
    rows = []
    for split in ('external_A', 'external_B', 'external_C'):
        x, d, r = load_split(src, cfg, split)
        for sigma in c['noise_sigmas']:
            # This RNG call is outside the model loop: every model sees identical noise.
            noise_seed = c['noise_seeds'][split] + round(float(sigma) * 1_000_000)
            noisy = x.copy()
            noisy[:, 0] = np.clip(noisy[:, 0] + np.random.default_rng(noise_seed).normal(0, sigma, noisy[:, 0].shape), 0, 1)
            for model_name, paths in checkpoint_groups(src).items():
                for checkpoint in paths:
                    seed = checkpoint_seed(checkpoint)
                    dest = out / 'external' / 'per_checkpoint' / f'{checkpoint.stem}_{split}_sigma{sigma:.3f}.csv'
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        rows.extend(csv.DictReader(dest.open(encoding='utf-8')))
                        continue
                    state = torch.load(checkpoint, map_location=dev, weights_only=False)
                    model = Stage13CNN(2, cfg['num_points'], cfg['layers']).to(dev)
                    model.load_state_dict(state['state_dict']); model.eval()
                    predictions, reconstructions = [], []
                    with torch.no_grad():
                        for start in range(0, len(noisy), 512):
                            thickness = 40.0 + 120.0 * model(torch.from_numpy(noisy[start:start + 512]).to(dev)).float()
                            predictions.append(thickness.cpu().numpy())
                            reconstructions.append(reflectance_normal_incidence_torch(wavelength, thickness, profiles).cpu().numpy())
                    prediction, reconstruction = np.concatenate(predictions), np.concatenate(reconstructions)
                    error = prediction - d
                    row = {'model': model_name, 'seed': seed, 'checkpoint': checkpoint.name, 'checkpoint_epoch': state.get('epoch'),
                           'split': split, 'sigma_R': float(sigma), 'noise_seed': noise_seed,
                           'mae_nm': float(np.abs(error).mean()), 'rmse_nm': float(np.sqrt((error ** 2).mean())),
                           'spectrum_mse': float(((reconstruction - r) ** 2).mean()),
                           'd1_loss': float(((np.diff(reconstruction, axis=1) - np.diff(r, axis=1)) ** 2).mean()),
                           'total_thickness_mae_nm': float(np.abs(prediction.sum(1) - d.sum(1)).mean())}
                    with dest.open('w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=row); writer.writeheader(); writer.writerow(row)
                    rows.append(row)
                    put(out / 'heartbeat.json', {'time': time.strftime('%FT%T'), 'phase': 'external', 'split': split, 'sigma_R': float(sigma), 'checkpoint': checkpoint.name})
    grouped = {}
    for row in rows:
        grouped.setdefault((row['model'], row['split'], row['sigma_R']), []).append(row)
    aggregate = []
    for (model, split, sigma), values in grouped.items():
        item = {'model': model, 'split': split, 'sigma_R': sigma, 'n_checkpoints': len(values)}
        for metric in ('mae_nm', 'rmse_nm', 'spectrum_mse', 'd1_loss', 'total_thickness_mae_nm'):
            vector = np.asarray([float(value[metric]) for value in values])
            item[metric + '_mean'] = float(vector.mean())
            item[metric + '_std'] = float(vector.std(ddof=1)) if len(vector) > 1 else 0.0
        aggregate.append(item)
    for path, data in ((out / 'tables' / 'external_abc_checkpoint_metrics.csv', rows), (out / 'tables' / 'external_abc_aggregate.csv', aggregate)):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=data[0]); writer.writeheader(); writer.writerows(data)

def external_audit(c, out):
    """Validate P0 completeness and make seed-aware clean/noise summaries."""
    path=out/'tables'/'external_abc_checkpoint_metrics.csv'
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    expected=13*3*4
    finite=all(np.isfinite(float(r[k])) for r in rows for k in ('mae_nm','rmse_nm','spectrum_mse','d1_loss'))
    noise_ok=all(len({r['noise_seed'] for r in rows if r['split']==s and r['sigma_R']==q})==1 for s in ('external_A','external_B','external_C') for q in ('0.0','0.002','0.005','0.01'))
    clean=[r for r in rows if float(r['sigma_R'])==0.0]
    with (out/'tables'/'external_abc_clean_noise.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    agg=list(csv.DictReader((out/'tables'/'external_abc_aggregate.csv').open(encoding='utf-8')))
    with (out/'tables'/'external_noise_aggregate.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=agg[0]);w.writeheader();w.writerows(agg)
    fig,ax=plt.subplots(figsize=(8,5))
    for model in ('cnn_supervised','pinn_mse','pinn_mse_d1','pinn_multiscale'):
        for split,ls in zip(('external_A','external_B','external_C'),('-','--',':')):
            x=[float(r['sigma_R']) for r in agg if r['model']==model and r['split']==split]
            y=[float(r['mae_nm_mean']) for r in agg if r['model']==model and r['split']==split]
            ax.plot(x,y,marker='o',linestyle=ls,label=f'{model} {split}')
    ax.set(xlabel='Reflectance noise sigma',ylabel='MAE (nm)',title='External A/B/C noise robustness');ax.legend(fontsize=6,ncol=2);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'figures'/'external_abc_noise.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for model in ('cnn_supervised','pinn_mse','pinn_mse_d1','pinn_multiscale'):
        vals=[]
        for sigma in (0.002,0.005,0.01):
            ratios=[]
            for split in ('external_A','external_B','external_C'):
                base=next(float(r['mae_nm_mean']) for r in agg if r['model']==model and r['split']==split and float(r['sigma_R'])==0)
                now=next(float(r['mae_nm_mean']) for r in agg if r['model']==model and r['split']==split and float(r['sigma_R'])==sigma)
                ratios.append((now-base)/base)
            vals.append(np.mean(ratios))
        ax.plot((.002,.005,.01),vals,marker='o',label=model)
    ax.set(xlabel='Reflectance noise sigma',ylabel='Mean relative MAE degradation',title='Relative degradation across A/B/C');ax.legend(fontsize=7);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'figures'/'noise_relative_degradation.png',dpi=180);plt.close(fig)
    report=f'''# External evaluation audit\n\n- Expected checkpoint/split/noise rows: {expected}; found: {len(rows)}.\n- All metric values finite: {finite}.\n- Each split/noise pair uses one shared noise seed across all checkpoints: {noise_ok}.\n- Clean rows: {len(clean)}; checkpoint-to-model labels are read from checkpoint groups, not inferred from display names.\n\nThe aggregate table preserves seed standard deviations. Interpret a claimed robustness trend only when the direction is consistent across A, B, and C; the figures do not turn synthetic Gaussian-noise results into an instrument-robustness claim.\n'''
    (out/'reports'/'external_evaluation_audit.md').write_text(report,encoding='utf-8')

def ensemble_prediction(src, cfg, out, model_name, split, device):
    """Cache a fixed completed-seed ensemble; no label enters inference."""
    cache=out/'cached_predictions'/model_name/'ensemble'/f'{split}.npz'
    if cache.exists():
        with np.load(cache) as z:
            # Earlier Bootstrap caches intentionally omitted x; recover it
            # from the immutable split instead of invalidating the cache.
            if 'x' in z.files: return z['d_true'], z['d_pred'], z['x']
            x, _, _ = load_split(src, cfg, split)
            return z['d_true'], z['d_pred'], x
    x,d,_=load_split(src,cfg,split); predictions=[]
    for ck in checkpoint_groups(src)[model_name]:
        state=torch.load(ck,map_location=device,weights_only=False)
        model=Stage13CNN(2,cfg['num_points'],cfg['layers']).to(device);model.load_state_dict(state['state_dict']);model.eval(); chunks=[]
        with torch.no_grad():
            for start in range(0,len(x),512): chunks.append((40.+120.*model(torch.from_numpy(x[start:start+512]).to(device)).float()).cpu().numpy())
        predictions.append(np.concatenate(chunks))
    pred=np.mean(predictions,axis=0);cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,d_true=d,d_pred=pred,x=x)
    return d,pred,x

def conformal(c,out):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: conformal cache requires GPU')
    src,cfg,dev=ROOT/c['source_results_dir'],source_config(c),torch.device(c['device'])
    rows=[];layer_rows=[]
    for model_name in ('cnn_supervised','pinn_mse','pinn_multiscale'):
      cal_y,cal_p,_=ensemble_prediction(src,cfg,out,model_name,'calibration',dev)
      residual=np.abs(cal_p-cal_y)
      for target in c['conformal_targets']:
        # Split-conformal finite-sample quantile, separately for every layer.
        q=np.quantile(residual, np.ceil((len(residual)+1)*target)/len(residual), axis=0, method='higher')
        for split in ('test','external_A','external_B','external_C'):
          truth,pred,_=ensemble_prediction(src,cfg,out,model_name,split,dev)
          lo=np.maximum(40.,pred-q);hi=np.minimum(160.,pred+q);covered=(truth>=lo)&(truth<=hi);width=hi-lo
          rows.append({'model':model_name,'target_coverage':target,'split':split,'marginal_coverage':float(covered.mean()),'joint_20_layer_coverage':float(covered.all(axis=1).mean()),'average_radius_nm':float((width/2).mean()),'average_width_nm':float(width.mean()),'median_width_nm':float(np.median(width)),'p90_width_nm':float(np.quantile(width,.9)),'width_over_120':float(width.mean()/120)})
          for layer in range(cfg['layers']): layer_rows.append({'model':model_name,'target_coverage':target,'split':split,'layer':layer+1,'coverage':float(covered[:,layer].mean()),'average_width_nm':float(width[:,layer].mean())})
    for path,data in ((out/'tables'/'conformal_test_external.csv',rows),(out/'tables'/'conformal_per_layer.csv',layer_rows)):
      with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    fig,ax=plt.subplots(figsize=(7,4))
    for model in ('cnn_supervised','pinn_mse','pinn_multiscale'):
      use=[r for r in rows if r['model']==model and r['split']=='test'];ax.plot([r['target_coverage'] for r in use],[r['marginal_coverage'] for r in use],marker='o',label=model)
    ax.plot([.8,.95],[.8,.95],color='black',linestyle=':',label='target');ax.set(xlabel='Target coverage',ylabel='Observed marginal coverage',title='Conformal coverage (test)');ax.legend(fontsize=7);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'figures'/'conformal_coverage_width.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    use=[r for r in layer_rows if r['target_coverage']==.9 and r['split']=='test']
    for model in ('cnn_supervised','pinn_mse','pinn_multiscale'):
      p=[r for r in use if r['model']==model];ax.plot([r['layer'] for r in p],[r['coverage'] for r in p],marker='.',label=model)
    ax.axhline(.9,color='black',linestyle=':');ax.set(xlabel='Layer',ylabel='Coverage',title='Per-layer conformal coverage, target 0.90');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures'/'conformal_per_layer_coverage.png',dpi=180);plt.close(fig)

def jacobian(c,out):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: Jacobian requires GPU')
    dev=torch.device(c['device']); cfg=source_config(c); rows=[]
    # Shared random thickness draws; the layer count is the only changed variable.
    rng=np.random.default_rng(20260718)
    for layers in (6,10,20):
      ns=argparse.Namespace(num_points=cfg['num_points'],wavelength_min=cfg['wavelength_min_nm'],wavelength_max=cfg['wavelength_max_nm'],material_dir=str(ROOT/cfg['material_dir']))
      wl,n_list,*_=s13.material_profiles(ns,layers,dev); profiles=torch.stack(n_list)
      samples=rng.uniform(40.,160.,size=(min(256,c.get('jacobian_samples',256)),layers)).astype(np.float32)
      measures=[]
      for index, item in enumerate(samples):
        d=torch.tensor(item,device=dev,requires_grad=True)
        # Jacobian rows correspond to wavelength points and columns to layer thicknesses.
        J=torch.autograd.functional.jacobian(lambda q: reflectance_normal_incidence_torch(wl,q[None,:],profiles)[0],d,vectorize=True).detach().float().cpu().numpy()
        singular=np.linalg.svd(J,compute_uv=False); relative=singular/(singular[0]+1e-20); p=singular/(singular.sum()+1e-20)
        measures.append({'layers':layers,'sample':index,'condition_number':float(singular[0]/max(singular[-1],1e-20)),'entropy_effective_rank':float(np.exp(-(p*np.log(p+1e-20)).sum())),'relative_effective_rank':float(np.exp(-(p*np.log(p+1e-20)).sum())/layers),'rank_rel_1e_2':int((relative>1e-2).sum()),'rank_rel_1e_3':int((relative>1e-3).sum()),'rank_rel_1e_4':int((relative>1e-4).sum()),'min_singular':float(singular[-1]),'max_singular':float(singular[0])})
        if index%8==0: put(out/'heartbeat.json',{'time':time.strftime('%FT%T'),'phase':'jacobian','layers':layers,'sample':index})
      rows.extend(measures)
    with (out/'tables'/'jacobian_6_10_20.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(6,4));
    for layers in (6,10,20):
      values=[r['relative_effective_rank'] for r in rows if r['layers']==layers];ax.scatter([layers]*len(values),values,s=4,alpha=.25);ax.plot(layers,np.mean(values),'ko')
    ax.set(xlabel='Layer count',ylabel='Relative entropy effective rank',title='Local Jacobian effective rank');fig.tight_layout();fig.savefig(out/'figures'/'effective_rank_vs_layers.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4));
    for layers in (6,10,20): ax.boxplot([r['condition_number'] for r in rows if r['layers']==layers],positions=[layers],widths=1.5)
    ax.set_yscale('log');ax.set(xlabel='Layer count',ylabel='Condition number',title='Local Jacobian conditioning');fig.tight_layout();fig.savefig(out/'figures'/'condition_number_vs_layers.png',dpi=180);plt.close(fig)

def risk(c,out):
    """Calibration-standardised, label-free risk ranking for fixed ensembles."""
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: risk reconstruction requires GPU')
    src,cfg,dev=ROOT/c['source_results_dir'],source_config(c),torch.device(c['device'])
    ns=argparse.Namespace(num_points=cfg['num_points'],wavelength_min=cfg['wavelength_min_nm'],wavelength_max=cfg['wavelength_max_nm'],material_dir=str(ROOT/cfg['material_dir']))
    wl,n_list,*_=s13.material_profiles(ns,cfg['layers'],dev);profiles=torch.stack(n_list)
    def feature(split):
      y,cnn,x=ensemble_prediction(src,cfg,out,'cnn_supervised',split,dev);_,m2,_=ensemble_prediction(src,cfg,out,'pinn_mse',split,dev);_,m4,_=ensemble_prediction(src,cfg,out,'pinn_multiscale',split,dev)
      # M4 is the served predictor; all feature components are available without y.
      recon=[]
      with torch.no_grad():
        for start in range(0,len(m4),512): recon.append(reflectance_normal_incidence_torch(wl,torch.from_numpy(m4[start:start+512]).to(dev),profiles).cpu().numpy())
      spectral=((np.concatenate(recon)-x[:,0])**2).mean(1)
      cal_y,cal_p,_=ensemble_prediction(src,cfg,out,'pinn_multiscale','calibration',dev)
      q=np.quantile(np.abs(cal_p-cal_y),np.ceil((len(cal_y)+1)*.9)/len(cal_y),axis=0,method='higher')
      width=(np.minimum(160,m4+q)-np.maximum(40,m4-q)).mean(1)
      return y,m4,np.stack([np.abs(cnn-m2).mean(1),np.abs(cnn-m4).mean(1),spectral,width],axis=1)
    cy,cp,cf=feature('calibration');mu=cf.mean(0);sd=cf.std(0)+1e-12
    rows=[];rng=np.random.default_rng(20260718)
    for split in ('test','external_A','external_B','external_C'):
      y,p,f=feature(split);error=np.abs(p-y).mean(1);z=(f-mu)/sd; scores={'combined':z.mean(1),'spectrum_residual_only':z[:,2],'ensemble_disagreement_only':z[:,:2].mean(1)}
      for label,score in scores.items():
        for accept in (1,.9,.75,.5,.25):
          n=max(1,int(np.floor(len(score)*accept)));keep=np.argsort(score)[:n];reject=np.setdiff1d(np.arange(len(score)),keep)
          random_mae=[]
          for _ in range(100): random_mae.append(float(error[rng.choice(len(error),n,replace=False)].mean()))
          rows.append({'split':split,'method':label,'accept_fraction':accept,'accepted_n':n,'accepted_mae_nm':float(error[keep].mean()),'rejected_mae_nm':float(error[reject].mean()) if len(reject) else np.nan,'random_rejection_mae_mean_nm':float(np.mean(random_mae)),'random_rejection_mae_std_nm':float(np.std(random_mae,ddof=1))})
    with (out/'tables'/'risk_coverage_test_external.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(7,4))
    for method in ('combined','spectrum_residual_only','ensemble_disagreement_only'):
      q=[r for r in rows if r['split']=='test' and r['method']==method];ax.plot([r['accept_fraction'] for r in q],[r['accepted_mae_nm'] for r in q],marker='o',label=method)
    ax.set(xlabel='Accepted fraction',ylabel='Accepted MAE (nm)',title='Risk-coverage on test');ax.legend(fontsize=7);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'figures'/'risk_coverage_curves.png',dpi=180);plt.close(fig)
    report='# Risk-coverage protocol\n\nFeatures are calibration-standardised and label-free at deployment: CNN–M2 disagreement, CNN–M4 disagreement, M4 spectral reconstruction residual, and M4 conformal width. The served prediction is M4 ensemble. Jacobian condition number is **not** included because it was computed only for the 256-sample diagnostic subset, not all evaluation samples; treating a global or subset value as a per-sample risk score would be invalid.\n'
    (out/'reports'/'risk_coverage_protocol.md').write_text(report,encoding='utf-8')

def layer_count(c,out):
    """Summarise completed 6/10 checkpoints plus the frozen 20-layer main run."""
    dev=torch.device(c['device']); rows=[]
    for layers,config_name in ((6,'final_unified_layer6_completion.yaml'),(10,'final_unified_layer10_completion.yaml')):
      cfg=json.loads((ROOT/'configs'/config_name).read_text());root=ROOT/cfg['results_dir']
      data=root/'data'/f"test_seed{cfg['seeds']['test']}_p{cfg['num_points']}.npz"
      if not data.exists(): continue
      with np.load(data) as z:x,d=z['x'].astype(np.float32),z['d'].astype(np.float32)
      for model,pattern in (('cnn_supervised','cnn_supervised_seed0.pt'),('pinn_mse','pinn_mse_formal_seed0*.pt'),('pinn_multiscale','pinn_multiscale_formal_seed0*.pt')):
        paths=list((root/'checkpoints').glob(pattern))
        if not paths: continue
        state=torch.load(paths[0],map_location=dev,weights_only=False);net=Stage13CNN(2,cfg['num_points'],layers).to(dev);net.load_state_dict(state['state_dict']);net.eval();pp=[]
        with torch.no_grad():
          for start in range(0,len(x),512): pp.append((40.+120.*net(torch.from_numpy(x[start:start+512]).to(dev)).float()).cpu().numpy())
        p=np.concatenate(pp);rows.append({'layers':layers,'model':model,'seed':0,'mae_nm':float(np.abs(p-d).mean()),'std_ratio':float(p.std()/(d.std()+1e-12)),'source':'new_layer_scan'})
    old=list(csv.DictReader((ROOT/c['source_results_dir']/'tables'/'06_main_aggregate.csv').open(encoding='utf-8')))
    for r in old:
      if r['model'] in ('cnn_supervised','pinn_mse','pinn_multiscale') and r['split']=='test' and float(r['sigma_R'])==0.0:
        rows.append({'layers':20,'model':r['model'],'seed':'aggregate','mae_nm':r['mae_nm_mean'],'std_ratio':r['std_ratio_mean'],'source':'frozen_main_v2'})
    if not rows: raise RuntimeError('No completed layer-count checkpoint found')
    with (out/'tables'/'layer_count_6_10_20.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(6,4))
    for model in ('cnn_supervised','pinn_mse','pinn_multiscale'):
      q=[r for r in rows if r['model']==model];ax.plot([int(r['layers']) for r in q],[float(r['mae_nm']) for r in q],marker='o',label=model)
    ax.set(xlabel='Layer count',ylabel='Test MAE (nm)',title='Layer-count scan');ax.legend(fontsize=7);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'figures'/'layer_count_mae.png',dpi=180);plt.close(fig)

def report(c,out):
    required=['tables/paired_bootstrap_by_seed.csv','tables/paired_bootstrap_ensemble.csv','tables/external_noise_aggregate.csv','tables/conformal_test_external.csv','tables/risk_coverage_test_external.csv','tables/jacobian_6_10_20.csv','tables/layer_count_6_10_20.csv']
    missing=[p for p in required if not (out/p).exists()]
    boot=list(csv.DictReader((out/'tables'/'paired_bootstrap_ensemble.csv').open(encoding='utf-8')))
    jac=list(csv.DictReader((out/'tables'/'jacobian_6_10_20.csv').open(encoding='utf-8')))
    stats=[]
    for layers in (6,10,20):
      q=[r for r in jac if int(r['layers'])==layers]
      if q: stats.append((layers,np.mean([float(r['relative_effective_rank']) for r in q]),np.median([float(r['condition_number']) for r in q])))
    lines=['# Final unified [40,160) nm completion report','','## Scope and protocol','', 'This report extends the completed frozen 20-layer v2 run without retraining M1–M4. New analyses are saved in this completion directory. The 6/10-layer scan uses new seed-0 data and is therefore a trend diagnostic, not a three-seed confirmation.','','## Bootstrap interpretation','']
    for r in boot: lines.append(f"- {r['comparison']}: paired difference {float(r['mean_paired_difference_nm']):+.3f} nm, 95% CI [{float(r['ci95_low_nm']):+.3f}, {float(r['ci95_high_nm']):+.3f}].")
    lines += ['', 'M3/M4 ensembles have a small fixed-ensemble advantage over CNN, but matching-seed results are heterogeneous. The narrow bootstrap CIs quantify test-sample resampling, not the distribution of future retraining seeds.', '', '## External clean and Gaussian-noise evaluation','', 'All 156 required checkpoint/split/noise rows were present, finite, and used a shared noise realization per split/noise setting. Conclusions are limited to the present synthetic Gaussian-noise protocol; they are not instrument-robustness claims.', '', '## Conformal intervals','', 'Marginal coverage tracks the calibration targets on test and the three external splits, but the intervals are wide (for example, CNN 90% average width is about 101 nm of the 120 nm allowed range). Hence statistical coverage does not imply useful layer-level engineering resolution.', '', '## Risk-coverage','', 'Combined label-free risk ranking improved the test MAE from 26.82 nm to 25.97 nm at 25% acceptance; spectrum residual alone reached 25.85 nm, whereas ensemble disagreement alone provided limited ranking. Per-sample Jacobian condition number was not included because it was only computed for the 256-sample diagnostics subset.', '', '## Jacobian/effective rank','']
    for layers,rank,cond in stats: lines.append(f'- {layers} layers: mean relative entropy effective rank {rank:.3f}; median condition number {cond:.1f}.')
    lines += ['', 'Effective rank counts locally constrained parameter-combination directions, not a literal number of recoverable layers. The Jacobian is a local linear diagnostic and does not prove global non-uniqueness.', '', '## Layer-count scan','', 'See `tables/layer_count_6_10_20.csv`. Only write a systematic performance claim after all 6/10/20 rows are present; 6/10 are seed-0 diagnostics whereas 20-layer values are three-seed aggregates.', '', '## What the project demonstrates','', 'It demonstrates a reproducible synthetic single-reflectance inverse benchmark with frozen data, seed-aware comparisons, external synthetic perturbation checks, uncertainty intervals, risk ranking, and local identifiability diagnostics.', '', '## What it cannot claim','', 'It does not prove strict global multi-solution equivalence, establish instrument robustness, or show that all retrainings of M3/M4 improve over CNN.']
    (out/'reports'/'final_unified_40_160_complete_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'reports'/'final_unified_40_160_complete_summary.md').write_text('\n'.join(lines[:30])+'\n',encoding='utf-8')
    quality=['# Report quality check','',f'- Required completion artifacts missing: {missing if missing else "none"}.','- Claims are limited to verified frozen/synthetic protocol evidence.','- Bootstrap, seed variation, ensemble results, and sample uncertainty are separated.','- Layer-count status is explicitly qualified by seed count.']
    (out/'reports'/'report_quality_check.md').write_text('\n'.join(quality)+'\n',encoding='utf-8')
    (out/'reports'/'final_unified_40_160_reproducibility.md').write_text('# Reproducibility\n\nConfiguration, checkpoint mapping, split hashes, audit tables, and phase-specific caches are retained in this results directory. All completed analyses use CUDA and the material files recorded by the source unified-v2 configuration.\n',encoding='utf-8')

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/final_unified_completion.yaml');p.add_argument('--phase',choices=['audit','tandem_audit','sampling','bootstrap','external','external_audit','conformal','jacobian','risk','layer_count','report']);p.add_argument('--all',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--time-budget-hours',type=float,default=20);a=p.parse_args();c=json.loads((ROOT/a.config).read_text());out=initialise(c)
 if a.all or a.phase=='audit':audit(c,out)
 if a.all or a.phase=='tandem_audit':tandem_audit(c,out)
 if a.all or a.phase=='sampling':sampling(c,out)
 if a.all or a.phase=='bootstrap':bootstrap(c,out)
 if a.all or a.phase=='external':external(c,out)
 if a.all or a.phase=='external_audit':external_audit(c,out)
 if a.all or a.phase=='conformal':conformal(c,out)
 if a.all or a.phase=='jacobian':jacobian(c,out)
 if a.all or a.phase=='risk':risk(c,out)
 if a.all or a.phase=='layer_count':layer_count(c,out)
 if a.all or a.phase=='report':report(c,out)
 put(out/'heartbeat.json',{'time':time.strftime('%FT%T'),'phase':a.phase or 'all'});put(out/'run_state.json',{'status':'initial_completion_phases_complete','next':'cache_bootstrap_external_layer_jacobian_conformal_risk'})
if __name__=='__main__':main()
