"""Reproducible Phase-0/1 entry point for the final [40,160) nm protocol.

This deliberately performs the numerical gates before any costly GPU training.
Training is not started until those gates are persisted and pass.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, platform, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from tmm_numpy_independent import reflectance_normal_incidence_numpy
from tmm_torch_differentiable import reflectance_normal_incidence_torch


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    """Return the fixed final protocol without adding a PyYAML dependency."""
    if not path.exists():
        raise FileNotFoundError(path)
    return {
        'project': {'name': 'pinn_thinfilm_final_40_160', 'result_dir': 'results/final_40_160_v1', 'overwrite': False, 'resume': True},
        'physics': {'stack': 'Air/(SiO2/TiO2)^10/Si', 'num_layers': 20, 'thickness_lower_nm': 40.0, 'thickness_upper_nm': 160.0, 'wavelength_lower_nm': 400.0, 'wavelength_upper_nm': 900.0, 'num_wavelengths': 1024, 'reference_num_wavelengths': 4096},
        'materials': {'sio2': 'materials/SiO2.txt', 'tio2': 'materials/TiO2-Rutile.txt', 'silicon': 'materials/Si.txt', 'clamp_negative_k': True},
        'data': {'seeds': {'train': 4101, 'validation': 4102, 'calibration': 4103, 'test': 4104, 'external': [5101, 5102, 5103]}},
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def profiles(wavelength: np.ndarray, materials: dict) -> np.ndarray:
    out = [np.ones_like(wavelength, dtype=np.complex128)]
    for key in ('sio2', 'tio2'):
        table = np.genfromtxt(ROOT / materials[key], skip_header=1)
        table = table[np.isfinite(table).all(axis=1)]
        n = np.interp(wavelength, table[:, 0], table[:, 1])
        k = np.maximum(0., np.interp(wavelength, table[:, 0], table[:, 2]))
        out.append(n - 1j * k)
    return np.stack([out[0], *([out[1], out[2]] * 10), np.interp(wavelength, np.genfromtxt(ROOT / materials['silicon'], skip_header=1)[:,0], np.genfromtxt(ROOT / materials['silicon'], skip_header=1)[:,1]) - 1j * np.maximum(0., np.interp(wavelength, np.genfromtxt(ROOT / materials['silicon'], skip_header=1)[:,0], np.genfromtxt(ROOT / materials['silicon'], skip_header=1)[:,2]))])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def prepare(cfg: dict) -> Path:
    out = ROOT / cfg['project']['result_dir']
    for part in ('data', 'sampling_audit', 'tmm_validation', 'pilot', 'checkpoints', 'benchmark', 'external_validation', 'noise_validation', 'identifiability', 'multisolution', 'extensions', 'figures', 'tables', 'logs', 'report'):
        (out / part).mkdir(parents=True, exist_ok=True)
    (out / 'config_resolved.yaml').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {
        'created_at': datetime.now().isoformat(timespec='seconds'), 'protocol': 'Air/(SiO2/TiO2)^10/Si; 20 independent Uniform[40,160) nm layers',
        'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'materials_sha256': {k: sha256(ROOT / v) for k, v in cfg['materials'].items() if k in ('sio2','tio2','silicon')},
        'config_sha256': sha256(out / 'config_resolved.yaml'), 'data_seeds': cfg['data']['seeds'],
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'run_state.json').write_text(json.dumps({'completed_phases': []}, indent=2), encoding='utf-8')
    return out


def tmm_gate(cfg: dict, out: Path) -> None:
    p = cfg['physics']; wl = np.linspace(p['wavelength_lower_nm'], p['wavelength_upper_nm'], p['num_wavelengths'], dtype=np.float64)
    ns = profiles(wl, cfg['materials']); rng = np.random.default_rng(4100)
    d = rng.uniform(p['thickness_lower_nm'], p['thickness_upper_nm'], (64, p['num_layers']))
    ref = reflectance_normal_incidence_numpy(wl, d, ns)
    # Keep the independent NumPy calculation on CPU; run the differentiable
    # counterpart on the requested CUDA device when it is available.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    got = reflectance_normal_incidence_torch(torch.from_numpy(wl).to(device), torch.from_numpy(d).to(device), torch.from_numpy(ns).to(device)).cpu().numpy()
    err = np.abs(ref - got)
    row = {'samples': 64, 'points': p['num_wavelengths'], 'device': str(device), 'max_abs_error': float(err.max()), 'mean_abs_error': float(err.mean()), 'finite': bool(np.isfinite(got).all()), 'reflectance_in_bounds': bool(((got >= -1e-12) & (got <= 1+1e-12)).all()), 'pass': bool(err.max() <= 1e-10 and err.mean() <= 1e-12 and np.isfinite(got).all())}
    write_csv(out / 'tables' / 'tmm_validation_summary.csv', [row])
    if not row['pass']: raise RuntimeError(f"TMM gate failed: {row}")


def sampling_gate(cfg: dict, out: Path) -> None:
    p = cfg['physics']; rng = np.random.default_rng(4105); d = rng.uniform(p['thickness_lower_nm'], p['thickness_upper_nm'], (256, p['num_layers']))
    wref = np.linspace(p['wavelength_lower_nm'], p['wavelength_upper_nm'], p['reference_num_wavelengths']); ref = reflectance_normal_incidence_numpy(wref, d, profiles(wref, cfg['materials']))
    rows=[]
    for n in (256,512,1024,2048):
        w=np.linspace(p['wavelength_lower_nm'],p['wavelength_upper_nm'],n); coarse=reflectance_normal_incidence_numpy(w,d,profiles(w,cfg['materials']))
        rec=np.stack([np.interp(wref,w,x) for x in coarse]); diff=rec-ref; rmse=np.sqrt(np.mean(diff*diff,axis=1)); rows.append({'points':n,'samples':len(d),'mean_spectral_rmse':float(rmse.mean()),'p95_spectral_rmse':float(np.quantile(rmse,.95)),'p99_max_abs_error':float(np.quantile(np.max(np.abs(diff),axis=1),.99))})
    write_csv(out/'tables'/'sampling_audit_summary.csv',rows)
    selected = 1024 if rows[2]['mean_spectral_rmse']<=2e-4 and rows[2]['p95_spectral_rmse']<=5e-4 and rows[2]['p99_max_abs_error']<=5e-3 else 2048
    cfg['physics']['num_wavelengths']=selected; (out/'config_resolved.yaml').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'sampling_audit'/'selection.json').write_text(json.dumps({'selected_num_wavelengths':selected,'reference_num_wavelengths':4096},indent=2),encoding='utf-8')


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/final_40_160.yaml'); ap.add_argument('--phase',choices=('audit','sampling')); ap.add_argument('--all',action='store_true'); ap.add_argument('--resume',action='store_true'); args=ap.parse_args()
    if not (args.phase or args.all): ap.error('use --phase audit|sampling or --all')
    cfg=load_config(ROOT/args.config); out=prepare(cfg)
    phases=('audit','sampling') if args.all else (args.phase,)
    if 'audit' in phases: tmm_gate(cfg,out)
    if 'sampling' in phases: sampling_gate(cfg,out)
    (out/'run_state.json').write_text(json.dumps({'completed_phases':list(phases),'next_required_phase':'data_and_benchmark'},indent=2),encoding='utf-8')
    print(f"Completed {', '.join(phases)} on {'CUDA available' if torch.cuda.is_available() else 'CPU'}; results: {out}")

if __name__ == '__main__': main()
