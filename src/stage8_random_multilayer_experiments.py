"""Stage 8: R-only inversion for random SiO2/TiO2 multilayer thicknesses.

This stage returns to a literature-aligned 8-20 layer setting before scaling
back to deeper stacks. Each layer thickness is independently sampled.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from materials import (
    MATERIAL_FILE_MAP,
    default_material_dir,
    get_k_clamp_events,
    load_material_nk,
    reset_k_clamp_events,
)
from tmm_multilayer import (
    _as_complex_profile,
    _interface_matrix,
    _matmul2,
    _right_multiply_propagation,
    coherent_multilayer_reflectance,
)
from tmm_oblique import coherent_multilayer_reflectance_oblique

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def alpha_tag(alpha):
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_torch_save(obj, path):
    """Save torch objects more robustly on Windows.

    PyTorch's default zip writer can occasionally fail to open nested paths on
    Windows when the file is briefly unavailable. Writing a temporary file with
    the legacy serializer and then replacing the target avoids partial files.
    Windows can still briefly deny replace() while virus scanning or indexing a
    new file, so retry before falling back to a direct legacy save.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(8):
        tmp_path = path.with_name(f"{path.name}.tmp.{int(time.time() * 1_000_000)}.{attempt}")
        try:
            torch.save(obj, str(tmp_path), _use_new_zipfile_serialization=False)
            tmp_path.replace(path)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.25 * (attempt + 1))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    try:
        torch.save(obj, str(path), _use_new_zipfile_serialization=False)
    except OSError:
        if last_error is not None:
            raise last_error
        raise


def cleanup_stale_torch_temp_files(root):
    for tmp_path in Path(root).rglob("*.pt.tmp*"):
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def count_trainable_parameters(model):
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage8_material_records(material_dir):
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    names = ["SiO2", "TiO2-Rutile", "Si"]
    records = {}
    hashes = {}
    for name in names:
        path = material_dir / MATERIAL_FILE_MAP[name]
        records[name] = str(path)
        hashes[name] = sha256_file(path) if path.exists() else ""
    return records, hashes


def unique_k_clamp_events(events):
    unique = {}
    for event in events:
        key = (
            event.get("material_name"),
            event.get("path"),
            event.get("min_k_before_clamp"),
            event.get("wavelength_min_nm"),
            event.get("wavelength_max_nm"),
            event.get("interpolation_method"),
        )
        unique[key] = event
    return list(unique.values())


def print_material_runtime_info(args, k_events):
    material_files, _ = stage8_material_records(args.material_dir)
    print("Material source: using materials/*.txt n/k files.")
    print("Constant fallback: False")
    print(f"wavelength range: {args.wavelength_min:g}-{args.wavelength_max:g} nm")
    print("interpolation method: cubic")
    for name, path in material_files.items():
        print(f"material file {name}: {path}")
    unique_events = unique_k_clamp_events(k_events)
    if unique_events:
        for event in unique_events:
            print(
                "k clamp occurred: "
                f"material={event['material_name']}, "
                f"min_k_before_clamp={event['min_k_before_clamp']:.6g}, "
                f"wavelength_range={event['wavelength_min_nm']:.1f}-{event['wavelength_max_nm']:.1f} nm"
            )
    else:
        print("k clamp occurred: False")


def training_mode_from_args(args):
    if getattr(args, "diagnose_rt", False):
        return "diagnose_rt"
    if getattr(args, "run_model_type_sweep", False):
        return "model_type_sweep"
    if getattr(args, "run_input_mode_sweep", False):
        return "input_mode_sweep"
    if getattr(args, "run_layer_sweep", False):
        return "layer_sweep"
    if getattr(args, "run_thickness_range_sweep", False):
        return "thickness_range_sweep"
    return getattr(args, "training_mode", "direct")


def save_manifest(args, output_dir, training_mode=None, k_events=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    material_files, material_hashes = stage8_material_records(args.material_dir)
    events = unique_k_clamp_events(k_events if k_events is not None else get_k_clamp_events())
    manifest = {
        "script_name": Path(__file__).name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "command_line": " ".join(sys.argv),
        "seed": args.seed,
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "wavelength_min": args.wavelength_min,
        "wavelength_max": args.wavelength_max,
        "num_periods": args.num_periods,
        "num_layers": 2 * args.num_periods,
        "thickness_min": args.thickness_min,
        "thickness_max": args.thickness_max,
        "input_mode": args.input_mode,
        "model_type": args.model_type,
        "training_mode": training_mode or training_mode_from_args(args),
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "tandem_beta": getattr(args, "tandem_beta", None),
        "material_dir": str(Path(args.material_dir)),
        "material_files": material_files,
        "material_file_sha256": material_hashes,
        "use_material_files_or_material_dir": True,
        "constant_fallback": False,
        "interpolation_method": "cubic",
        "k_clamp_occurred": bool(events),
        "k_clamp_events": events,
        "tmm_assumptions": {
            "normal_incidence": True,
            "coherent_tmm": True,
            "s_polarization_or_scalar_normal_incidence": True,
            "smooth_interfaces": True,
        },
        "notes": [
            "T is currently approximately 1 - R under current implementation",
        ],
    }
    for key in [
        "angles",
        "extension_angle_set",
        "extension_input_mode",
        "extension_beta",
        "extension_beta_source",
        "total_layers",
        "num_channels",
        "task_description",
        "random_error_total_layers",
        "random_error_beta",
        "structure_total_layers",
        "structure_beta",
        "structure_angle_set",
        "structure_input_mode",
        "structure_hidden_size",
        "structure_num_lstm_layers",
        "structure_dropout",
        "seed_validation_total_layers",
        "seed_validation_beta",
        "seed_validation_angle_set",
        "seed_validation_input_mode",
        "seed_validation_hidden_size",
        "seed_validation_num_lstm_layers",
        "seed_validation_dropout",
        "num_parameters",
        "train_time_seconds",
    ]:
        if hasattr(args, key):
            manifest[key] = getattr(args, key)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def safe_pearson_corr(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return np.nan
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if np.std(y_true) < eps or np.std(y_pred) < eps:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def safe_nanmean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def parse_range(text):
    low, high = str(text).split("-", 1)
    low, high = float(low), float(high)
    if high <= low:
        raise ValueError(f"Invalid range: {text}")
    return low, high


def parse_str_csv(text):
    return [item.strip() for item in str(text).split(",") if item.strip()]


def build_layer_materials(num_periods):
    return ["SiO2", "TiO2"] * num_periods


def material_to_table_name(material):
    return "TiO2-Rutile" if material == "TiO2" else material


def load_n_list(layer_materials, wavelength, material_dir, device):
    reset_k_clamp_events()
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    n_list = [load_material_nk("Air", wavelength, material_dir).to(device)]
    for material in layer_materials:
        n_list.append(load_material_nk(material_to_table_name(material), wavelength, material_dir).to(device))
    n_list.append(load_material_nk("Si", wavelength, material_dir).to(device))
    print_material_runtime_info(
        argparse.Namespace(
            material_dir=str(material_dir),
            wavelength_min=float(wavelength.detach().cpu().min()),
            wavelength_max=float(wavelength.detach().cpu().max()),
        ),
        get_k_clamp_events(),
    )
    return n_list


def make_wavelength(args, device):
    return torch.linspace(args.wavelength_min, args.wavelength_max, args.num_points, dtype=torch.float32, device=device)


def coherent_multilayer_rt(wavelength, thickness, n_list):
    """Return R and a normal-incidence coherent-TMM transmission estimate.

    The reflectance uses the same matrix convention as project TMM:
    r = M[1,0] / M[0,0]. The amplitude transmission is estimated as
    t = 1 / M[0,0], and power transmission uses Re(N_sub/N_inc)*|t|^2.
    For absorbing Si this is a practical normal-incidence estimate used only
    for Stage 8 input comparison, not a full incoherent backside model.
    """
    if not torch.is_tensor(wavelength):
        wavelength = torch.tensor(wavelength, dtype=torch.float32)
    if not torch.is_tensor(thickness):
        thickness = torch.tensor(thickness, dtype=torch.float32)

    device = thickness.device
    wavelength = wavelength.to(device=device, dtype=torch.float32).view(1, -1)
    thickness = thickness.to(device=device, dtype=torch.float32)
    batch_size, num_layers = thickness.shape
    num_points = wavelength.shape[1]
    if len(n_list) != num_layers + 2:
        raise ValueError("n_list length must be num_layers + 2.")

    n_profiles = [_as_complex_profile(n, device, num_points) for n in n_list]
    one = torch.ones((batch_size, num_points), device=device, dtype=torch.complex64)
    zero = torch.zeros((batch_size, num_points), device=device, dtype=torch.complex64)
    matrix = (one, zero, zero, one)
    for layer_idx in range(num_layers):
        interface = _interface_matrix(n_profiles[layer_idx], n_profiles[layer_idx + 1], batch_size)
        matrix = _matmul2(matrix, interface)
        d_layer = thickness[:, layer_idx].view(-1, 1)
        matrix = _right_multiply_propagation(matrix, n_profiles[layer_idx + 1], d_layer, wavelength)
    final_interface = _interface_matrix(n_profiles[-2], n_profiles[-1], batch_size)
    matrix = _matmul2(matrix, final_interface)

    m11, _, m21, _ = matrix
    r_total = m21 / m11
    t_total = 1.0 / m11
    r_power = torch.abs(r_total) ** 2
    t_factor = torch.real(n_profiles[-1] / n_profiles[0]).expand(batch_size, -1)
    t_power = t_factor * torch.abs(t_total) ** 2
    r_power = torch.nan_to_num(r_power, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    t_power = torch.nan_to_num(t_power, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    return r_power, t_power


def build_input_from_rt(r, t, input_mode):
    if input_mode == "R":
        return r
    if input_mode == "T":
        return t
    if input_mode == "RT":
        return np.concatenate([r, t], axis=1)
    raise ValueError(f"Unsupported input_mode: {input_mode}")


def split_input_tensor(x, args):
    if args.input_mode == "R":
        return x, None
    if args.input_mode == "T":
        return None, x
    if args.input_mode == "RT":
        return x[:, : args.num_points], x[:, args.num_points :]
    raise ValueError(f"Unsupported input_mode: {args.input_mode}")


def spectrum_loss_for_mode(args, recon_r, recon_t, input_x):
    target_r, target_t = split_input_tensor(input_x, args)
    if args.input_mode == "R":
        return torch.mean((recon_r - target_r) ** 2)
    if args.input_mode == "T":
        return torch.mean((recon_t - target_t) ** 2)
    return torch.mean((torch.cat([recon_r, recon_t], dim=1) - input_x) ** 2)


class ThicknessMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class SpectralCNNRegressor(nn.Module):
    def __init__(self, input_mode, num_points, output_dim, num_channels=None):
        super().__init__()
        self.input_mode = input_mode
        self.num_points = num_points
        in_channels = num_channels if num_channels is not None else (2 if input_mode == "RT" else 1)
        self.in_channels = in_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.in_channels, self.num_points)
        return torch.sigmoid(self.head(self.encoder(x)))


class SpectralLSTMRegressor(nn.Module):
    def __init__(self, num_points, output_dim, num_channels, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_points = num_points
        self.num_channels = num_channels
        self.lstm = nn.LSTM(
            input_size=num_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.num_channels, self.num_points).transpose(1, 2)
        sequence, _ = self.lstm(x)
        pooled = sequence.mean(dim=1)
        return torch.sigmoid(self.head(pooled))


class SpectralCNNLSTMRegressor(nn.Module):
    def __init__(self, num_points, output_dim, num_channels, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_points = num_points
        self.num_channels = num_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(num_channels, hidden_size, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=7, padding=3),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.num_channels, self.num_points)
        features = self.encoder(x).transpose(1, 2)
        sequence, _ = self.lstm(features)
        pooled = sequence.mean(dim=1)
        return torch.sigmoid(self.head(pooled))


class ForwardSurrogateMLP(nn.Module):
    def __init__(self, num_layers, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_layers, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )

    def forward(self, d_norm):
        return torch.sigmoid(self.net(d_norm))


def make_model(args, data):
    if args.model_type == "mlp":
        return ThicknessMLP(data["input_dim"], data["num_layers"])
    if args.model_type == "cnn":
        return SpectralCNNRegressor(
            args.input_mode,
            args.num_points,
            data["num_layers"],
            num_channels=data.get("num_channels"),
        )
    if args.model_type == "lstm":
        return SpectralLSTMRegressor(
            args.num_points,
            data["num_layers"],
            data.get("num_channels", 1),
            hidden_size=getattr(args, "structure_hidden_size", 128),
            num_layers=getattr(args, "structure_num_lstm_layers", 2),
            dropout=getattr(args, "structure_dropout", 0.1),
        )
    if args.model_type == "cnn_lstm":
        return SpectralCNNLSTMRegressor(
            args.num_points,
            data["num_layers"],
            data.get("num_channels", 1),
            hidden_size=getattr(args, "structure_hidden_size", 128),
            num_layers=getattr(args, "structure_num_lstm_layers", 2),
            dropout=getattr(args, "structure_dropout", 0.1),
        )
    raise ValueError(f"Unsupported model_type: {args.model_type}")


def thickness_norm_to_nm(norm, thickness_min, thickness_max):
    return thickness_min + norm * (thickness_max - thickness_min)


def thickness_nm_to_norm(thickness, thickness_min, thickness_max):
    return (thickness - thickness_min) / (thickness_max - thickness_min)


def simulate_rt(wavelength, thickness, n_list, batch_size, device):
    r_batches, t_batches = [], []
    with torch.no_grad():
        for start in range(0, len(thickness), batch_size):
            d = torch.from_numpy(thickness[start : start + batch_size]).float().to(device)
            r, t = coherent_multilayer_rt(wavelength, d, n_list)
            r_batches.append(r.cpu().numpy().astype(np.float32))
            t_batches.append(t.cpu().numpy().astype(np.float32))
    return np.concatenate(r_batches, axis=0), np.concatenate(t_batches, axis=0)


def make_multiangle_channels(input_mode, angles):
    angles = [float(angle) for angle in angles]
    if input_mode == "single_0deg":
        return [(0.0, "s")]
    if input_mode == "multi_angle_s":
        return [(angle, "s") for angle in angles]
    if input_mode == "multi_angle_sp":
        channels = []
        for angle in angles:
            if abs(angle) < 1e-12:
                channels.append((0.0, "s"))
            else:
                channels.extend([(angle, "s"), (angle, "p")])
        return channels
    raise ValueError(f"Unsupported multiangle input_mode: {input_mode}")


def multiangle_channel_label(channel):
    angle, pol = channel
    return f"{angle:g}{pol}"


def simulate_multiangle_reflectance(wavelength, thickness, n_list, channels, batch_size, device):
    channel_batches = []
    with torch.no_grad():
        for angle, pol in channels:
            batches = []
            for start in range(0, len(thickness), batch_size):
                d = torch.from_numpy(thickness[start : start + batch_size]).float().to(device)
                r = coherent_multilayer_reflectance_oblique(
                    wavelength,
                    d,
                    n_list,
                    theta_deg=angle,
                    polarization=pol,
                )
                batches.append(r.cpu().numpy().astype(np.float32))
            channel_batches.append(np.concatenate(batches, axis=0))
    spectra = np.stack(channel_batches, axis=1)
    inputs = spectra.reshape(spectra.shape[0], -1)
    return inputs, spectra


def multiangle_reflectance_tensor(wavelength, thickness, n_list, channels):
    spectra = []
    for angle, pol in channels:
        spectra.append(
            coherent_multilayer_reflectance_oblique(
                wavelength,
                thickness,
                n_list,
                theta_deg=angle,
                polarization=pol,
            )
        )
    stacked = torch.stack(spectra, dim=1)
    return stacked.reshape(stacked.shape[0], -1)


def generate_dataset(args):
    set_seed(args.seed + args.num_periods)
    device = torch.device(args.device)
    layer_materials = build_layer_materials(args.num_periods)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed + args.num_periods)
    num_layers = 2 * args.num_periods
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.num_samples, num_layers)).astype(np.float32)
    r_spectra, t_spectra = simulate_rt(wavelength, thickness, n_list, args.sim_batch_size, device)
    inputs = build_input_from_rt(r_spectra, t_spectra, args.input_mode).astype(np.float32)

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "num_periods": args.num_periods,
        "num_layers": num_layers,
        "input_mode": args.input_mode,
        "input_dim": inputs.shape[1],
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (inputs[train_idx], thickness[train_idx]),
        "val": (inputs[val_idx], thickness[val_idx]),
        "test": (inputs[test_idx], thickness[test_idx]),
        "test_R": r_spectra[test_idx],
        "test_T": t_spectra[test_idx],
    }


def generate_multiangle_dataset(args):
    set_seed(args.seed + args.num_periods)
    device = torch.device(args.device)
    layer_materials = build_layer_materials(args.num_periods)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed + args.num_periods)
    num_layers = 2 * args.num_periods
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.num_samples, num_layers)).astype(np.float32)
    channels = make_multiangle_channels(args.input_mode, parse_float_csv(args.angles))
    inputs, spectra = simulate_multiangle_reflectance(
        wavelength,
        thickness,
        n_list,
        channels,
        args.sim_batch_size,
        device,
    )
    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    train_x, train_y = inputs[train_idx], thickness[train_idx]
    val_x, val_y = inputs[val_idx], thickness[val_idx]
    test_x, test_y = inputs[test_idx], thickness[test_idx]
    test_multiangle_spectra = test_x.reshape(test_x.shape[0], len(channels), args.num_points)
    return {
        "num_periods": args.num_periods,
        "num_layers": num_layers,
        "input_mode": args.input_mode,
        "input_dim": inputs.shape[1],
        "num_channels": len(channels),
        "multiangle_channels": channels,
        "multiangle_channel_labels": [multiangle_channel_label(channel) for channel in channels],
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (train_x, train_y),
        "val": (val_x, val_y),
        "test": (test_x, test_y),
        "test_multiangle_spectra": test_multiangle_spectra,
    }


def make_loader(spectra, thickness, batch_size, shuffle=False, seed=42):
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def save_training_loss(history, output_dir, prefix, warmup_epochs=0):
    if not history:
        return
    output_dir = Path(output_dir)
    write_csv(output_dir / f"{prefix}_loss.csv", history, list(history[0].keys()))
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(7, 4))
    for key in history[0].keys():
        if key != "epoch":
            plt.plot(epochs, [row[key] for row in history], label=key)
    if warmup_epochs:
        plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up end")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"{prefix} loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_loss.png", dpi=200)
    plt.close()
    if prefix == "pinn":
        plt.figure(figsize=(7, 4))
        for key in ["loss_total", "loss_thickness", "loss_spectrum"]:
            plt.plot(epochs, [row[key] for row in history], label=key)
        if warmup_epochs:
            plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up end")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("PINN loss components")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "pinn_loss_components.png", dpi=200)
        plt.close()


def train_model(args, data, model_path, alpha, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    model = make_model(args, data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = make_loader(*data["train"], args.batch_size, shuffle=True, seed=seed)
    history = []
    is_pinn = alpha is not None
    label = "PINN" if is_pinn else "NN"

    for epoch in tqdm(range(1, args.epochs + 1), desc=label):
        model.train()
        total_losses, thickness_losses, spectrum_losses = [], [], []
        for input_x, true_nm in train_loader:
            input_x = input_x.to(device)
            true_nm = true_nm.to(device)
            pred_norm = model(input_x)
            true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
            loss_thickness = torch.mean((pred_norm - true_norm) ** 2)
            loss_spectrum = torch.tensor(0.0, device=device)
            if is_pinn and epoch > args.warmup_epochs:
                pred_nm = thickness_norm_to_nm(pred_norm, args.thickness_min, args.thickness_max)
                recon_r, recon_t = coherent_multilayer_rt(data["wavelength"], pred_nm, data["n_list"])
                loss_spectrum = spectrum_loss_for_mode(args, recon_r, recon_t, input_x)
                loss = loss_thickness + alpha * loss_spectrum
            else:
                loss = loss_thickness
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_losses.append(float(loss.detach().cpu()))
            thickness_losses.append(float(loss_thickness.detach().cpu()))
            spectrum_losses.append(float(loss_spectrum.detach().cpu()))
        row = {"epoch": epoch}
        if is_pinn:
            row.update(
                {
                    "loss_total": float(np.mean(total_losses)),
                    "loss_thickness": float(np.mean(thickness_losses)),
                    "loss_spectrum": float(np.mean(spectrum_losses)),
                }
            )
        else:
            row = {"epoch": epoch, "loss_thickness": float(np.mean(thickness_losses))}
        history.append(row)

    safe_torch_save(model.state_dict(), model_path)
    save_training_loss(history, output_dir, "pinn" if is_pinn else "nn", args.warmup_epochs if is_pinn else 0)


def train_forward_surrogate(args, data, model_path, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    model = ForwardSurrogateMLP(data["num_layers"], data["input_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_x, train_nm = data["train"]
    val_x, val_nm = data["val"]
    train_loader = make_loader(train_x, train_nm, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_x, val_nm, args.batch_size)
    history = []
    best_val = float("inf")
    best_train = float("inf")

    for epoch in tqdm(range(1, args.epochs + 1), desc="Forward surrogate"):
        model.train()
        train_losses = []
        for input_x, true_nm in train_loader:
            input_x = input_x.to(device)
            true_nm = true_nm.to(device)
            true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
            pred_x = model(true_norm)
            loss = torch.mean((pred_x - input_x) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for input_x, true_nm in val_loader:
                input_x = input_x.to(device)
                true_nm = true_nm.to(device)
                true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
                pred_x = model(true_norm)
                val_losses.append(float(torch.mean((pred_x - input_x) ** 2).detach().cpu()))
        train_mse = float(np.mean(train_losses))
        val_mse = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            best_train = train_mse
            safe_torch_save(model.state_dict(), model_path)

    save_training_loss(history, output_dir, "forward_surrogate")
    return best_train, best_val


def train_tandem_inverse(args, data, inverse_path, forward_path, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    forward_model = ForwardSurrogateMLP(data["num_layers"], data["input_dim"]).to(device)
    forward_model.load_state_dict(torch.load(forward_path, map_location=device))
    forward_model.eval()
    for param in forward_model.parameters():
        param.requires_grad = False

    inverse_model = make_model(args, data).to(device)
    optimizer = torch.optim.Adam(inverse_model.parameters(), lr=args.lr)
    train_loader = make_loader(*data["train"], args.batch_size, shuffle=True, seed=seed)
    history = []
    label = "Tandem inverse" if args.training_mode == "tandem" else "Hybrid tandem inverse"

    for epoch in tqdm(range(1, args.epochs + 1), desc=label):
        inverse_model.train()
        total_losses, thickness_losses, surrogate_losses = [], [], []
        for input_x, true_nm in train_loader:
            input_x = input_x.to(device)
            true_nm = true_nm.to(device)
            pred_norm = inverse_model(input_x)
            recon_x = forward_model(pred_norm)
            loss_surrogate = torch.mean((recon_x - input_x) ** 2)
            true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
            loss_thickness = torch.mean((pred_norm - true_norm) ** 2)
            if args.training_mode == "tandem":
                loss = loss_surrogate
            elif args.training_mode == "hybrid_tandem":
                loss = loss_thickness + args.tandem_beta * loss_surrogate
            else:
                raise ValueError(f"Unsupported tandem training mode: {args.training_mode}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_losses.append(float(loss.detach().cpu()))
            thickness_losses.append(float(loss_thickness.detach().cpu()))
            surrogate_losses.append(float(loss_surrogate.detach().cpu()))
        history.append(
            {
                "epoch": epoch,
                "loss_total": float(np.mean(total_losses)),
                "loss_thickness": float(np.mean(thickness_losses)),
                "loss_surrogate_spectrum": float(np.mean(surrogate_losses)),
            }
        )

    safe_torch_save(inverse_model.state_dict(), inverse_path)
    save_training_loss(history, output_dir, "tandem_inverse")


def train_multiangle_direct_pinn_inverse(args, data, model_path, weight, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    model = make_model(args, data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = make_loader(*data["train"], args.batch_size, shuffle=True, seed=seed)
    history = []

    for epoch in tqdm(range(1, args.epochs + 1), desc=f"Multiangle PINN alpha={weight:g}"):
        model.train()
        total_losses, thickness_losses, spectrum_losses = [], [], []
        for input_x, true_nm in train_loader:
            input_x = input_x.to(device)
            true_nm = true_nm.to(device)
            pred_norm = model(input_x)
            true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
            loss_thickness = torch.mean((pred_norm - true_norm) ** 2)
            loss_spectrum = torch.tensor(0.0, device=device)
            if weight > 0 and epoch > args.warmup_epochs:
                pred_nm = thickness_norm_to_nm(pred_norm, args.thickness_min, args.thickness_max)
                recon_x = multiangle_reflectance_tensor(
                    data["wavelength"],
                    pred_nm,
                    data["n_list"],
                    data["multiangle_channels"],
                )
                loss_spectrum = torch.mean((recon_x - input_x) ** 2)

            # Multi-angle direct PINN objective:
            # L_total = L_thickness + weight * L_spectrum, where L_spectrum
            # compares predicted-thickness oblique-TMM spectra with the input
            # multi-angle / multi-polarization reflectance channels.
            loss = loss_thickness + weight * loss_spectrum
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_losses.append(float(loss.detach().cpu()))
            thickness_losses.append(float(loss_thickness.detach().cpu()))
            spectrum_losses.append(float(loss_spectrum.detach().cpu()))

        history.append(
            {
                "epoch": epoch,
                "loss_total": float(np.mean(total_losses)),
                "loss_thickness": float(np.mean(thickness_losses)),
                "loss_spectrum": float(np.mean(spectrum_losses)),
            }
        )

    safe_torch_save(model.state_dict(), model_path)
    save_training_loss(history, output_dir, "multiangle_pinn", args.warmup_epochs if weight > 0 else 0)


def predict_model(args, data, model_path):
    device = torch.device(args.device)
    model = make_model(args, data).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    spectra, _ = data["test"]
    loader = make_loader(spectra, np.zeros((len(spectra), data["num_layers"]), dtype=np.float32), args.batch_size)
    preds = []
    with torch.no_grad():
        for batch_spectra, _ in loader:
            pred_norm = model(batch_spectra.to(device))
            pred_nm = thickness_norm_to_nm(pred_norm, args.thickness_min, args.thickness_max)
            preds.append(pred_nm.cpu().numpy())
    return np.concatenate(preds, axis=0)


def spectrum_mse(args, data, thickness):
    if "test_multiangle_spectra" in data:
        _, recon_spectra = simulate_multiangle_reflectance(
            data["wavelength"],
            thickness.astype(np.float32),
            data["n_list"],
            data["multiangle_channels"],
            args.sim_batch_size,
            torch.device(args.device),
        )
        mse = float(np.mean((recon_spectra - data["test_multiangle_spectra"]) ** 2))
        flat = recon_spectra.reshape(recon_spectra.shape[0], -1)
        return mse, mse, mse, flat, flat

    recon_r, recon_t = simulate_rt(
        data["wavelength"],
        thickness.astype(np.float32),
        data["n_list"],
        args.sim_batch_size,
        torch.device(args.device),
    )
    r_mse = float(np.mean((recon_r - data["test_R"]) ** 2))
    t_mse = float(np.mean((recon_t - data["test_T"]) ** 2))
    if args.input_mode == "R":
        spectrum_mse_value = r_mse
    elif args.input_mode == "T":
        spectrum_mse_value = t_mse
    else:
        target = np.concatenate([data["test_R"], data["test_T"]], axis=1)
        recon = np.concatenate([recon_r, recon_t], axis=1)
        spectrum_mse_value = float(np.mean((recon - target) ** 2))
    return spectrum_mse_value, r_mse, t_mse, recon_r, recon_t


def evaluate_predictions(args, data, pred, model_name):
    _, true = data["test"]
    mse, r_mse, t_mse, recon_r, recon_t = spectrum_mse(args, data, pred)
    return {
        "model": model_name,
        "true": true,
        "pred": pred,
        "thickness_mae_nm": float(np.mean(np.abs(pred - true))),
        "spectrum_mse": mse,
        "R_mse": r_mse,
        "T_mse": t_mse,
        "R_recon": recon_r,
        "T_recon": recon_t,
    }


def evaluate_baseline(args, data):
    _, true = data["test"]
    midpoint = 0.5 * (args.thickness_min + args.thickness_max)
    pred = np.full_like(true, midpoint, dtype=np.float32)
    return evaluate_predictions(args, data, pred, "midpoint_baseline")


def per_layer_rows(args, data, baseline, nn, pinn):
    rows = []
    true = baseline["true"]
    materials = data["layer_materials"]
    for idx, material in enumerate(materials):
        true_i = true[:, idx]
        base_i = baseline["pred"][:, idx]
        nn_i = nn["pred"][:, idx]
        pinn_i = pinn["pred"][:, idx]
        true_std = float(np.std(true_i))
        nn_std = float(np.std(nn_i))
        pinn_std = float(np.std(pinn_i))
        rows.append(
            {
                "layer_index": idx + 1,
                "material": material,
                "baseline_mae_nm": float(np.mean(np.abs(base_i - true_i))),
                "nn_mae_nm": float(np.mean(np.abs(nn_i - true_i))),
                "pinn_mae_nm": float(np.mean(np.abs(pinn_i - true_i))),
                "nn_corr": safe_pearson_corr(true_i, nn_i),
                "pinn_corr": safe_pearson_corr(true_i, pinn_i),
                "nn_pred_std_ratio": nn_std / true_std if true_std > 1e-12 else np.nan,
                "pinn_pred_std_ratio": pinn_std / true_std if true_std > 1e-12 else np.nan,
            }
        )
    return rows


def summary_row(args, data, baseline, nn, pinn, layer_rows):
    theoretical_midpoint_mae = (args.thickness_max - args.thickness_min) / 4.0
    nn_std_ratio = safe_nanmean([row["nn_pred_std_ratio"] for row in layer_rows])
    pinn_std_ratio = safe_nanmean([row["pinn_pred_std_ratio"] for row in layer_rows])
    return {
        "stage": "stage8_random_multilayer",
        "training_mode": args.training_mode,
        "model_type": args.model_type,
        "input_mode": args.input_mode,
        "input_dim": data["input_dim"],
        "num_periods": args.num_periods,
        "num_layers": data["num_layers"],
        "thickness_min": args.thickness_min,
        "thickness_max": args.thickness_max,
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "tandem_beta": args.tandem_beta,
        "theoretical_midpoint_mae": theoretical_midpoint_mae,
        "baseline_thickness_mae_nm": baseline["thickness_mae_nm"],
        "nn_thickness_mae_nm": nn["thickness_mae_nm"],
        "pinn_thickness_mae_nm": pinn["thickness_mae_nm"],
        "nn_improvement_vs_baseline_thickness": baseline["thickness_mae_nm"] - nn["thickness_mae_nm"],
        "pinn_improvement_vs_baseline_thickness": baseline["thickness_mae_nm"] - pinn["thickness_mae_nm"],
        "pinn_improvement_vs_nn_thickness": nn["thickness_mae_nm"] - pinn["thickness_mae_nm"],
        "baseline_spectrum_mse": baseline["spectrum_mse"],
        "nn_spectrum_mse": nn["spectrum_mse"],
        "pinn_spectrum_mse": pinn["spectrum_mse"],
        "baseline_R_mse": baseline["R_mse"],
        "nn_R_mse": nn["R_mse"],
        "pinn_R_mse": pinn["R_mse"],
        "baseline_T_mse": baseline["T_mse"],
        "nn_T_mse": nn["T_mse"],
        "pinn_T_mse": pinn["T_mse"],
        "nn_mean_corr": safe_nanmean([row["nn_corr"] for row in layer_rows]),
        "pinn_mean_corr": safe_nanmean([row["pinn_corr"] for row in layer_rows]),
        "nn_mean_pred_std_ratio": nn_std_ratio,
        "pinn_mean_pred_std_ratio": pinn_std_ratio,
        "nn_collapsed": bool(np.isfinite(nn_std_ratio) and nn_std_ratio < 0.05),
        "pinn_collapsed": bool(np.isfinite(pinn_std_ratio) and pinn_std_ratio < 0.05),
    }


def predictions_raw_rows(data, nn, pinn):
    true = nn["true"]
    rows = []
    for sample_idx in range(len(true)):
        row = {"sample_index": sample_idx}
        for layer_idx in range(true.shape[1]):
            row[f"true_layer_{layer_idx + 1}"] = float(true[sample_idx, layer_idx])
            row[f"nn_layer_{layer_idx + 1}"] = float(nn["pred"][sample_idx, layer_idx])
            row[f"pinn_layer_{layer_idx + 1}"] = float(pinn["pred"][sample_idx, layer_idx])
        rows.append(row)
    return rows


def plot_per_layer_mae(layer_rows, output_path):
    x = [row["layer_index"] for row in layer_rows]
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, [row["baseline_mae_nm"] for row in layer_rows], label="baseline")
    plt.plot(x, [row["nn_mae_nm"] for row in layer_rows], label="NN")
    plt.plot(x, [row["pinn_mae_nm"] for row in layer_rows], label="PINN")
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title("Per-layer MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_scatter(data, nn, pinn, output_path):
    true = nn["true"]
    num_layers = true.shape[1]
    chosen = sorted(set(list(range(min(4, num_layers))) + list(range(max(0, num_layers - 4), num_layers))))
    ncols = 4
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax_idx, layer_idx in enumerate(chosen):
        ax = axes[ax_idx // ncols][ax_idx % ncols]
        ax.scatter(true[:, layer_idx], nn["pred"][:, layer_idx], s=10, alpha=0.5, label="NN")
        ax.scatter(true[:, layer_idx], pinn["pred"][:, layer_idx], s=10, alpha=0.5, label="PINN")
        lo = min(true[:, layer_idx].min(), nn["pred"][:, layer_idx].min(), pinn["pred"][:, layer_idx].min())
        hi = max(true[:, layer_idx].max(), nn["pred"][:, layer_idx].max(), pinn["pred"][:, layer_idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(f"Layer {layer_idx + 1} {data['layer_materials'][layer_idx]}")
        ax.set_xlabel("true thickness")
        ax.set_ylabel("pred thickness")
        ax.legend()
    for ax_idx in range(len(chosen), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_one_reconstruction(wavelength, target, nn_recon, pinn_recon, ylabel, output_path):
    sample_indices = np.linspace(0, len(target) - 1, min(3, len(target)), dtype=int)
    fig, axes = plt.subplots(len(sample_indices), 2, figsize=(10, 3.2 * len(sample_indices)), squeeze=False)
    for row_idx, sample_idx in enumerate(sample_indices):
        inp = target[sample_idx]
        axes[row_idx][0].plot(wavelength, inp, label=f"{ylabel}_input")
        axes[row_idx][0].plot(wavelength, nn_recon[sample_idx], label=f"{ylabel}_recon_NN")
        axes[row_idx][0].plot(wavelength, pinn_recon[sample_idx], label=f"{ylabel}_recon_PINN")
        axes[row_idx][0].set_ylabel(ylabel)
        axes[row_idx][0].legend()
        axes[row_idx][1].plot(wavelength, nn_recon[sample_idx] - inp, label="NN residual")
        axes[row_idx][1].plot(wavelength, pinn_recon[sample_idx] - inp, label="PINN residual")
        axes[row_idx][1].set_ylabel("residual")
        axes[row_idx][1].legend()
    axes[-1][0].set_xlabel("wavelength (nm)")
    axes[-1][1].set_xlabel("wavelength (nm)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_reconstruction(args, data, nn, pinn, output_dir):
    wavelength = data["wavelength"].detach().cpu().numpy()
    output_dir = Path(output_dir)
    if args.input_mode == "R":
        plot_one_reconstruction(
            wavelength,
            data["test_R"],
            nn["R_recon"],
            pinn["R_recon"],
            "R",
            output_dir / "reconstruction_with_residual.png",
        )
    elif args.input_mode == "T":
        plot_one_reconstruction(
            wavelength,
            data["test_T"],
            nn["T_recon"],
            pinn["T_recon"],
            "T",
            output_dir / "reconstruction_with_residual.png",
        )
    else:
        plot_one_reconstruction(
            wavelength,
            data["test_R"],
            nn["R_recon"],
            pinn["R_recon"],
            "R",
            output_dir / "reconstruction_R_with_residual.png",
        )
        plot_one_reconstruction(
            wavelength,
            data["test_T"],
            nn["T_recon"],
            pinn["T_recon"],
            "T",
            output_dir / "reconstruction_T_with_residual.png",
        )


def plot_thickness_distribution(baseline, nn, pinn, output_path):
    plt.figure(figsize=(7, 4.5))
    plt.hist(baseline["true"].reshape(-1), bins=40, alpha=0.45, label="true")
    plt.hist(nn["pred"].reshape(-1), bins=40, alpha=0.45, label="NN pred")
    plt.hist(pinn["pred"].reshape(-1), bins=40, alpha=0.45, label="PINN pred")
    plt.xlabel("thickness (nm)")
    plt.ylabel("count")
    plt.title("Thickness distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def tandem_summary_row(args, data, baseline, model_metrics, layer_rows, forward_train_mse, forward_val_mse):
    std_ratio = safe_nanmean([row["nn_pred_std_ratio"] for row in layer_rows])
    return {
        "stage": "stage8_random_multilayer",
        "training_mode": args.training_mode,
        "model_type": args.model_type,
        "input_mode": args.input_mode,
        "input_dim": data["input_dim"],
        "num_periods": args.num_periods,
        "num_layers": data["num_layers"],
        "thickness_min": args.thickness_min,
        "thickness_max": args.thickness_max,
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "tandem_beta": args.tandem_beta,
        "theoretical_midpoint_mae": (args.thickness_max - args.thickness_min) / 4.0,
        "baseline_thickness_mae_nm": baseline["thickness_mae_nm"],
        "model_thickness_mae_nm": model_metrics["thickness_mae_nm"],
        "model_relative_to_baseline": model_metrics["thickness_mae_nm"] / baseline["thickness_mae_nm"],
        "model_improvement_vs_baseline_thickness": baseline["thickness_mae_nm"] - model_metrics["thickness_mae_nm"],
        "baseline_spectrum_mse": baseline["spectrum_mse"],
        "model_spectrum_mse": model_metrics["spectrum_mse"],
        "baseline_R_mse": baseline["R_mse"],
        "model_R_mse": model_metrics["R_mse"],
        "baseline_T_mse": baseline["T_mse"],
        "model_T_mse": model_metrics["T_mse"],
        "model_mean_corr": safe_nanmean([row["nn_corr"] for row in layer_rows]),
        "model_mean_pred_std_ratio": std_ratio,
        "model_collapsed": bool(np.isfinite(std_ratio) and std_ratio < 0.05),
        "forward_surrogate_train_mse": forward_train_mse,
        "forward_surrogate_val_mse": forward_val_mse,
    }


def run_tandem_experiment(args, output_subdir=None):
    data = generate_dataset(args)
    output_dir = Path(args.results_dir) / output_subdir if output_subdir else Path(args.results_dir)
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(args, output_dir, training_mode=args.training_mode, k_events=get_k_clamp_events())

    forward_path = model_dir / "forward_surrogate.pt"
    inverse_path = model_dir / f"{args.training_mode}_{args.model_type}_inverse.pt"
    if args.retrain or not forward_path.exists():
        forward_train_mse, forward_val_mse = train_forward_surrogate(
            args, data, forward_path, args.seed + 211, output_dir
        )
    else:
        forward_train_mse, forward_val_mse = np.nan, np.nan
    if args.retrain or not inverse_path.exists():
        train_tandem_inverse(args, data, inverse_path, forward_path, args.seed + 2211, output_dir)

    baseline = evaluate_baseline(args, data)
    label = "TNN" if args.training_mode == "tandem" else "Hybrid-TNN"
    model_metrics = evaluate_predictions(args, data, predict_model(args, data, inverse_path), label)
    layer_rows = per_layer_rows(args, data, baseline, model_metrics, model_metrics)
    summary = tandem_summary_row(args, data, baseline, model_metrics, layer_rows, forward_train_mse, forward_val_mse)
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    raw_rows = predictions_raw_rows(data, model_metrics, model_metrics)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))
    plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    plot_prediction_scatter(data, model_metrics, model_metrics, output_dir / "prediction_scatter_layers.png")
    plot_reconstruction(args, data, model_metrics, model_metrics, output_dir)
    plot_thickness_distribution(baseline, model_metrics, model_metrics, output_dir / "thickness_distribution.png")
    return output_dir, summary


def run_single_experiment(args, output_subdir=None):
    if args.training_mode in ("tandem", "hybrid_tandem"):
        return run_tandem_experiment(args, output_subdir)

    data = generate_dataset(args)
    output_dir = Path(args.results_dir) / output_subdir if output_subdir else Path(args.results_dir)
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(args, output_dir, k_events=get_k_clamp_events())

    nn_path = model_dir / "nn.pt"
    pinn_path = model_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"
    if args.retrain or not nn_path.exists():
        train_model(args, data, nn_path, None, args.seed + 11, output_dir)
    if args.retrain or not pinn_path.exists():
        train_model(args, data, pinn_path, args.alpha, args.seed + 1011, output_dir)

    baseline = evaluate_baseline(args, data)
    model_prefix = args.model_type.upper()
    nn = evaluate_predictions(args, data, predict_model(args, data, nn_path), f"{model_prefix}-NN")
    pinn = evaluate_predictions(args, data, predict_model(args, data, pinn_path), f"{model_prefix}-PINN")
    layer_rows = per_layer_rows(args, data, baseline, nn, pinn)
    summary = summary_row(args, data, baseline, nn, pinn, layer_rows)
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    raw_rows = predictions_raw_rows(data, nn, pinn)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))
    plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    plot_prediction_scatter(data, nn, pinn, output_dir / "prediction_scatter_layers.png")
    plot_reconstruction(args, data, nn, pinn, output_dir)
    plot_thickness_distribution(baseline, nn, pinn, output_dir / "thickness_distribution.png")
    return output_dir, summary


def plot_sweep(rows, prefix, output_dir):
    x = np.arange(len(rows))
    if prefix == "input_mode_sweep":
        labels = [row["input_mode"] for row in rows]
    elif prefix == "thickness_range_sweep":
        labels = [row["thickness_range"] for row in rows]
    elif prefix == "model_type_sweep":
        labels = [row["model_type"] for row in rows]
    else:
        labels = [str(row.get("num_layers", row.get("model_type", idx))) for idx, row in enumerate(rows)]

    def grouped_bar(fields, names, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.2), 4.5))
        width = 0.8 / len(fields)
        for idx, (field, name) in enumerate(zip(fields, names)):
            plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
        plt.xticks(x, labels)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    grouped_bar(
        ["baseline_thickness_mae_nm", "nn_thickness_mae_nm", "pinn_thickness_mae_nm"],
        ["baseline", "NN", "PINN"],
        "MAE (nm)",
        f"{prefix}: MAE",
        f"{prefix}_mae.png",
    )
    grouped_bar(
        ["nn_relative_to_baseline", "pinn_relative_to_baseline"],
        ["NN", "PINN"],
        "MAE / baseline MAE",
        f"{prefix}: relative to baseline",
        f"{prefix}_relative_to_baseline.png",
    )
    grouped_bar(
        ["nn_mean_corr", "pinn_mean_corr"],
        ["NN", "PINN"],
        "mean Pearson correlation",
        f"{prefix}: correlation",
        f"{prefix}_corr.png",
    )
    grouped_bar(
        ["nn_mean_pred_std_ratio", "pinn_mean_pred_std_ratio"],
        ["NN", "PINN"],
        "mean pred std / true std",
        f"{prefix}: std ratio",
        f"{prefix}_std_ratio.png",
    )


def range_sweep_row(summary, thickness_min, thickness_max):
    width = thickness_max - thickness_min
    row = {
        "thickness_range": f"{thickness_min:g}-{thickness_max:g}",
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "thickness_min": thickness_min,
        "thickness_max": thickness_max,
        "interval_width": width,
        "theoretical_midpoint_mae": width / 4.0,
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "nn_thickness_mae_nm": summary["nn_thickness_mae_nm"],
        "pinn_thickness_mae_nm": summary["pinn_thickness_mae_nm"],
        "nn_relative_to_baseline": summary["nn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "pinn_relative_to_baseline": summary["pinn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "nn_mean_corr": summary["nn_mean_corr"],
        "pinn_mean_corr": summary["pinn_mean_corr"],
        "nn_mean_pred_std_ratio": summary["nn_mean_pred_std_ratio"],
        "pinn_mean_pred_std_ratio": summary["pinn_mean_pred_std_ratio"],
        "nn_collapsed": summary["nn_collapsed"],
        "pinn_collapsed": summary["pinn_collapsed"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "nn_spectrum_mse": summary["nn_spectrum_mse"],
        "pinn_spectrum_mse": summary["pinn_spectrum_mse"],
    }
    return row


def run_thickness_range_sweep(args):
    rows = []
    for item in args.thickness_ranges.split(","):
        low, high = parse_range(item)
        sub_args = argparse.Namespace(**vars(args))
        sub_args.thickness_min = low
        sub_args.thickness_max = high
        subdir = f"range_{low:g}_{high:g}".replace(".", "p")
        _, summary = run_single_experiment(sub_args, subdir)
        rows.append(range_sweep_row(summary, low, high))
    output_dir = Path(args.results_dir)
    save_manifest(args, output_dir, training_mode="thickness_range_sweep", k_events=get_k_clamp_events())
    write_csv(output_dir / "thickness_range_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep(rows, "thickness_range_sweep", output_dir)
    return output_dir, rows


def layer_sweep_row(summary):
    row = {
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "theoretical_midpoint_mae": summary["theoretical_midpoint_mae"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "nn_thickness_mae_nm": summary["nn_thickness_mae_nm"],
        "pinn_thickness_mae_nm": summary["pinn_thickness_mae_nm"],
        "nn_relative_to_baseline": summary["nn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "pinn_relative_to_baseline": summary["pinn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "nn_mean_corr": summary["nn_mean_corr"],
        "pinn_mean_corr": summary["pinn_mean_corr"],
        "nn_mean_pred_std_ratio": summary["nn_mean_pred_std_ratio"],
        "pinn_mean_pred_std_ratio": summary["pinn_mean_pred_std_ratio"],
        "nn_collapsed": summary["nn_collapsed"],
        "pinn_collapsed": summary["pinn_collapsed"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "nn_spectrum_mse": summary["nn_spectrum_mse"],
        "pinn_spectrum_mse": summary["pinn_spectrum_mse"],
    }
    return row


def input_mode_sweep_row(summary):
    return {
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "input_dim": summary["input_dim"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "alpha": summary["alpha"],
        "warmup_epochs": summary["warmup_epochs"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "nn_thickness_mae_nm": summary["nn_thickness_mae_nm"],
        "pinn_thickness_mae_nm": summary["pinn_thickness_mae_nm"],
        "nn_relative_to_baseline": summary["nn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "pinn_relative_to_baseline": summary["pinn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "nn_mean_corr": summary["nn_mean_corr"],
        "pinn_mean_corr": summary["pinn_mean_corr"],
        "nn_mean_pred_std_ratio": summary["nn_mean_pred_std_ratio"],
        "pinn_mean_pred_std_ratio": summary["pinn_mean_pred_std_ratio"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "nn_spectrum_mse": summary["nn_spectrum_mse"],
        "pinn_spectrum_mse": summary["pinn_spectrum_mse"],
        "baseline_R_mse": summary["baseline_R_mse"],
        "nn_R_mse": summary["nn_R_mse"],
        "pinn_R_mse": summary["pinn_R_mse"],
        "baseline_T_mse": summary["baseline_T_mse"],
        "nn_T_mse": summary["nn_T_mse"],
        "pinn_T_mse": summary["pinn_T_mse"],
        "nn_collapsed": summary["nn_collapsed"],
        "pinn_collapsed": summary["pinn_collapsed"],
    }


def run_input_mode_sweep(args):
    rows = []
    for mode in [item.strip() for item in args.input_modes.split(",") if item.strip()]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.input_mode = mode
        _, summary = run_single_experiment(sub_args, f"input_{mode}")
        rows.append(input_mode_sweep_row(summary))
    output_dir = Path(args.results_dir)
    save_manifest(args, output_dir, training_mode="input_mode_sweep", k_events=get_k_clamp_events())
    write_csv(output_dir / "input_mode_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep(rows, "input_mode_sweep", output_dir)
    grouped_spectrum_plot(rows, output_dir / "input_mode_sweep_spectrum_mse.png")
    return output_dir, rows


def grouped_spectrum_plot(rows, output_path, label_key="input_mode", title="Spectrum MSE"):
    labels = [row[label_key] for row in rows]
    x = np.arange(len(rows))
    fields = ["baseline_spectrum_mse", "nn_spectrum_mse", "pinn_spectrum_mse"]
    names = ["baseline", "NN", "PINN"]
    width = 0.8 / len(fields)
    plt.figure(figsize=(7, 4.5))
    for idx, (field, name) in enumerate(zip(fields, names)):
        plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
    plt.xticks(x, labels)
    plt.ylabel("spectrum MSE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def model_type_sweep_row(summary):
    return {
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "num_samples": summary["num_samples"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "nn_thickness_mae_nm": summary["nn_thickness_mae_nm"],
        "pinn_thickness_mae_nm": summary["pinn_thickness_mae_nm"],
        "nn_relative_to_baseline": summary["nn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "pinn_relative_to_baseline": summary["pinn_thickness_mae_nm"] / summary["baseline_thickness_mae_nm"],
        "nn_mean_corr": summary["nn_mean_corr"],
        "pinn_mean_corr": summary["pinn_mean_corr"],
        "nn_mean_pred_std_ratio": summary["nn_mean_pred_std_ratio"],
        "pinn_mean_pred_std_ratio": summary["pinn_mean_pred_std_ratio"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "nn_spectrum_mse": summary["nn_spectrum_mse"],
        "pinn_spectrum_mse": summary["pinn_spectrum_mse"],
        "nn_collapsed": summary["nn_collapsed"],
        "pinn_collapsed": summary["pinn_collapsed"],
    }


def run_model_type_sweep(args):
    rows = []
    for model_type in [item.strip() for item in args.model_types.split(",") if item.strip()]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.model_type = model_type
        _, summary = run_single_experiment(sub_args, f"model_{model_type}")
        rows.append(model_type_sweep_row(summary))
    output_dir = Path(args.results_dir)
    save_manifest(args, output_dir, training_mode="model_type_sweep", k_events=get_k_clamp_events())
    write_csv(output_dir / "model_type_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep(rows, "model_type_sweep", output_dir)
    grouped_spectrum_plot(
        rows,
        output_dir / "model_type_sweep_spectrum_mse.png",
        label_key="model_type",
        title="Model type sweep: spectrum MSE",
    )
    return output_dir, rows


def tnn_sweep_row(summary):
    if summary["training_mode"] == "direct":
        model_mae = summary["nn_thickness_mae_nm"]
        model_mse = summary["nn_spectrum_mse"]
        model_corr = summary["nn_mean_corr"]
        model_std_ratio = summary["nn_mean_pred_std_ratio"]
        model_collapsed = summary["nn_collapsed"]
        forward_train_mse = np.nan
        forward_val_mse = np.nan
    else:
        model_mae = summary["model_thickness_mae_nm"]
        model_mse = summary["model_spectrum_mse"]
        model_corr = summary["model_mean_corr"]
        model_std_ratio = summary["model_mean_pred_std_ratio"]
        model_collapsed = summary["model_collapsed"]
        forward_train_mse = summary["forward_surrogate_train_mse"]
        forward_val_mse = summary["forward_surrogate_val_mse"]
    return {
        "training_mode": summary["training_mode"],
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "num_samples": summary["num_samples"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "model_thickness_mae_nm": model_mae,
        "model_relative_to_baseline": model_mae / summary["baseline_thickness_mae_nm"],
        "model_mean_corr": model_corr,
        "model_mean_pred_std_ratio": model_std_ratio,
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "model_spectrum_mse": model_mse,
        "model_collapsed": model_collapsed,
        "forward_surrogate_train_mse": forward_train_mse,
        "forward_surrogate_val_mse": forward_val_mse,
        "tandem_beta": summary["tandem_beta"],
        "direct_nn_thickness_mae_nm": summary.get("nn_thickness_mae_nm", ""),
        "direct_pinn_thickness_mae_nm": summary.get("pinn_thickness_mae_nm", ""),
    }


def plot_tnn_sweep(rows, output_dir):
    labels = [row["training_mode"] for row in rows]
    x = np.arange(len(rows))

    def bar(fields, names, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.4), 4.5))
        width = 0.8 / len(fields)
        for idx, (field, name) in enumerate(zip(fields, names)):
            plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
        plt.xticks(x, labels)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar(
        ["baseline_thickness_mae_nm", "model_thickness_mae_nm"],
        ["baseline", "model"],
        "MAE (nm)",
        "TNN sweep: MAE",
        "tnn_sweep_mae.png",
    )
    bar(
        ["model_relative_to_baseline"],
        ["model"],
        "MAE / baseline MAE",
        "TNN sweep: relative to baseline",
        "tnn_sweep_relative_to_baseline.png",
    )
    bar(
        ["model_mean_corr"],
        ["model"],
        "mean Pearson correlation",
        "TNN sweep: correlation",
        "tnn_sweep_corr.png",
    )
    bar(
        ["model_mean_pred_std_ratio"],
        ["model"],
        "mean pred std / true std",
        "TNN sweep: std ratio",
        "tnn_sweep_std_ratio.png",
    )
    bar(
        ["baseline_spectrum_mse", "model_spectrum_mse"],
        ["baseline", "model"],
        "spectrum MSE",
        "TNN sweep: spectrum MSE",
        "tnn_sweep_spectrum_mse.png",
    )


def run_tnn_sweep(args):
    rows = []
    for mode in ["direct", "tandem", "hybrid_tandem"]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.run_tnn_sweep = False
        sub_args.training_mode = mode
        _, summary = run_single_experiment(sub_args, f"mode_{mode}")
        if mode == "direct":
            print(f"mode_direct direct NN MAE: {summary['nn_thickness_mae_nm']:.6g} nm")
            print(f"mode_direct direct PINN MAE: {summary['pinn_thickness_mae_nm']:.6g} nm")
            print(f"mode_direct direct NN spectrum MSE: {summary['nn_spectrum_mse']:.6g}")
            print(f"mode_direct direct PINN spectrum MSE: {summary['pinn_spectrum_mse']:.6g}")
        rows.append(tnn_sweep_row(summary))
    output_dir = Path(args.results_dir)
    save_manifest(args, output_dir, training_mode="tnn_sweep", k_events=get_k_clamp_events())
    write_csv(output_dir / "tnn_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_tnn_sweep(rows, output_dir)
    return output_dir, rows


def parse_float_csv(text):
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_int_csv(text):
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def hybrid_beta_sweep_row(summary):
    return {
        "tandem_beta": summary["tandem_beta"],
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "num_samples": summary["num_samples"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "model_thickness_mae_nm": summary["model_thickness_mae_nm"],
        "model_relative_to_baseline": summary["model_relative_to_baseline"],
        "model_mean_corr": summary["model_mean_corr"],
        "model_mean_pred_std_ratio": summary["model_mean_pred_std_ratio"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "model_spectrum_mse": summary["model_spectrum_mse"],
        "forward_surrogate_train_mse": summary["forward_surrogate_train_mse"],
        "forward_surrogate_val_mse": summary["forward_surrogate_val_mse"],
        "model_collapsed": summary["model_collapsed"],
    }


def plot_hybrid_beta_sweep(rows, output_dir):
    labels = [f"{row['tandem_beta']:g}" for row in rows]
    x = np.arange(len(rows))

    def bar(fields, names, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.1), 4.5))
        width = 0.8 / len(fields)
        for idx, (field, name) in enumerate(zip(fields, names)):
            plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
        plt.xticks(x, labels)
        plt.xlabel("tandem beta")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar(
        ["baseline_thickness_mae_nm", "model_thickness_mae_nm"],
        ["baseline", "hybrid tandem"],
        "MAE (nm)",
        "Hybrid beta sweep: MAE",
        "hybrid_beta_sweep_mae.png",
    )
    bar(
        ["model_relative_to_baseline"],
        ["hybrid tandem"],
        "MAE / baseline MAE",
        "Hybrid beta sweep: relative to baseline",
        "hybrid_beta_sweep_relative_to_baseline.png",
    )
    bar(
        ["model_mean_corr"],
        ["hybrid tandem"],
        "mean Pearson correlation",
        "Hybrid beta sweep: correlation",
        "hybrid_beta_sweep_corr.png",
    )
    bar(
        ["model_mean_pred_std_ratio"],
        ["hybrid tandem"],
        "mean pred std / true std",
        "Hybrid beta sweep: std ratio",
        "hybrid_beta_sweep_std_ratio.png",
    )
    bar(
        ["baseline_spectrum_mse", "model_spectrum_mse"],
        ["baseline", "hybrid tandem"],
        "spectrum MSE",
        "Hybrid beta sweep: spectrum MSE",
        "hybrid_beta_sweep_spectrum_mse.png",
    )


def save_tandem_eval_outputs(args, data, output_dir, inverse_path, forward_train_mse, forward_val_mse):
    baseline = evaluate_baseline(args, data)
    model_metrics = evaluate_predictions(args, data, predict_model(args, data, inverse_path), "Hybrid-TNN")
    layer_rows = per_layer_rows(args, data, baseline, model_metrics, model_metrics)
    summary = tandem_summary_row(args, data, baseline, model_metrics, layer_rows, forward_train_mse, forward_val_mse)
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    raw_rows = predictions_raw_rows(data, model_metrics, model_metrics)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))
    plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    plot_prediction_scatter(data, model_metrics, model_metrics, output_dir / "prediction_scatter_layers.png")
    plot_reconstruction(args, data, model_metrics, model_metrics, output_dir)
    plot_thickness_distribution(baseline, model_metrics, model_metrics, output_dir / "thickness_distribution.png")
    return summary


def run_hybrid_beta_sweep(args):
    data = generate_dataset(args)
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(args, output_dir, training_mode="hybrid_beta_sweep", k_events=get_k_clamp_events())

    shared_model_dir = output_dir / "models"
    shared_model_dir.mkdir(parents=True, exist_ok=True)
    forward_path = shared_model_dir / "forward_surrogate.pt"
    forward_train_mse, forward_val_mse = train_forward_surrogate(
        args, data, forward_path, args.seed + 211, output_dir
    )

    rows = []
    for beta in parse_float_csv(args.tandem_beta_values):
        sub_args = argparse.Namespace(**vars(args))
        sub_args.run_hybrid_beta_sweep = False
        sub_args.training_mode = "hybrid_tandem"
        sub_args.tandem_beta = beta
        beta_dir = output_dir / f"beta_{beta:g}"
        beta_dir.mkdir(parents=True, exist_ok=True)
        save_manifest(sub_args, beta_dir, training_mode="hybrid_tandem", k_events=get_k_clamp_events())
        inverse_path = beta_dir / "models" / f"hybrid_tandem_beta_{alpha_tag(beta)}.pt"
        inverse_path.parent.mkdir(parents=True, exist_ok=True)
        if sub_args.retrain or not inverse_path.exists():
            train_tandem_inverse(sub_args, data, inverse_path, forward_path, sub_args.seed + 2211 + int(beta * 10000), beta_dir)
        summary = save_tandem_eval_outputs(sub_args, data, beta_dir, inverse_path, forward_train_mse, forward_val_mse)
        rows.append(hybrid_beta_sweep_row(summary))

    write_csv(output_dir / "hybrid_beta_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_hybrid_beta_sweep(rows, output_dir)
    return output_dir, rows


def best_seed_sweep_row(seed, summary):
    return {
        "seed": seed,
        "model_type": summary["model_type"],
        "input_mode": summary["input_mode"],
        "training_mode": summary["training_mode"],
        "tandem_beta": summary["tandem_beta"],
        "num_samples": summary["num_samples"],
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "model_thickness_mae_nm": summary["model_thickness_mae_nm"],
        "model_relative_to_baseline": summary["model_relative_to_baseline"],
        "model_mean_corr": summary["model_mean_corr"],
        "model_mean_pred_std_ratio": summary["model_mean_pred_std_ratio"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "model_spectrum_mse": summary["model_spectrum_mse"],
        "forward_surrogate_train_mse": summary["forward_surrogate_train_mse"],
        "forward_surrogate_val_mse": summary["forward_surrogate_val_mse"],
        "model_collapsed": summary["model_collapsed"],
    }


def best_seed_sweep_stats(rows):
    def mean_std(field):
        values = np.asarray([row[field] for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return np.nan, np.nan
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        return float(np.mean(values)), std

    mae_mean, mae_std = mean_std("model_thickness_mae_nm")
    corr_mean, corr_std = mean_std("model_mean_corr")
    std_ratio_mean, std_ratio_std = mean_std("model_mean_pred_std_ratio")
    spectrum_mse_mean, spectrum_mse_std = mean_std("model_spectrum_mse")
    return {
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "corr_mean": corr_mean,
        "corr_std": corr_std,
        "std_ratio_mean": std_ratio_mean,
        "std_ratio_std": std_ratio_std,
        "spectrum_mse_mean": spectrum_mse_mean,
        "spectrum_mse_std": spectrum_mse_std,
    }


def plot_best_seed_sweep(rows, output_dir):
    labels = [str(row["seed"]) for row in rows]
    x = np.arange(len(rows))

    def bar(fields, names, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.1), 4.5))
        width = 0.8 / len(fields)
        for idx, (field, name) in enumerate(zip(fields, names)):
            plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
        plt.xticks(x, labels)
        plt.xlabel("seed")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar(
        ["baseline_thickness_mae_nm", "model_thickness_mae_nm"],
        ["baseline", "hybrid tandem"],
        "MAE (nm)",
        "Best seed sweep: MAE",
        "best_seed_sweep_mae.png",
    )
    bar(
        ["model_mean_corr"],
        ["hybrid tandem"],
        "mean Pearson correlation",
        "Best seed sweep: correlation",
        "best_seed_sweep_corr.png",
    )
    bar(
        ["model_mean_pred_std_ratio"],
        ["hybrid tandem"],
        "mean pred std / true std",
        "Best seed sweep: std ratio",
        "best_seed_sweep_std_ratio.png",
    )
    bar(
        ["baseline_spectrum_mse", "model_spectrum_mse"],
        ["baseline", "hybrid tandem"],
        "spectrum MSE",
        "Best seed sweep: spectrum MSE",
        "best_seed_sweep_spectrum_mse.png",
    )


def run_best_seed_sweep(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_args = argparse.Namespace(**vars(args))
    manifest_args.training_mode = "hybrid_tandem"
    manifest_args.model_type = "cnn"
    manifest_args.input_mode = "T"
    manifest_args.tandem_beta = 0.03
    save_manifest(manifest_args, output_dir, training_mode="best_seed_sweep", k_events=get_k_clamp_events())

    rows = []
    for seed in parse_int_csv(args.seed_values):
        sub_args = argparse.Namespace(**vars(args))
        sub_args.run_best_seed_sweep = False
        sub_args.training_mode = "hybrid_tandem"
        sub_args.model_type = "cnn"
        sub_args.input_mode = "T"
        sub_args.tandem_beta = 0.03
        sub_args.seed = seed
        _, summary = run_single_experiment(sub_args, f"seed_{seed}")
        rows.append(best_seed_sweep_row(seed, summary))

    write_csv(output_dir / "best_seed_sweep_summary.csv", rows, list(rows[0].keys()))
    stats = best_seed_sweep_stats(rows)
    write_csv(output_dir / "best_seed_sweep_stats.csv", [stats], list(stats.keys()))
    plot_best_seed_sweep(rows, output_dir)
    return output_dir, rows


def multiangle_layer_sweep_row(total_layers, summary):
    return {
        "total_layers": total_layers,
        "num_periods": total_layers // 2,
        "input_mode": summary["input_mode"],
        "model_type": summary["model_type"],
        "method": "cnn_hybrid_tandem",
        "baseline_mae": summary["baseline_thickness_mae_nm"],
        "mae": summary["model_thickness_mae_nm"],
        "relative_mae": summary["model_relative_to_baseline"],
        "corr": summary["model_mean_corr"],
        "std_ratio": summary["model_mean_pred_std_ratio"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "seed": summary.get("seed", np.nan),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
    }


def plot_selected_layers_scatter(data, model_metrics, output_path):
    true = model_metrics["true"]
    pred = model_metrics["pred"]
    num_layers = true.shape[1]
    chosen = sorted(set(list(range(min(4, num_layers))) + list(range(max(0, num_layers - 4), num_layers))))
    ncols = 4
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax_idx, layer_idx in enumerate(chosen):
        ax = axes[ax_idx // ncols][ax_idx % ncols]
        ax.scatter(true[:, layer_idx], pred[:, layer_idx], s=10, alpha=0.5)
        lo = min(true[:, layer_idx].min(), pred[:, layer_idx].min())
        hi = max(true[:, layer_idx].max(), pred[:, layer_idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(f"Layer {layer_idx + 1} {data['layer_materials'][layer_idx]}")
        ax.set_xlabel("true thickness")
        ax.set_ylabel("pred thickness")
    for ax_idx in range(len(chosen), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_multiangle_hybrid_outputs(args, data, output_dir, inverse_path, forward_train_mse, forward_val_mse):
    baseline = evaluate_baseline(args, data)
    model_metrics = evaluate_predictions(args, data, predict_model(args, data, inverse_path), "Hybrid-TNN")
    layer_rows = per_layer_rows(args, data, baseline, model_metrics, model_metrics)
    summary = tandem_summary_row(args, data, baseline, model_metrics, layer_rows, forward_train_mse, forward_val_mse)
    summary["seed"] = args.seed
    summary["total_layers"] = data["num_layers"]
    summary["angles"] = args.angles
    summary["polarization_channels"] = ",".join(data["multiangle_channel_labels"])
    summary["num_channels"] = data["num_channels"]
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    plot_selected_layers_scatter(data, model_metrics, output_dir / "selected_layers_scatter.png")
    plot_thickness_distribution(baseline, model_metrics, model_metrics, output_dir / "thickness_distribution.png")
    plot_multiangle_example_reconstruction(data, model_metrics, output_dir / "example_reconstruction.png")
    return summary


def run_multiangle_layer_setting(args, total_layers, input_mode, output_dir):
    if total_layers % 2 != 0:
        raise ValueError(f"layer_values must be even, got {total_layers}.")
    sub_args = argparse.Namespace(**vars(args))
    sub_args.run_multiangle_layer_sweep = False
    sub_args.num_periods = total_layers // 2
    sub_args.input_mode = input_mode
    sub_args.model_type = "cnn"
    sub_args.training_mode = "hybrid_tandem"
    sub_args.tandem_beta = 0.03

    data = generate_multiangle_dataset(sub_args)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(sub_args, output_dir, training_mode="multiangle_hybrid_tandem", k_events=get_k_clamp_events())

    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    forward_path = model_dir / "forward_surrogate.pt"
    inverse_path = model_dir / "hybrid_tandem_cnn_inverse.pt"
    if sub_args.retrain or not forward_path.exists():
        forward_train_mse, forward_val_mse = train_forward_surrogate(
            sub_args,
            data,
            forward_path,
            sub_args.seed + 211,
            output_dir,
        )
    else:
        forward_train_mse, forward_val_mse = np.nan, np.nan
    if sub_args.retrain or not inverse_path.exists():
        train_tandem_inverse(sub_args, data, inverse_path, forward_path, sub_args.seed + 2211, output_dir)
    summary = save_multiangle_hybrid_outputs(sub_args, data, output_dir, inverse_path, forward_train_mse, forward_val_mse)
    return output_dir, summary


def train_multiangle_hybrid_for_validation(args, input_mode, output_dir):
    sub_args = argparse.Namespace(**vars(args))
    sub_args.input_mode = input_mode
    sub_args.model_type = "cnn"
    sub_args.training_mode = "hybrid_tandem"
    sub_args.tandem_beta = 0.03
    data = generate_multiangle_dataset(sub_args)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(sub_args, output_dir, training_mode="multiangle_validation_hybrid_tandem", k_events=get_k_clamp_events())

    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    forward_path = model_dir / "forward_surrogate.pt"
    inverse_path = model_dir / "hybrid_tandem_cnn_inverse.pt"
    if sub_args.retrain or not forward_path.exists():
        forward_train_mse, forward_val_mse = train_forward_surrogate(
            sub_args,
            data,
            forward_path,
            sub_args.seed + 211,
            output_dir,
        )
    else:
        forward_train_mse, forward_val_mse = np.nan, np.nan
    if sub_args.retrain or not inverse_path.exists():
        train_tandem_inverse(sub_args, data, inverse_path, forward_path, sub_args.seed + 2211, output_dir)
    summary = save_multiangle_hybrid_outputs(sub_args, data, output_dir, inverse_path, forward_train_mse, forward_val_mse)
    return sub_args, data, inverse_path, summary


def material_mae_from_per_layer(path):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for material in ["SiO2", "TiO2"]:
        vals = [float(row["nn_mae_nm"]) for row in rows if row["material"] == material]
        result[f"{material.lower()}_mae_nm"] = float(np.mean(vals)) if vals else np.nan
    return result


def material_stats_from_per_layer(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for material in ["SiO2", "TiO2"]:
        selected = [row for row in rows if row["material"] == material]
        key = material.lower()
        result[f"{key}_mae_nm"] = safe_nanmean([float(row["nn_mae_nm"]) for row in selected])
        result[f"{key}_corr"] = safe_nanmean([float(row["nn_corr"]) for row in selected])
        result[f"{key}_std_ratio"] = safe_nanmean([float(row["nn_pred_std_ratio"]) for row in selected])
    return result


def noisy_multiangle_test_data(data, noise_level, seed):
    noisy = dict(data)
    test_x, test_y = data["test"]
    target = data["test_multiangle_spectra"]
    rng = np.random.default_rng(seed)
    noisy_spectra = np.clip(target + noise_level * rng.standard_normal(target.shape), 0.0, 1.0).astype(np.float32)
    noisy["test_multiangle_spectra"] = noisy_spectra
    noisy["test"] = (noisy_spectra.reshape(noisy_spectra.shape[0], -1).astype(np.float32), test_y)
    return noisy


def validation_summary_row(summary, prefix="model"):
    return {
        "mae_nm": summary["model_thickness_mae_nm"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "mean_corr": summary["model_mean_corr"],
        "mean_std_ratio": summary["model_mean_pred_std_ratio"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "baseline_mae": summary["baseline_thickness_mae_nm"],
    }


def save_multiangle_validation_manifest(args, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    material_files, material_hashes = stage8_material_records(args.material_dir)
    events = unique_k_clamp_events(get_k_clamp_events())
    manifest = {
        "script_name": Path(__file__).name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "command_line": " ".join(sys.argv),
        "seed": args.seed,
        "validation_seeds": args.validation_seeds,
        "noise_levels": args.validation_noise_levels,
        "angle_set": args.validation_angle_set,
        "input_modes": args.validation_reference_modes,
        "num_periods": args.num_periods,
        "total_layers": 2 * args.num_periods,
        "thickness_min": args.thickness_min,
        "thickness_max": args.thickness_max,
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "material_files": material_files,
        "material_file_sha256": material_hashes,
        "interpolation_method": "cubic",
        "k_clamp_occurred": bool(events),
        "k_clamp_events": events,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def plot_validation_seed(rows, output_dir):
    labels = [str(row["seed"]) for row in rows]
    x = np.arange(len(rows))

    def bar(metric, ylabel, title, filename):
        plt.figure(figsize=(7, 4.5))
        plt.bar(x, [row[metric] for row in rows])
        plt.xticks(x, labels)
        plt.xlabel("seed")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_nm", "MAE (nm)", "Multiangle validation seed MAE", "multiangle_validation_seed_mae.png")
    bar("mean_corr", "mean Pearson correlation", "Multiangle validation seed correlation", "multiangle_validation_seed_correlation.png")
    bar("mean_std_ratio", "mean pred std / true std", "Multiangle validation seed std ratio", "multiangle_validation_seed_std_ratio.png")


def plot_validation_noise(rows, output_dir):
    modes = list(dict.fromkeys(row["input_mode"] for row in rows))

    def line(metric, ylabel, title, filename):
        plt.figure(figsize=(7.5, 4.8))
        for mode in modes:
            mode_rows = sorted([row for row in rows if row["input_mode"] == mode], key=lambda row: row["noise_level"])
            plt.plot([row["noise_level"] for row in mode_rows], [row[metric] for row in mode_rows], marker="o", label=mode)
        plt.xlabel("noise level")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    line("mae_nm", "MAE (nm)", "Multiangle validation noise MAE", "multiangle_validation_noise_mae.png")
    line(
        "relative_to_baseline",
        "MAE / baseline MAE",
        "Multiangle validation noise relative MAE",
        "multiangle_validation_noise_relative.png",
    )
    line("mean_corr", "mean Pearson correlation", "Multiangle validation noise correlation", "multiangle_validation_noise_correlation.png")
    line("mean_std_ratio", "mean pred std / true std", "Multiangle validation noise std ratio", "multiangle_validation_noise_std_ratio.png")


def copy_best_validation_artifacts(best_dir, output_dir):
    mapping = {
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "pred_vs_true_selected_layers.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(best_dir) / src_name
        dst = Path(output_dir) / dst_name
        if src.exists():
            dst.write_bytes(src.read_bytes())


def run_multiangle_validation(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_args = argparse.Namespace(**vars(args))
    base_args.num_periods = 10
    base_args.thickness_min = 30.0
    base_args.thickness_max = 70.0
    base_args.model_type = "cnn"
    base_args.training_mode = "hybrid_tandem"
    base_args.tandem_beta = 0.03
    base_args.angles = args.validation_angle_set

    seed_rows = []
    best_seed_row = None
    best_seed_dir = None
    for seed in parse_int_csv(args.validation_seeds):
        seed_args = argparse.Namespace(**vars(base_args))
        seed_args.seed = seed
        print(
            "multiangle validation seed sweep: "
            f"input_mode=multi_angle_sp, angle_set={seed_args.angles}, model_type=cnn, seed={seed}"
        )
        seed_dir = output_dir / f"seed_{seed}"
        _, _, _, summary = train_multiangle_hybrid_for_validation(seed_args, "multi_angle_sp", seed_dir)
        row = {
            "seed": seed,
            "input_mode": "multi_angle_sp",
            "angle_set": seed_args.angles,
            **validation_summary_row(summary),
            **material_mae_from_per_layer(seed_dir / "per_layer_mae.csv"),
        }
        seed_rows.append(row)
        if best_seed_row is None or row["mae_nm"] < best_seed_row["mae_nm"]:
            best_seed_row = row
            best_seed_dir = seed_dir

    noise_rows = []
    noise_seed = args.seed
    for input_mode in parse_str_csv(args.validation_reference_modes):
        clean_args = argparse.Namespace(**vars(base_args))
        clean_args.seed = noise_seed
        clean_args.angles = args.validation_angle_set if input_mode == "multi_angle_sp" else "0"
        print(
            "multiangle validation noise sweep training: "
            f"input_mode={input_mode}, angle_set={clean_args.angles}, model_type=cnn, seed={noise_seed}"
        )
        mode_dir = output_dir / f"noise_model_{input_mode}"
        trained_args, data, inverse_path, _ = train_multiangle_hybrid_for_validation(clean_args, input_mode, mode_dir)
        for noise_level in parse_float_csv(args.validation_noise_levels):
            noisy_data = noisy_multiangle_test_data(data, noise_level, seed=noise_seed + int(noise_level * 1000000) + 17)
            baseline = evaluate_baseline(trained_args, noisy_data)
            model_metrics = evaluate_predictions(trained_args, noisy_data, predict_model(trained_args, noisy_data, inverse_path), "Hybrid-TNN")
            layer_rows = per_layer_rows(trained_args, noisy_data, baseline, model_metrics, model_metrics)
            summary = tandem_summary_row(trained_args, noisy_data, baseline, model_metrics, layer_rows, np.nan, np.nan)
            row = {
                "input_mode": input_mode,
                "noise_level": noise_level,
                "seed": noise_seed,
                "angle_set": clean_args.angles,
                **validation_summary_row(summary),
            }
            noise_rows.append(row)
            print(
                "multiangle validation noise: "
                f"input_mode={input_mode}, noise={noise_level:g}, MAE={row['mae_nm']:.6g}, "
                f"relative={row['relative_to_baseline']:.6g}"
            )

    write_csv(output_dir / "multiangle_validation_seed_summary.csv", seed_rows, list(seed_rows[0].keys()))
    write_csv(output_dir / "multiangle_validation_noise_summary.csv", noise_rows, list(noise_rows[0].keys()))
    plot_validation_seed(seed_rows, output_dir)
    plot_validation_noise(noise_rows, output_dir)
    if best_seed_dir is not None:
        copy_best_validation_artifacts(best_seed_dir, output_dir)
    save_multiangle_validation_manifest(base_args, output_dir)

    print("Multiangle validation seed summary:")
    for row in seed_rows:
        print(row)
    print("Multiangle validation noise summary:")
    for row in noise_rows:
        print(row)
    return output_dir, {"seed": seed_rows, "noise": noise_rows}


def plot_multiangle_layer_sweep(rows, output_dir):
    layers = sorted({int(row["total_layers"]) for row in rows})
    modes = list(dict.fromkeys(row["input_mode"] for row in rows))

    def line(metric, ylabel, title, filename):
        plt.figure(figsize=(7.5, 4.8))
        for mode in modes:
            mode_rows = [row for row in rows if row["input_mode"] == mode]
            mode_rows = sorted(mode_rows, key=lambda row: int(row["total_layers"]))
            plt.plot(
                [row["total_layers"] for row in mode_rows],
                [row[metric] for row in mode_rows],
                marker="o",
                label=mode,
            )
        plt.xticks(layers)
        plt.xlabel("total layers")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    line("mae", "MAE (nm)", "Multiangle layer sweep: MAE", "multiangle_layer_sweep_mae.png")
    line(
        "relative_mae",
        "MAE / baseline MAE",
        "Multiangle layer sweep: relative MAE",
        "multiangle_layer_sweep_relative_to_baseline.png",
    )
    line("corr", "mean Pearson correlation", "Multiangle layer sweep: correlation", "multiangle_layer_sweep_corr.png")
    line("std_ratio", "mean pred std / true std", "Multiangle layer sweep: std ratio", "multiangle_layer_sweep_std_ratio.png")
    line("spectrum_mse", "spectrum MSE", "Multiangle layer sweep: spectrum MSE", "multiangle_layer_sweep_spectrum_mse.png")


def run_multiangle_layer_sweep(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layer_values = parse_int_csv(args.layer_values)
    if args.input_modes == "R,T,RT":
        input_modes = ["single_0deg", "multi_angle_s", "multi_angle_sp"]
    else:
        input_modes = parse_str_csv(args.input_modes)
    rows = []
    for total_layers in layer_values:
        if total_layers % 2 != 0:
            raise ValueError(f"layer_values must contain even total layer counts, got {total_layers}.")
        for input_mode in input_modes:
            subdir = output_dir / f"layers_{total_layers}" / input_mode
            _, summary = run_multiangle_layer_setting(args, total_layers, input_mode, subdir)
            rows.append(multiangle_layer_sweep_row(total_layers, summary))
    write_csv(output_dir / "multiangle_layer_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_multiangle_layer_sweep(rows, output_dir)
    best = min(rows, key=lambda row: row["mae"])
    print(
        "Best multiangle layer sweep setting: "
        f"layers={best['total_layers']}, input_mode={best['input_mode']}, MAE={best['mae']:.6g} nm"
    )
    return output_dir, rows


def parse_angle_sets(text):
    angle_sets = []
    for item in str(text).split(";"):
        item = item.strip()
        if not item:
            continue
        angles = parse_float_csv(item)
        if not angles:
            raise ValueError(f"Invalid empty angle set: {item}")
        angle_sets.append((item, angles))
    if not angle_sets:
        raise ValueError("angle_sets must contain at least one angle set.")
    return angle_sets


def angle_set_tag(angle_set_text):
    return "angles_" + angle_set_text.replace(",", "_").replace(".", "p").replace("-", "m")


def angle_set_sweep_row(angle_set_text, angles, summary):
    return {
        "angle_set": angle_set_text,
        "num_angles": len(angles),
        "total_layers": summary["total_layers"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "relative_mae": summary["model_relative_to_baseline"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "corr": summary["model_mean_corr"],
        "std_ratio": summary["model_mean_pred_std_ratio"],
    }


def plot_angle_set_sweep(rows, output_dir):
    labels = [row["angle_set"] for row in rows]
    x = np.arange(len(rows))

    def bar(metric, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.4), 4.8))
        plt.bar(x, [row[metric] for row in rows])
        plt.xticks(x, labels, rotation=20, ha="right")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_nm", "MAE (nm)", "Angle set sweep: MAE", "angle_set_sweep_mae.png")
    bar(
        "relative_mae",
        "MAE / baseline MAE",
        "Angle set sweep: relative MAE",
        "angle_set_sweep_relative_to_baseline.png",
    )
    bar("corr", "mean Pearson correlation", "Angle set sweep: correlation", "angle_set_sweep_correlation.png")
    bar("std_ratio", "mean pred std / true std", "Angle set sweep: std ratio", "angle_set_sweep_std_ratio.png")
    bar("spectrum_mse", "spectrum MSE", "Angle set sweep: spectrum MSE", "angle_set_sweep_spectrum_mse.png")


def run_angle_set_sweep(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total_layers = 2 * args.num_periods
    rows = []
    for angle_set_text, angles in parse_angle_sets(args.angle_sets):
        sub_args = argparse.Namespace(**vars(args))
        sub_args.run_angle_set_sweep = False
        sub_args.angles = angle_set_text
        subdir = output_dir / angle_set_tag(angle_set_text)
        _, summary = run_multiangle_layer_setting(sub_args, total_layers, "multi_angle_sp", subdir)
        row = angle_set_sweep_row(angle_set_text, angles, summary)
        rows.append(row)
        print(
            "angle set sweep: "
            f"angles={angle_set_text}, input_dim={summary['input_dim']}, "
            f"layers={total_layers}, samples={summary['num_samples']}"
        )
    write_csv(output_dir / "angle_set_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_angle_set_sweep(rows, output_dir)
    return output_dir, rows


def multiangle_pinn_weight_row(weight_name, weight_value, summary, per_layer_path):
    material_rows = material_mae_from_per_layer(per_layer_path)
    return {
        "weight_name": weight_name,
        "weight_value": weight_value,
        "total_layers": summary["total_layers"],
        "num_periods": summary["num_periods"],
        "input_mode": summary["input_mode"],
        "angle_set": summary["angles"],
        "num_angles": len(parse_float_csv(summary["angles"])),
        "model_type": summary["model_type"],
        "seed": summary.get("seed", np.nan),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "mean_corr": summary["model_mean_corr"],
        "mean_std_ratio": summary["model_mean_pred_std_ratio"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "sio2_mae_nm": material_rows.get("sio2_mae_nm", np.nan),
        "tio2_mae_nm": material_rows.get("tio2_mae_nm", np.nan),
    }


def plot_multiangle_pinn_weight_sweep(rows, output_dir, weight_name, angle_set, input_mode):
    labels = [f"{row['weight_value']:g}" for row in rows]
    x = np.arange(len(rows))
    title_prefix = f"{input_mode}, angles {angle_set}, 20 layers, thickness 30-70 nm"

    def bar(field, ylabel, title_suffix, filename, mark_min=False, mark_max=False):
        values = [row[field] for row in rows]
        plt.figure(figsize=(max(8, len(rows) * 1.05), 4.8))
        bars = plt.bar(x, values, color="#4c78a8")
        if mark_min and values:
            idx = int(np.nanargmin(values))
            bars[idx].set_color("#f58518")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        if mark_max and values:
            idx = int(np.nanargmax(values))
            bars[idx].set_color("#54a24b")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        plt.xticks(x, labels)
        plt.xlabel(weight_name)
        plt.ylabel(ylabel)
        plt.title(f"{title_prefix}\n{title_suffix}")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_nm", "MAE (nm)", "MAE vs physical loss weight", "multiangle_pinn_weight_sweep_mae.png", mark_min=True)
    bar(
        "relative_to_baseline",
        "MAE / baseline MAE",
        "Relative MAE vs physical loss weight",
        "multiangle_pinn_weight_sweep_relative_to_baseline.png",
        mark_min=True,
    )
    bar("mean_corr", "mean Pearson correlation", "Correlation vs physical loss weight", "multiangle_pinn_weight_sweep_corr.png", mark_max=True)
    bar("mean_std_ratio", "mean pred std / true std", "Std ratio vs physical loss weight", "multiangle_pinn_weight_sweep_std_ratio.png", mark_max=True)
    bar(
        "spectrum_mse",
        "spectrum MSE",
        "Spectrum MSE vs physical loss weight",
        "multiangle_pinn_weight_sweep_spectrum_mse.png",
        mark_min=True,
    )


def plot_multiangle_example_reconstruction(data, model_metrics, output_path, max_channels=4):
    true_spectra = data["test_multiangle_spectra"]
    pred_flat = model_metrics["R_recon"]
    pred_spectra = pred_flat.reshape(true_spectra.shape)
    sample_idx = 0
    channel_count = min(max_channels, true_spectra.shape[1])
    wavelengths = data["wavelength"]
    if torch.is_tensor(wavelengths):
        wavelengths = wavelengths.detach().cpu().numpy()
    labels = data.get("multiangle_channel_labels", [f"ch{i + 1}" for i in range(true_spectra.shape[1])])
    fig, axes = plt.subplots(channel_count, 2, figsize=(10, 2.4 * channel_count), squeeze=False)
    for channel_idx in range(channel_count):
        target = true_spectra[sample_idx, channel_idx]
        recon = pred_spectra[sample_idx, channel_idx]
        axes[channel_idx][0].plot(wavelengths, target, label="input", linewidth=1.2)
        axes[channel_idx][0].plot(wavelengths, recon, label="recon", linewidth=1.0)
        axes[channel_idx][0].set_title(str(labels[channel_idx]))
        axes[channel_idx][0].set_ylabel("R")
        axes[channel_idx][0].legend(fontsize=8)
        axes[channel_idx][1].plot(wavelengths, recon - target, color="#d62728", linewidth=1.0)
        axes[channel_idx][1].set_title("residual")
        axes[channel_idx][1].set_ylabel("recon - input")
    axes[-1][0].set_xlabel("wavelength (nm)")
    axes[-1][1].set_xlabel("wavelength (nm)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_multiangle_direct_pinn_outputs(args, data, output_dir, model_path):
    baseline = evaluate_baseline(args, data)
    model_metrics = evaluate_predictions(args, data, predict_model(args, data, model_path), "Multiangle-PINN")
    layer_rows = per_layer_rows(args, data, baseline, model_metrics, model_metrics)
    summary = tandem_summary_row(args, data, baseline, model_metrics, layer_rows, np.nan, np.nan)
    summary["seed"] = args.seed
    summary["total_layers"] = data["num_layers"]
    summary["angles"] = args.angles
    summary["polarization_channels"] = ",".join(data["multiangle_channel_labels"])
    summary["num_channels"] = data["num_channels"]
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    raw_rows = predictions_raw_rows(data, model_metrics, model_metrics)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))
    plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    plot_selected_layers_scatter(data, model_metrics, output_dir / "selected_layers_scatter.png")
    plot_thickness_distribution(baseline, model_metrics, model_metrics, output_dir / "thickness_distribution.png")
    plot_multiangle_example_reconstruction(data, model_metrics, output_dir / "example_reconstruction.png")
    return summary


def copy_best_weight_artifacts(best_dir, output_dir):
    import shutil

    mapping = {
        "summary.csv": "best_weight_summary.csv",
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "selected_layers_scatter.png",
        "example_reconstruction.png": "example_reconstruction.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(best_dir) / src_name
        if src.exists():
            shutil.copy2(src, Path(output_dir) / dst_name)


def run_multiangle_pinn_weight_sweep(args):
    if args.pinn_weight_name not in ("alpha", "tandem_beta"):
        raise ValueError("--pinn-weight-name must be 'alpha' or 'tandem_beta'.")
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_args = argparse.Namespace(**vars(args))
    base_args.num_periods = 10
    base_args.thickness_min = 30.0
    base_args.thickness_max = 70.0
    base_args.model_type = "cnn"
    base_args.input_mode = args.pinn_input_mode
    base_args.angles = args.pinn_angle_set
    base_args.seed = args.pinn_seed
    base_args.run_multiangle_pinn_weight_sweep = False
    save_manifest(base_args, output_dir, training_mode="multiangle_pinn_weight_sweep", k_events=get_k_clamp_events())

    data = generate_multiangle_dataset(base_args)
    rows = []
    best_row = None
    best_dir = None

    forward_path = None
    forward_train_mse = np.nan
    forward_val_mse = np.nan
    if args.pinn_weight_name == "tandem_beta":
        shared_model_dir = output_dir / "models"
        shared_model_dir.mkdir(parents=True, exist_ok=True)
        forward_path = shared_model_dir / "forward_surrogate.pt"
        if base_args.retrain or not forward_path.exists():
            forward_train_mse, forward_val_mse = train_forward_surrogate(
                base_args, data, forward_path, base_args.seed + 211, output_dir
            )

    for weight in parse_float_csv(args.pinn_weight_values):
        sub_args = argparse.Namespace(**vars(base_args))
        sub_args.training_mode = "hybrid_tandem" if args.pinn_weight_name == "tandem_beta" else "direct"
        sub_args.tandem_beta = weight if args.pinn_weight_name == "tandem_beta" else base_args.tandem_beta
        sub_args.alpha = weight if args.pinn_weight_name == "alpha" else base_args.alpha
        weight_dir = output_dir / f"{args.pinn_weight_name}_{alpha_tag(weight)}"
        weight_dir.mkdir(parents=True, exist_ok=True)
        save_manifest(sub_args, weight_dir, training_mode=f"multiangle_{args.pinn_weight_name}_weight", k_events=get_k_clamp_events())

        if args.pinn_weight_name == "tandem_beta":
            model_path = weight_dir / "models" / f"hybrid_tandem_beta_{alpha_tag(weight)}.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if sub_args.retrain or not model_path.exists():
                train_tandem_inverse(
                    sub_args,
                    data,
                    model_path,
                    forward_path,
                    sub_args.seed + 2211 + int(abs(weight) * 1000000),
                    weight_dir,
                )
            summary = save_multiangle_hybrid_outputs(sub_args, data, weight_dir, model_path, forward_train_mse, forward_val_mse)
        else:
            model_path = weight_dir / "models" / f"multiangle_pinn_alpha_{alpha_tag(weight)}.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if sub_args.retrain or not model_path.exists():
                train_multiangle_direct_pinn_inverse(
                    sub_args,
                    data,
                    model_path,
                    weight,
                    sub_args.seed + 3311 + int(abs(weight) * 1000000),
                    weight_dir,
                )
            summary = save_multiangle_direct_pinn_outputs(sub_args, data, weight_dir, model_path)

        row = multiangle_pinn_weight_row(args.pinn_weight_name, weight, summary, weight_dir / "per_layer_mae.csv")
        rows.append(row)
        print(
            "multiangle PINN weight sweep: "
            f"{args.pinn_weight_name}={weight:g}, input_mode={row['input_mode']}, "
            f"angle_set={row['angle_set']}, MAE={row['mae_nm']:.6g}, "
            f"corr={row['mean_corr']:.6g}, std_ratio={row['mean_std_ratio']:.6g}, "
            f"spectrum_mse={row['spectrum_mse']:.6g}"
        )
        if best_row is None or row["mae_nm"] < best_row["mae_nm"]:
            best_row = row
            best_dir = weight_dir

    write_csv(output_dir / "multiangle_pinn_weight_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_multiangle_pinn_weight_sweep(rows, output_dir, args.pinn_weight_name, args.pinn_angle_set, args.pinn_input_mode)
    if best_row is not None:
        write_csv(output_dir / "best_weight_summary.csv", [best_row], list(best_row.keys()))
    if best_dir is not None:
        copy_best_weight_artifacts(best_dir, output_dir)
    return output_dir, rows


def read_auto_best_beta(summary_path):
    if not summary_path:
        raise ValueError("--best-weight-summary is required when --extension-beta-values contains auto_best.")
    path = Path(summary_path)
    if not path.exists():
        raise FileNotFoundError(f"Best weight summary not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Best weight summary is empty: {path}")
    best_row = min(rows, key=lambda row: float(row.get("mae_nm", row.get("model_thickness_mae_nm", "inf"))))
    for field in ["weight_value", "tandem_beta", "weight", "beta"]:
        value = best_row.get(field)
        if value not in (None, ""):
            return float(value), field
    raise ValueError(
        "Could not read best beta from summary. Expected one of fields: "
        "weight_value, tandem_beta, weight, beta."
    )


def parse_extension_betas(text, best_weight_summary):
    betas = []
    auto_best_value = None
    auto_best_field = None
    for item in parse_str_csv(text):
        if item == "auto_best":
            if auto_best_value is None:
                auto_best_value, auto_best_field = read_auto_best_beta(best_weight_summary)
            betas.append((auto_best_value, "auto_best", auto_best_field))
        else:
            betas.append((float(item), "manual", "manual"))
    return betas


def beta_dir_tag(beta, source):
    if source == "auto_best":
        return "beta_best"
    return f"beta_{alpha_tag(beta)}"


def multiangle_extension_row(total_layers, beta, beta_source, summary, per_layer_path):
    material_stats = material_stats_from_per_layer(per_layer_path)
    model_collapsed = bool(summary["model_mean_pred_std_ratio"] < 0.3 or summary["model_mean_corr"] < 0.3)
    return {
        "total_layers": total_layers,
        "num_periods": summary["num_periods"],
        "beta": beta,
        "beta_source": beta_source,
        "input_mode": summary["input_mode"],
        "angle_set": summary["angles"],
        "num_angles": len(parse_float_csv(summary["angles"])),
        "num_channels": summary["num_channels"],
        "model_type": summary["model_type"],
        "training_mode": summary["training_mode"],
        "seed": summary.get("seed", np.nan),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "mean_corr": summary["model_mean_corr"],
        "mean_std_ratio": summary["model_mean_pred_std_ratio"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "sio2_mae_nm": material_stats.get("sio2_mae_nm", np.nan),
        "tio2_mae_nm": material_stats.get("tio2_mae_nm", np.nan),
        "sio2_corr": material_stats.get("sio2_corr", np.nan),
        "tio2_corr": material_stats.get("tio2_corr", np.nan),
        "sio2_std_ratio": material_stats.get("sio2_std_ratio", np.nan),
        "tio2_std_ratio": material_stats.get("tio2_std_ratio", np.nan),
        "model_collapsed": model_collapsed,
        "best_weight_is_zero": bool(beta_source == "auto_best" and abs(beta) < 1e-15),
    }


def plot_multiangle_pinn_layer_extension(rows, output_dir):
    layers = sorted({int(row["total_layers"]) for row in rows})
    beta_keys = []
    for row in rows:
        key = (row["beta"], row["beta_source"])
        if key not in beta_keys:
            beta_keys.append(key)

    def label_for(key):
        beta, source = key
        return "auto_best" if source == "auto_best" else f"beta={beta:g}"

    def line(field, ylabel, title, filename, baseline=False, y_equals_one=False):
        plt.figure(figsize=(7.5, 4.8))
        for key in beta_keys:
            vals = []
            for layer in layers:
                match = [row for row in rows if int(row["total_layers"]) == layer and (row["beta"], row["beta_source"]) == key]
                vals.append(match[0][field] if match else np.nan)
            plt.plot(layers, vals, marker="o", label=label_for(key))
        if baseline:
            baseline_vals = []
            for layer in layers:
                match = [row for row in rows if int(row["total_layers"]) == layer]
                baseline_vals.append(match[0]["baseline_mae_nm"] if match else np.nan)
            plt.plot(layers, baseline_vals, "--", color="black", label="midpoint baseline")
        if y_equals_one:
            plt.axhline(1.0, linestyle="--", color="black", linewidth=1.0, label="baseline = 1")
        plt.xlabel("total layers")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    line("mae_nm", "MAE (nm)", "Multiangle PINN layer extension: MAE", "multiangle_pinn_layer_extension_mae.png", baseline=True)
    line(
        "relative_to_baseline",
        "MAE / baseline MAE",
        "Multiangle PINN layer extension: relative MAE",
        "multiangle_pinn_layer_extension_relative.png",
        y_equals_one=True,
    )
    line("mean_corr", "mean Pearson correlation", "Multiangle PINN layer extension: correlation", "multiangle_pinn_layer_extension_corr.png")
    line("mean_std_ratio", "mean pred std / true std", "Multiangle PINN layer extension: std ratio", "multiangle_pinn_layer_extension_std_ratio.png")
    line("spectrum_mse", "spectrum MSE", "Multiangle PINN layer extension: spectrum MSE", "multiangle_pinn_layer_extension_spectrum_mse.png")

    plt.figure(figsize=(8, 4.8))
    x = np.arange(len(rows))
    width = 0.38
    labels = [f"L{row['total_layers']}\n{label_for((row['beta'], row['beta_source']))}" for row in rows]
    plt.bar(x - width / 2, [row["sio2_mae_nm"] for row in rows], width, label="SiO2")
    plt.bar(x + width / 2, [row["tio2_mae_nm"] for row in rows], width, label="TiO2")
    plt.xticks(x, labels)
    plt.ylabel("MAE (nm)")
    plt.title("Multiangle PINN layer extension: material MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "multiangle_pinn_layer_extension_material_mae.png", dpi=200)
    plt.close()


def run_multiangle_pinn_layer_extension(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_torch_temp_files(output_dir)
    base_args = argparse.Namespace(**vars(args))
    base_args.model_type = "cnn"
    base_args.training_mode = args.extension_training_mode
    base_args.input_mode = args.extension_input_mode
    base_args.angles = args.extension_angle_set
    base_args.seed = args.extension_seed
    base_args.run_multiangle_pinn_layer_extension = False
    save_manifest(base_args, output_dir, training_mode="multiangle_pinn_layer_extension", k_events=get_k_clamp_events())

    beta_specs = parse_extension_betas(args.extension_beta_values, args.best_weight_summary)
    rows = []
    for total_layers in parse_int_csv(args.extension_layer_values):
        if total_layers % 2 != 0:
            raise ValueError(f"--extension-layer-values must contain even layer counts, got {total_layers}.")
        for beta, beta_source, beta_field in beta_specs:
            sub_args = argparse.Namespace(**vars(base_args))
            sub_args.num_periods = total_layers // 2
            sub_args.tandem_beta = beta
            sub_args.extension_beta = beta
            sub_args.extension_beta_source = beta_source
            sub_args.total_layers = total_layers
            subdir = output_dir / f"layers_{total_layers}_{beta_dir_tag(beta, beta_source)}"
            subdir.mkdir(parents=True, exist_ok=True)

            data = generate_multiangle_dataset(sub_args)
            sub_args.num_channels = data["num_channels"]
            save_manifest(sub_args, subdir, training_mode=args.extension_training_mode, k_events=get_k_clamp_events())
            model_dir = subdir / "models"
            model_dir.mkdir(exist_ok=True)
            forward_path = model_dir / "forward_surrogate.pt"
            inverse_path = model_dir / f"hybrid_tandem_beta_{alpha_tag(beta)}.pt"
            if sub_args.retrain or not forward_path.exists():
                forward_train_mse, forward_val_mse = train_forward_surrogate(
                    sub_args,
                    data,
                    forward_path,
                    sub_args.seed + 211 + total_layers,
                    subdir,
                )
            else:
                forward_train_mse, forward_val_mse = np.nan, np.nan
            if sub_args.retrain or not inverse_path.exists():
                train_tandem_inverse(
                    sub_args,
                    data,
                    inverse_path,
                    forward_path,
                    sub_args.seed + 2211 + total_layers + int(abs(beta) * 1000000),
                    subdir,
                )
            summary = save_multiangle_hybrid_outputs(sub_args, data, subdir, inverse_path, forward_train_mse, forward_val_mse)
            row = multiangle_extension_row(total_layers, beta, beta_source, summary, subdir / "per_layer_mae.csv")
            rows.append(row)
            print(
                "multiangle PINN layer extension: "
                f"layers={total_layers}, beta={beta:g}, beta_source={beta_source}, "
                f"angle_set={sub_args.angles}, input_dim={summary['input_dim']}, "
                f"num_channels={summary['num_channels']}, MAE={row['mae_nm']:.6g}, "
                f"relative={row['relative_to_baseline']:.6g}, corr={row['mean_corr']:.6g}, "
                f"std_ratio={row['mean_std_ratio']:.6g}, spectrum_mse={row['spectrum_mse']:.6g}, "
                f"SiO2_MAE={row['sio2_mae_nm']:.6g}, TiO2_MAE={row['tio2_mae_nm']:.6g}"
            )

    write_csv(output_dir / "multiangle_pinn_layer_extension_summary.csv", rows, list(rows[0].keys()))
    plot_multiangle_pinn_layer_extension(rows, output_dir)
    return output_dir, rows


def random_error_beta_sweep_row(summary, per_layer_path, total_layers, beta):
    material_stats = material_stats_from_per_layer(per_layer_path)
    model_collapsed = bool(summary["model_mean_corr"] < 0.3 or summary["model_mean_pred_std_ratio"] < 0.3)
    return {
        "total_layers": total_layers,
        "num_periods": summary["num_periods"],
        "beta": beta,
        "input_mode": summary["input_mode"],
        "angle_set": summary["angles"],
        "num_angles": len(parse_float_csv(summary["angles"])),
        "num_channels": summary["num_channels"],
        "model_type": summary["model_type"],
        "training_mode": summary["training_mode"],
        "seed": summary.get("seed", np.nan),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "mean_corr": summary["model_mean_corr"],
        "mean_std_ratio": summary["model_mean_pred_std_ratio"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "sio2_mae_nm": material_stats.get("sio2_mae_nm", np.nan),
        "tio2_mae_nm": material_stats.get("tio2_mae_nm", np.nan),
        "sio2_corr": material_stats.get("sio2_corr", np.nan),
        "tio2_corr": material_stats.get("tio2_corr", np.nan),
        "sio2_std_ratio": material_stats.get("sio2_std_ratio", np.nan),
        "tio2_std_ratio": material_stats.get("tio2_std_ratio", np.nan),
        "model_collapsed": model_collapsed,
    }


def plot_random_error_beta_sweep(rows, output_dir):
    labels = [f"{row['beta']:g}" for row in rows]
    x = np.arange(len(rows))
    title_prefix = "40 layers, random thickness error, multi_angle_sp, angles 0,15,30,45,60,75, thickness 30-70 nm"

    def bar(field, ylabel, title_suffix, filename, mark_min=False, mark_max=False):
        values = [row[field] for row in rows]
        plt.figure(figsize=(max(8, len(rows) * 1.05), 4.8))
        bars = plt.bar(x, values, color="#4c78a8")
        if mark_min and values:
            idx = int(np.nanargmin(values))
            bars[idx].set_color("#f58518")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        if mark_max and values:
            idx = int(np.nanargmax(values))
            bars[idx].set_color("#54a24b")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        plt.xticks(x, labels)
        plt.xlabel("beta")
        plt.ylabel(ylabel)
        plt.title(f"{title_prefix}\n{title_suffix}")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_nm", "MAE (nm)", "MAE vs beta", "random_error_beta_sweep_40_mae.png", mark_min=True)
    bar(
        "relative_to_baseline",
        "MAE / baseline MAE",
        "Relative MAE vs beta",
        "random_error_beta_sweep_40_relative.png",
        mark_min=True,
    )
    bar("mean_corr", "mean Pearson correlation", "Correlation vs beta", "random_error_beta_sweep_40_corr.png", mark_max=True)
    bar("mean_std_ratio", "mean pred std / true std", "Std ratio vs beta", "random_error_beta_sweep_40_std_ratio.png", mark_max=True)
    bar("spectrum_mse", "spectrum MSE", "Spectrum MSE vs beta", "random_error_beta_sweep_40_spectrum_mse.png", mark_min=True)

    plt.figure(figsize=(max(8, len(rows) * 1.05), 4.8))
    width = 0.38
    plt.bar(x - width / 2, [row["sio2_mae_nm"] for row in rows], width, label="SiO2")
    plt.bar(x + width / 2, [row["tio2_mae_nm"] for row in rows], width, label="TiO2")
    plt.xticks(x, labels)
    plt.xlabel("beta")
    plt.ylabel("MAE (nm)")
    plt.title(f"{title_prefix}\nMaterial MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "random_error_beta_sweep_40_material_mae.png", dpi=200)
    plt.close()


def copy_best_random_error_beta_artifacts(best_dir, output_dir):
    import shutil

    best_output = Path(output_dir) / "best_beta"
    best_output.mkdir(parents=True, exist_ok=True)
    mapping = {
        "summary.csv": "best_beta_summary.csv",
        "manifest.json": "manifest.json",
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "selected_layers_scatter.png",
        "example_reconstruction.png": "example_reconstruction.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(best_dir) / src_name
        if src.exists():
            shutil.copy2(src, best_output / dst_name)


def run_random_error_beta_sweep_40(args):
    total_layers = int(args.random_error_total_layers)
    if total_layers % 2 != 0:
        raise ValueError(f"--random-error-total-layers must be even, got {total_layers}.")
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_torch_temp_files(output_dir)

    base_args = argparse.Namespace(**vars(args))
    base_args.num_periods = total_layers // 2
    base_args.input_mode = args.random_error_input_mode
    base_args.angles = args.random_error_angle_set
    base_args.seed = args.random_error_seed
    base_args.model_type = args.random_error_model_type
    base_args.training_mode = args.random_error_training_mode
    base_args.task_description = "random thickness error inversion: d_i = 50 nm + random_error_i, random_error_i in [-20, 20] nm"
    base_args.random_error_total_layers = total_layers
    save_manifest(base_args, output_dir, training_mode="random_error_beta_sweep_40", k_events=get_k_clamp_events())

    data = generate_multiangle_dataset(base_args)
    base_args.num_channels = data["num_channels"]

    shared_model_dir = output_dir / "models"
    shared_model_dir.mkdir(parents=True, exist_ok=True)
    forward_path = shared_model_dir / "forward_surrogate.pt"
    if base_args.retrain or not forward_path.exists():
        forward_train_mse, forward_val_mse = train_forward_surrogate(
            base_args,
            data,
            forward_path,
            base_args.seed + 211 + total_layers,
            output_dir,
        )
    else:
        forward_train_mse, forward_val_mse = np.nan, np.nan

    rows = []
    best_row = None
    best_dir = None
    for beta in parse_float_csv(args.random_error_beta_values):
        sub_args = argparse.Namespace(**vars(base_args))
        sub_args.tandem_beta = beta
        sub_args.random_error_beta = beta
        beta_dir = output_dir / f"beta_{alpha_tag(beta)}"
        beta_dir.mkdir(parents=True, exist_ok=True)
        save_manifest(sub_args, beta_dir, training_mode=args.random_error_training_mode, k_events=get_k_clamp_events())
        inverse_path = beta_dir / "models" / f"hybrid_tandem_beta_{alpha_tag(beta)}.pt"
        inverse_path.parent.mkdir(parents=True, exist_ok=True)

        if sub_args.retrain or not inverse_path.exists():
            # Hybrid random-error objective:
            # L_total = L_thickness + beta * L_spectrum, where L_thickness is
            # supervised thickness error and L_spectrum is the frozen forward
            # surrogate's multi-angle / multi-polarization spectrum error.
            train_tandem_inverse(
                sub_args,
                data,
                inverse_path,
                forward_path,
                sub_args.seed + 2211 + total_layers + int(abs(beta) * 1000000),
                beta_dir,
            )
        summary = save_multiangle_hybrid_outputs(sub_args, data, beta_dir, inverse_path, forward_train_mse, forward_val_mse)
        row = random_error_beta_sweep_row(summary, beta_dir / "per_layer_mae.csv", total_layers, beta)
        rows.append(row)
        print(
            "random error beta sweep 40: "
            f"beta={beta:g}, total_layers={total_layers}, num_periods={sub_args.num_periods}, "
            f"input_mode={row['input_mode']}, angle_set={row['angle_set']}, "
            f"input_dim={summary['input_dim']}, num_channels={summary['num_channels']}, "
            f"MAE={row['mae_nm']:.6g}, relative={row['relative_to_baseline']:.6g}, "
            f"corr={row['mean_corr']:.6g}, std_ratio={row['mean_std_ratio']:.6g}, "
            f"spectrum_mse={row['spectrum_mse']:.6g}, "
            f"SiO2_MAE={row['sio2_mae_nm']:.6g}, TiO2_MAE={row['tio2_mae_nm']:.6g}"
        )
        if best_row is None or row["mae_nm"] < best_row["mae_nm"]:
            best_row = row
            best_dir = beta_dir

    write_csv(output_dir / "random_error_beta_sweep_40_summary.csv", rows, list(rows[0].keys()))
    plot_random_error_beta_sweep(rows, output_dir)
    if best_dir is not None:
        copy_best_random_error_beta_artifacts(best_dir, output_dir)
    return output_dir, rows


def model_structure_comparison_row(summary, per_layer_path, total_layers, beta, train_time_seconds, num_parameters):
    material_stats = material_stats_from_per_layer(per_layer_path)
    model_collapsed = bool(summary["model_mean_corr"] < 0.3 or summary["model_mean_pred_std_ratio"] < 0.3)
    return {
        "total_layers": total_layers,
        "num_periods": summary["num_periods"],
        "model_type": summary["model_type"],
        "beta": beta,
        "input_mode": summary["input_mode"],
        "angle_set": summary["angles"],
        "num_angles": len(parse_float_csv(summary["angles"])),
        "num_channels": summary["num_channels"],
        "seed": summary.get("seed", np.nan),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "mean_corr": summary["model_mean_corr"],
        "mean_std_ratio": summary["model_mean_pred_std_ratio"],
        "spectrum_mse": summary["model_spectrum_mse"],
        "sio2_mae_nm": material_stats.get("sio2_mae_nm", np.nan),
        "tio2_mae_nm": material_stats.get("tio2_mae_nm", np.nan),
        "sio2_corr": material_stats.get("sio2_corr", np.nan),
        "tio2_corr": material_stats.get("tio2_corr", np.nan),
        "sio2_std_ratio": material_stats.get("sio2_std_ratio", np.nan),
        "tio2_std_ratio": material_stats.get("tio2_std_ratio", np.nan),
        "train_time_seconds": train_time_seconds,
        "num_parameters": num_parameters,
        "model_collapsed": model_collapsed,
    }


def plot_model_structure_comparison(rows, output_dir):
    labels = [row["model_type"] for row in rows]
    x = np.arange(len(rows))
    title_prefix = "40 layers, random thickness error, multi_angle_sp, angles 0,15,30,45,60,75, beta=1e-3"

    def bar(field, ylabel, title_suffix, filename, mark_min=False, mark_max=False):
        values = [row[field] for row in rows]
        plt.figure(figsize=(max(7, len(rows) * 1.2), 4.8))
        bars = plt.bar(x, values, color="#4c78a8")
        if mark_min and values:
            idx = int(np.nanargmin(values))
            bars[idx].set_color("#f58518")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        if mark_max and values:
            idx = int(np.nanargmax(values))
            bars[idx].set_color("#54a24b")
            plt.text(x[idx], values[idx], "best", ha="center", va="bottom", fontsize=9)
        plt.xticks(x, labels)
        plt.ylabel(ylabel)
        plt.title(f"{title_prefix}\n{title_suffix}")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_nm", "MAE (nm)", "MAE by model structure", "model_structure_comparison_mae.png", mark_min=True)
    bar(
        "relative_to_baseline",
        "MAE / baseline MAE",
        "Relative MAE by model structure",
        "model_structure_comparison_relative.png",
        mark_min=True,
    )
    bar("mean_corr", "mean Pearson correlation", "Correlation by model structure", "model_structure_comparison_corr.png", mark_max=True)
    bar("mean_std_ratio", "mean pred std / true std", "Std ratio by model structure", "model_structure_comparison_std_ratio.png", mark_max=True)
    bar("spectrum_mse", "spectrum MSE", "Spectrum MSE by model structure", "model_structure_comparison_spectrum_mse.png", mark_min=True)
    bar("train_time_seconds", "seconds", "Train time by model structure", "model_structure_comparison_train_time.png", mark_min=True)
    bar("num_parameters", "trainable parameters", "Parameter count by model structure", "model_structure_comparison_num_parameters.png", mark_min=True)

    plt.figure(figsize=(max(7, len(rows) * 1.2), 4.8))
    width = 0.38
    plt.bar(x - width / 2, [row["sio2_mae_nm"] for row in rows], width, label="SiO2")
    plt.bar(x + width / 2, [row["tio2_mae_nm"] for row in rows], width, label="TiO2")
    plt.xticks(x, labels)
    plt.ylabel("MAE (nm)")
    plt.title(f"{title_prefix}\nMaterial MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "model_structure_comparison_material_mae.png", dpi=200)
    plt.close()


def copy_best_model_artifacts(best_dir, output_dir):
    import shutil

    best_output = Path(output_dir) / "best_model"
    best_output.mkdir(parents=True, exist_ok=True)
    mapping = {
        "summary.csv": "best_model_summary.csv",
        "manifest.json": "manifest.json",
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "selected_layers_scatter.png",
        "example_reconstruction.png": "example_reconstruction.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(best_dir) / src_name
        if src.exists():
            shutil.copy2(src, best_output / dst_name)


def run_model_structure_comparison(args):
    total_layers = int(args.structure_total_layers)
    if total_layers % 2 != 0:
        raise ValueError(f"--structure-total-layers must be even, got {total_layers}.")
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_torch_temp_files(output_dir)

    base_args = argparse.Namespace(**vars(args))
    base_args.num_periods = total_layers // 2
    base_args.input_mode = args.structure_input_mode
    base_args.angles = args.structure_angle_set
    base_args.seed = args.structure_seed
    base_args.training_mode = args.structure_training_mode
    base_args.tandem_beta = args.structure_beta
    base_args.structure_total_layers = total_layers
    base_args.structure_beta = args.structure_beta
    base_args.structure_angle_set = args.structure_angle_set
    base_args.structure_input_mode = args.structure_input_mode
    base_args.task_description = "40-layer random thickness error inversion"
    save_manifest(base_args, output_dir, training_mode="model_structure_comparison", k_events=get_k_clamp_events())

    data = generate_multiangle_dataset(base_args)
    base_args.num_channels = data["num_channels"]
    shared_model_dir = output_dir / "models"
    shared_model_dir.mkdir(parents=True, exist_ok=True)
    forward_path = shared_model_dir / "forward_surrogate.pt"
    if base_args.retrain or not forward_path.exists():
        forward_train_mse, forward_val_mse = train_forward_surrogate(
            base_args,
            data,
            forward_path,
            base_args.seed + 211 + total_layers,
            output_dir,
        )
    else:
        forward_train_mse, forward_val_mse = np.nan, np.nan

    rows = []
    best_row = None
    best_dir = None
    for idx, model_type in enumerate(parse_str_csv(args.structure_model_types)):
        sub_args = argparse.Namespace(**vars(base_args))
        sub_args.model_type = model_type
        model = make_model(sub_args, data)
        num_parameters = count_trainable_parameters(model)
        del model
        model_dir_name = f"model_{model_type}"
        subdir = output_dir / model_dir_name
        subdir.mkdir(parents=True, exist_ok=True)
        sub_args.num_parameters = num_parameters
        save_manifest(sub_args, subdir, training_mode=args.structure_training_mode, k_events=get_k_clamp_events())
        inverse_path = subdir / "models" / f"hybrid_tandem_{model_type}_beta_{alpha_tag(args.structure_beta)}.pt"
        inverse_path.parent.mkdir(parents=True, exist_ok=True)
        train_time_seconds = 0.0
        if sub_args.retrain or not inverse_path.exists():
            start_time = time.time()
            train_tandem_inverse(
                sub_args,
                data,
                inverse_path,
                forward_path,
                sub_args.seed + 2211 + idx * 1009 + total_layers,
                subdir,
            )
            train_time_seconds = time.time() - start_time
        sub_args.train_time_seconds = train_time_seconds
        save_manifest(sub_args, subdir, training_mode=args.structure_training_mode, k_events=get_k_clamp_events())
        summary = save_multiangle_hybrid_outputs(sub_args, data, subdir, inverse_path, forward_train_mse, forward_val_mse)
        summary["train_time_seconds"] = train_time_seconds
        summary["num_parameters"] = num_parameters
        write_csv(subdir / "summary.csv", [summary], list(summary.keys()))
        row = model_structure_comparison_row(
            summary,
            subdir / "per_layer_mae.csv",
            total_layers,
            args.structure_beta,
            train_time_seconds,
            num_parameters,
        )
        rows.append(row)
        print(
            "model structure comparison: "
            f"model_type={model_type}, layers={total_layers}, beta={args.structure_beta:g}, "
            f"input_mode={row['input_mode']}, angle_set={row['angle_set']}, "
            f"input_dim={summary['input_dim']}, num_channels={summary['num_channels']}, "
            f"params={num_parameters}, train_time={train_time_seconds:.2f}s, "
            f"MAE={row['mae_nm']:.6g}, relative={row['relative_to_baseline']:.6g}, "
            f"corr={row['mean_corr']:.6g}, std_ratio={row['mean_std_ratio']:.6g}, "
            f"spectrum_mse={row['spectrum_mse']:.6g}, "
            f"SiO2_MAE={row['sio2_mae_nm']:.6g}, TiO2_MAE={row['tio2_mae_nm']:.6g}"
        )
        if best_row is None or row["mae_nm"] < best_row["mae_nm"]:
            best_row = row
            best_dir = subdir

    write_csv(output_dir / "model_structure_comparison_summary.csv", rows, list(rows[0].keys()))
    plot_model_structure_comparison(rows, output_dir)
    if best_dir is not None:
        copy_best_model_artifacts(best_dir, output_dir)
    return output_dir, rows


def aggregate_model_seed_validation(rows):
    aggregates = []
    for model_type in sorted({row["model_type"] for row in rows}):
        selected = [row for row in rows if row["model_type"] == model_type]

        def mean_std(field):
            vals = np.asarray([float(row[field]) for row in selected], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return np.nan, np.nan
            std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            return float(np.mean(vals)), std

        mae_mean, mae_std = mean_std("mae_nm")
        relative_mean, relative_std = mean_std("relative_to_baseline")
        corr_mean, corr_std = mean_std("mean_corr")
        std_ratio_mean, std_ratio_std = mean_std("mean_std_ratio")
        spectrum_mean, spectrum_std = mean_std("spectrum_mse")
        sio2_mean, sio2_std = mean_std("sio2_mae_nm")
        tio2_mean, tio2_std = mean_std("tio2_mae_nm")
        train_mean, train_std = mean_std("train_time_seconds")
        aggregates.append(
            {
                "model_type": model_type,
                "num_seeds": len(selected),
                "mae_mean": mae_mean,
                "mae_std": mae_std,
                "relative_mean": relative_mean,
                "relative_std": relative_std,
                "corr_mean": corr_mean,
                "corr_std": corr_std,
                "std_ratio_mean": std_ratio_mean,
                "std_ratio_std": std_ratio_std,
                "spectrum_mse_mean": spectrum_mean,
                "spectrum_mse_std": spectrum_std,
                "sio2_mae_mean": sio2_mean,
                "sio2_mae_std": sio2_std,
                "tio2_mae_mean": tio2_mean,
                "tio2_mae_std": tio2_std,
                "train_time_mean": train_mean,
                "train_time_std": train_std,
                "num_parameters": selected[0]["num_parameters"],
            }
        )
    return aggregates


def plot_model_seed_validation(rows, aggregates, output_dir):
    labels = [row["model_type"] for row in aggregates]
    x = np.arange(len(aggregates))
    title_prefix = "40 layers, random thickness error, multi_angle_sp, angles 0,15,30,45,60,75, beta=1e-3, seed validation"

    def bar(mean_field, std_field, ylabel, title_suffix, filename, mark_min=False, mark_max=False, y_equals_one=False):
        means = [row[mean_field] for row in aggregates]
        stds = [row[std_field] for row in aggregates]
        plt.figure(figsize=(max(7, len(aggregates) * 1.2), 4.8))
        bars = plt.bar(x, means, yerr=stds, capsize=5, color="#4c78a8")
        if mark_min and means:
            idx = int(np.nanargmin(means))
            bars[idx].set_color("#f58518")
            plt.text(x[idx], means[idx], "best", ha="center", va="bottom", fontsize=9)
        if mark_max and means:
            idx = int(np.nanargmax(means))
            bars[idx].set_color("#54a24b")
            plt.text(x[idx], means[idx], "best", ha="center", va="bottom", fontsize=9)
        if y_equals_one:
            plt.axhline(1.0, linestyle="--", color="black", linewidth=1.0, label="baseline = 1")
            plt.legend()
        plt.xticks(x, labels)
        plt.ylabel(ylabel)
        plt.title(f"{title_prefix}\n{title_suffix}")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar("mae_mean", "mae_std", "MAE (nm)", "MAE mean ± std", "model_seed_validation_mae_mean_std.png", mark_min=True)
    bar(
        "relative_mean",
        "relative_std",
        "relative_to_baseline",
        "Relative MAE mean ± std",
        "model_seed_validation_relative_mean_std.png",
        mark_min=True,
        y_equals_one=True,
    )
    bar("corr_mean", "corr_std", "mean Pearson correlation", "Correlation mean ± std", "model_seed_validation_corr_mean_std.png", mark_max=True)
    bar("std_ratio_mean", "std_ratio_std", "mean pred std / true std", "Std ratio mean ± std", "model_seed_validation_std_ratio_mean_std.png", mark_max=True)
    bar("spectrum_mse_mean", "spectrum_mse_std", "spectrum MSE", "Spectrum MSE mean ± std", "model_seed_validation_spectrum_mse_mean_std.png", mark_min=True)
    bar("train_time_mean", "train_time_std", "seconds", "Train time mean ± std", "model_seed_validation_train_time.png", mark_min=True)

    plt.figure(figsize=(max(7, len(aggregates) * 1.2), 4.8))
    width = 0.38
    plt.bar(x - width / 2, [row["sio2_mae_mean"] for row in aggregates], width, yerr=[row["sio2_mae_std"] for row in aggregates], capsize=5, label="SiO2")
    plt.bar(x + width / 2, [row["tio2_mae_mean"] for row in aggregates], width, yerr=[row["tio2_mae_std"] for row in aggregates], capsize=5, label="TiO2")
    plt.xticks(x, labels)
    plt.ylabel("MAE (nm)")
    plt.title(f"{title_prefix}\nMaterial MAE mean ± std")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "model_seed_validation_material_mae_mean_std.png", dpi=200)
    plt.close()

    seeds = sorted({int(row["seed"]) for row in rows})
    plt.figure(figsize=(7.5, 4.8))
    for model_type in sorted({row["model_type"] for row in rows}):
        vals = []
        for seed in seeds:
            match = [row for row in rows if row["model_type"] == model_type and int(row["seed"]) == seed]
            vals.append(match[0]["mae_nm"] if match else np.nan)
        plt.plot(seeds, vals, marker="o", label=model_type)
    plt.xlabel("seed")
    plt.ylabel("MAE (nm)")
    plt.title(f"{title_prefix}\nPer-seed MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "model_seed_validation_per_seed_mae.png", dpi=200)
    plt.close()


def copy_best_seed_validation_run(best_dir, output_dir):
    import shutil

    best_output = Path(output_dir) / "best_run"
    best_output.mkdir(parents=True, exist_ok=True)
    mapping = {
        "summary.csv": "best_run_summary.csv",
        "manifest.json": "manifest.json",
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "selected_layers_scatter.png",
        "example_reconstruction.png": "example_reconstruction.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(best_dir) / src_name
        if src.exists():
            shutil.copy2(src, best_output / dst_name)


def run_model_seed_validation(args):
    total_layers = int(args.seed_validation_total_layers)
    if total_layers % 2 != 0:
        raise ValueError(f"--seed-validation-total-layers must be even, got {total_layers}.")
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_torch_temp_files(output_dir)

    base_args = argparse.Namespace(**vars(args))
    base_args.num_periods = total_layers // 2
    base_args.input_mode = args.seed_validation_input_mode
    base_args.angles = args.seed_validation_angle_set
    base_args.training_mode = args.seed_validation_training_mode
    base_args.tandem_beta = args.seed_validation_beta
    base_args.structure_hidden_size = args.seed_validation_hidden_size
    base_args.structure_num_lstm_layers = args.seed_validation_num_lstm_layers
    base_args.structure_dropout = args.seed_validation_dropout
    base_args.seed_validation_total_layers = total_layers
    base_args.seed_validation_beta = args.seed_validation_beta
    base_args.seed_validation_angle_set = args.seed_validation_angle_set
    base_args.seed_validation_input_mode = args.seed_validation_input_mode
    base_args.seed_validation_hidden_size = args.seed_validation_hidden_size
    base_args.seed_validation_num_lstm_layers = args.seed_validation_num_lstm_layers
    base_args.seed_validation_dropout = args.seed_validation_dropout
    base_args.task_description = "40-layer random thickness error inversion seed validation"
    save_manifest(base_args, output_dir, training_mode="model_seed_validation", k_events=get_k_clamp_events())

    rows = []
    best_row = None
    best_dir = None
    for seed in parse_int_csv(args.seed_validation_seeds):
        seed_args = argparse.Namespace(**vars(base_args))
        seed_args.seed = seed
        data = generate_multiangle_dataset(seed_args)
        seed_args.num_channels = data["num_channels"]
        seed_model_dir = output_dir / "models" / f"seed_{seed}"
        seed_model_dir.mkdir(parents=True, exist_ok=True)
        forward_path = seed_model_dir / "forward_surrogate.pt"
        if seed_args.retrain or not forward_path.exists():
            forward_train_mse, forward_val_mse = train_forward_surrogate(
                seed_args,
                data,
                forward_path,
                seed_args.seed + 211 + total_layers,
                output_dir / f"forward_seed_{seed}",
            )
        else:
            forward_train_mse, forward_val_mse = np.nan, np.nan

        for idx, model_type in enumerate(parse_str_csv(args.seed_validation_model_types)):
            sub_args = argparse.Namespace(**vars(seed_args))
            sub_args.model_type = model_type
            model = make_model(sub_args, data)
            num_parameters = count_trainable_parameters(model)
            del model
            subdir = output_dir / f"model_{model_type}_seed_{seed}"
            subdir.mkdir(parents=True, exist_ok=True)
            sub_args.num_parameters = num_parameters
            save_manifest(sub_args, subdir, training_mode=args.seed_validation_training_mode, k_events=get_k_clamp_events())
            inverse_path = subdir / "models" / f"hybrid_tandem_{model_type}_seed_{seed}_beta_{alpha_tag(args.seed_validation_beta)}.pt"
            inverse_path.parent.mkdir(parents=True, exist_ok=True)
            train_time_seconds = 0.0
            if sub_args.retrain or not inverse_path.exists():
                start_time = time.time()
                train_tandem_inverse(
                    sub_args,
                    data,
                    inverse_path,
                    forward_path,
                    sub_args.seed + 2211 + idx * 1009 + total_layers,
                    subdir,
                )
                train_time_seconds = time.time() - start_time
            sub_args.train_time_seconds = train_time_seconds
            save_manifest(sub_args, subdir, training_mode=args.seed_validation_training_mode, k_events=get_k_clamp_events())
            summary = save_multiangle_hybrid_outputs(sub_args, data, subdir, inverse_path, forward_train_mse, forward_val_mse)
            summary["train_time_seconds"] = train_time_seconds
            summary["num_parameters"] = num_parameters
            write_csv(subdir / "summary.csv", [summary], list(summary.keys()))
            row = model_structure_comparison_row(
                summary,
                subdir / "per_layer_mae.csv",
                total_layers,
                args.seed_validation_beta,
                train_time_seconds,
                num_parameters,
            )
            rows.append(row)
            print(
                "model seed validation: "
                f"model_type={model_type}, seed={seed}, layers={total_layers}, "
                f"beta={args.seed_validation_beta:g}, input_mode={row['input_mode']}, "
                f"angle_set={row['angle_set']}, input_dim={summary['input_dim']}, "
                f"num_channels={summary['num_channels']}, params={num_parameters}, "
                f"train_time={train_time_seconds:.2f}s, MAE={row['mae_nm']:.6g}, "
                f"relative={row['relative_to_baseline']:.6g}, corr={row['mean_corr']:.6g}, "
                f"std_ratio={row['mean_std_ratio']:.6g}, spectrum_mse={row['spectrum_mse']:.6g}, "
                f"SiO2_MAE={row['sio2_mae_nm']:.6g}, TiO2_MAE={row['tio2_mae_nm']:.6g}"
            )
            if best_row is None or row["mae_nm"] < best_row["mae_nm"]:
                best_row = row
                best_dir = subdir

    aggregates = aggregate_model_seed_validation(rows)
    write_csv(output_dir / "model_seed_validation_summary.csv", rows, list(rows[0].keys()))
    write_csv(output_dir / "model_seed_validation_aggregate.csv", aggregates, list(aggregates[0].keys()))
    plot_model_seed_validation(rows, aggregates, output_dir)
    if best_dir is not None:
        copy_best_seed_validation_run(best_dir, output_dir)
    return output_dir, rows


def diagnose_rt(args):
    set_seed(args.seed + args.num_periods)
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    materials = build_layer_materials(args.num_periods)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed + args.num_periods)
    thickness = rng.uniform(
        args.thickness_min,
        args.thickness_max,
        size=(args.num_samples, 2 * args.num_periods),
    ).astype(np.float32)
    r, t = simulate_rt(wavelength, thickness, n_list, args.sim_batch_size, device)
    one_minus_r = 1.0 - r
    r_plus_t = r + t
    diff = t - one_minus_r
    corr_r_t = [safe_pearson_corr(r[idx], t[idx]) for idx in range(len(r))]
    corr_r_1_minus_t = [safe_pearson_corr(r[idx], 1.0 - t[idx]) for idx in range(len(r))]
    rt_redundant = float(np.mean(np.abs(diff))) < 1e-3 and safe_nanmean(corr_r_1_minus_t) > 0.99
    row = {
        "R_min": float(np.min(r)),
        "R_max": float(np.max(r)),
        "R_mean": float(np.mean(r)),
        "R_std": float(np.std(r)),
        "T_min": float(np.min(t)),
        "T_max": float(np.max(t)),
        "T_mean": float(np.mean(t)),
        "T_std": float(np.std(t)),
        "R_plus_T_mean": float(np.mean(r_plus_t)),
        "R_plus_T_std": float(np.std(r_plus_t)),
        "R_plus_T_min": float(np.min(r_plus_t)),
        "R_plus_T_max": float(np.max(r_plus_t)),
        "mean_abs_T_minus_1_minus_R": float(np.mean(np.abs(diff))),
        "max_abs_T_minus_1_minus_R": float(np.max(np.abs(diff))),
        "mean_corr_R_T": safe_nanmean(corr_r_t),
        "mean_corr_R_1_minus_T": safe_nanmean(corr_r_1_minus_t),
        "nan_count_R": int(np.isnan(r).sum()),
        "nan_count_T": int(np.isnan(t).sum()),
        "inf_count_R": int(np.isinf(r).sum()),
        "inf_count_T": int(np.isinf(t).sum()),
        "rt_redundant": bool(rt_redundant),
    }
    write_csv(output_dir / "rt_diagnostic_summary.csv", [row], list(row.keys()))
    save_manifest(args, output_dir, training_mode="diagnose_rt", k_events=get_k_clamp_events())

    wave = wavelength.detach().cpu().numpy()
    sample_indices = np.linspace(0, len(r) - 1, min(3, len(r)), dtype=int)
    fig, axes = plt.subplots(len(sample_indices), 1, figsize=(8, 3.2 * len(sample_indices)), squeeze=False)
    for ax_idx, sample_idx in enumerate(sample_indices):
        ax = axes[ax_idx][0]
        ax.plot(wave, r[sample_idx], label="R")
        ax.plot(wave, t[sample_idx], label="T")
        ax.plot(wave, one_minus_r[sample_idx], label="1 - R")
        ax.plot(wave, r_plus_t[sample_idx], label="R + T")
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("value")
        ax.set_title(f"sample {sample_idx}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rt_diagnostic_examples.png", dpi=200)
    plt.close(fig)

    flat_r = r.reshape(-1)
    flat_t = t.reshape(-1)
    stride = max(1, len(flat_r) // 20000)
    flat_r = flat_r[::stride]
    flat_t = flat_t[::stride]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].scatter(flat_r, flat_t, s=2, alpha=0.25)
    axes[0].set_xlabel("R")
    axes[0].set_ylabel("T")
    axes[0].set_title("R vs T")
    axes[1].scatter(flat_r, 1.0 - flat_t, s=2, alpha=0.25)
    axes[1].set_xlabel("R")
    axes[1].set_ylabel("1 - T")
    axes[1].set_title("R vs 1 - T")
    fig.tight_layout()
    fig.savefig(output_dir / "rt_diagnostic_scatter.png", dpi=200)
    plt.close(fig)

    print(f"R range: {row['R_min']:.6g} to {row['R_max']:.6g}")
    print(f"T range: {row['T_min']:.6g} to {row['T_max']:.6g}")
    print(f"R+T mean/std: {row['R_plus_T_mean']:.6g} / {row['R_plus_T_std']:.6g}")
    print(f"mean_abs_T_minus_1_minus_R: {row['mean_abs_T_minus_1_minus_R']:.6g}")
    print(f"mean_corr_R_T: {row['mean_corr_R_T']:.6g}")
    print(f"mean_corr_R_1_minus_T: {row['mean_corr_R_1_minus_T']:.6g}")
    print(f"NaN/Inf count R: {row['nan_count_R']} / {row['inf_count_R']}")
    print(f"NaN/Inf count T: {row['nan_count_T']} / {row['inf_count_T']}")
    if row["rt_redundant"]:
        print("WARNING: Current T is nearly redundant with R. Do not interpret RT as independent transmission observation.")
    return output_dir, row


def run_layer_sweep(args):
    rows = []
    for periods in [int(item.strip()) for item in args.periods_list.split(",") if item.strip()]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.num_periods = periods
        subdir = f"layers_{2 * periods}"
        _, summary = run_single_experiment(sub_args, subdir)
        rows.append(layer_sweep_row(summary))
    output_dir = Path(args.results_dir)
    save_manifest(args, output_dir, training_mode="layer_sweep", k_events=get_k_clamp_events())
    write_csv(output_dir / "layer_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep(rows, "layer_sweep", output_dir)
    return output_dir, rows


def debug_expansion(args):
    materials = build_layer_materials(args.num_periods)
    rng = np.random.default_rng(args.seed)
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(1, 2 * args.num_periods)).astype(np.float32)
    device = torch.device(args.device)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(materials, wavelength, args.material_dir, device)
    r, t = simulate_rt(wavelength, thickness, n_list, args.sim_batch_size, device)
    x = build_input_from_rt(r, t, args.input_mode)
    print("stage = stage8_random_multilayer")
    print(f"input_mode = {args.input_mode}")
    print(f"input_dim = {x.shape[1]}")
    print(f"num_periods = {args.num_periods}")
    print(f"num_layers = {2 * args.num_periods}")
    print(f"materials first 10 = {materials[:10]}")
    print(f"materials last 10 = {materials[-10:]}")
    print(f"example thickness first 10 = {[float(v) for v in thickness[0, :10]]}")
    print(f"example thickness last 10 = {[float(v) for v in thickness[0, -10:]]}")
    print(f"wavelength range = {args.wavelength_min}-{args.wavelength_max} nm")
    print(f"num_points = {args.num_points}")
    print(f"output_dim = {2 * args.num_periods}")
    print(f"R shape = {r[0].shape}")
    print(f"T shape = {t[0].shape}")
    print(f"X shape = {x[0].shape}")
    print(f"R min/max = {float(np.min(r)):g}/{float(np.max(r)):g}")
    print(f"T min/max = {float(np.min(t)):g}/{float(np.max(t)):g}")
    print(f"R has NaN/Inf = {not np.isfinite(r).all()}")
    print(f"T has NaN/Inf = {not np.isfinite(t).all()}")


def main():
    parser = argparse.ArgumentParser(description="Stage 8: random multilayer R-only inversion.")
    parser.add_argument("--results-dir", type=str, default="results/stage8_random_multilayer")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--model-type", type=str, default="mlp", choices=["mlp", "cnn", "lstm", "cnn_lstm"])
    parser.add_argument("--training-mode", type=str, default="direct", choices=["direct", "tandem", "hybrid_tandem"])
    parser.add_argument("--input-mode", type=str, default="R", choices=["R", "T", "RT"])
    parser.add_argument("--num-periods", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--wavelength-min", type=float, default=400.0)
    parser.add_argument("--wavelength-max", type=float, default=900.0)
    parser.add_argument("--thickness-min", type=float, default=30.0)
    parser.add_argument("--thickness-max", type=float, default=70.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--tandem-beta", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--run-thickness-range-sweep", action="store_true")
    parser.add_argument("--thickness-ranges", type=str, default="30-70,50-150,80-200,50-300,50-500")
    parser.add_argument("--run-layer-sweep", action="store_true")
    parser.add_argument("--periods-list", type=str, default="4,6,8,10")
    parser.add_argument("--run-input-mode-sweep", action="store_true")
    parser.add_argument("--input-modes", type=str, default="R,T,RT")
    parser.add_argument("--run-model-type-sweep", action="store_true")
    parser.add_argument("--model-types", type=str, default="mlp,cnn")
    parser.add_argument("--run-tnn-sweep", action="store_true")
    parser.add_argument("--run-hybrid-beta-sweep", action="store_true")
    parser.add_argument("--tandem-beta-values", type=str, default="0,0.01,0.03,0.1,0.3,1.0,3.0")
    parser.add_argument("--run-best-seed-sweep", action="store_true")
    parser.add_argument("--seed-values", type=str, default="0,1,2")
    parser.add_argument("--run-multiangle-layer-sweep", action="store_true")
    parser.add_argument("--layer-values", type=str, default="8,12,16,20")
    parser.add_argument("--angles", type=str, default="0,30,45,60")
    parser.add_argument("--run-angle-set-sweep", action="store_true")
    parser.add_argument("--angle-sets", type=str, default="0;0,30,45,60;0,15,30,45,60,75;0,10,20,30,40,50,60,70")
    parser.add_argument("--run-multiangle-validation", action="store_true")
    parser.add_argument("--validation-seeds", type=str, default="0,1,2")
    parser.add_argument("--validation-noise-levels", type=str, default="0,0.005,0.01,0.03")
    parser.add_argument("--validation-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--validation-reference-modes", type=str, default="single_0deg,multi_angle_sp")
    parser.add_argument("--run-multiangle-pinn-weight-sweep", action="store_true")
    parser.add_argument("--pinn-weight-values", type=str, default="0,1e-4,3e-4,1e-3,3e-3,1e-2")
    parser.add_argument("--pinn-weight-name", type=str, default="tandem_beta", choices=["alpha", "tandem_beta"])
    parser.add_argument("--pinn-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--pinn-input-mode", type=str, default="multi_angle_sp", choices=["single_0deg", "multi_angle_s", "multi_angle_sp"])
    parser.add_argument("--pinn-seed", type=int, default=42)
    parser.add_argument("--run-multiangle-pinn-layer-extension", action="store_true")
    parser.add_argument("--extension-layer-values", type=str, default="20,40")
    parser.add_argument("--extension-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--extension-input-mode", type=str, default="multi_angle_sp", choices=["single_0deg", "multi_angle_s", "multi_angle_sp"])
    parser.add_argument("--extension-beta-values", type=str, default="0,auto_best")
    parser.add_argument("--best-weight-summary", type=str, default="")
    parser.add_argument("--extension-seed", type=int, default=42)
    parser.add_argument("--extension-training-mode", type=str, default="hybrid_tandem", choices=["hybrid_tandem"])
    parser.add_argument("--run-random-error-beta-sweep-40", action="store_true")
    parser.add_argument("--random-error-total-layers", type=int, default=40)
    parser.add_argument("--random-error-beta-values", type=str, default="0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3")
    parser.add_argument("--random-error-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--random-error-input-mode", type=str, default="multi_angle_sp", choices=["single_0deg", "multi_angle_s", "multi_angle_sp"])
    parser.add_argument("--random-error-seed", type=int, default=42)
    parser.add_argument("--random-error-model-type", type=str, default="cnn", choices=["mlp", "cnn"])
    parser.add_argument("--random-error-training-mode", type=str, default="hybrid_tandem", choices=["hybrid_tandem"])
    parser.add_argument("--run-model-structure-comparison", action="store_true")
    parser.add_argument("--structure-total-layers", type=int, default=40)
    parser.add_argument("--structure-model-types", type=str, default="cnn,lstm,cnn_lstm")
    parser.add_argument("--structure-beta", type=float, default=1e-3)
    parser.add_argument("--structure-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--structure-input-mode", type=str, default="multi_angle_sp", choices=["single_0deg", "multi_angle_s", "multi_angle_sp"])
    parser.add_argument("--structure-seed", type=int, default=42)
    parser.add_argument("--structure-training-mode", type=str, default="hybrid_tandem", choices=["hybrid_tandem"])
    parser.add_argument("--structure-hidden-size", type=int, default=128)
    parser.add_argument("--structure-num-lstm-layers", type=int, default=2)
    parser.add_argument("--structure-dropout", type=float, default=0.1)
    parser.add_argument("--run-model-seed-validation", action="store_true")
    parser.add_argument("--seed-validation-total-layers", type=int, default=40)
    parser.add_argument("--seed-validation-model-types", type=str, default="cnn,lstm")
    parser.add_argument("--seed-validation-seeds", type=str, default="0,1,2")
    parser.add_argument("--seed-validation-beta", type=float, default=1e-3)
    parser.add_argument("--seed-validation-angle-set", type=str, default="0,15,30,45,60,75")
    parser.add_argument("--seed-validation-input-mode", type=str, default="multi_angle_sp", choices=["single_0deg", "multi_angle_s", "multi_angle_sp"])
    parser.add_argument("--seed-validation-hidden-size", type=int, default=128)
    parser.add_argument("--seed-validation-num-lstm-layers", type=int, default=2)
    parser.add_argument("--seed-validation-dropout", type=float, default=0.1)
    parser.add_argument("--seed-validation-training-mode", type=str, default="hybrid_tandem", choices=["hybrid_tandem"])
    parser.add_argument("--diagnose-rt", action="store_true")
    parser.add_argument("--debug-expansion-only", action="store_true")
    args = parser.parse_args()

    if args.debug_expansion_only:
        debug_expansion(args)
        return
    if args.diagnose_rt:
        output_dir, _ = diagnose_rt(args)
        print("Stage 8 R/T diagnostic finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_thickness_range_sweep:
        output_dir, _ = run_thickness_range_sweep(args)
        print("Stage 8 thickness range sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_layer_sweep:
        output_dir, _ = run_layer_sweep(args)
        print("Stage 8 layer sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_input_mode_sweep:
        output_dir, _ = run_input_mode_sweep(args)
        print("Stage 8 input mode sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_model_type_sweep:
        output_dir, _ = run_model_type_sweep(args)
        print("Stage 8 model type sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_tnn_sweep:
        output_dir, _ = run_tnn_sweep(args)
        print("Stage 8 TNN sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_hybrid_beta_sweep:
        output_dir, _ = run_hybrid_beta_sweep(args)
        print("Stage 8 hybrid tandem beta sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_best_seed_sweep:
        output_dir, _ = run_best_seed_sweep(args)
        print("Stage 8 best seed sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_multiangle_layer_sweep:
        output_dir, _ = run_multiangle_layer_sweep(args)
        print("Stage 8 multiangle layer sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_angle_set_sweep:
        output_dir, _ = run_angle_set_sweep(args)
        print("Stage 8 angle set sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_multiangle_validation:
        output_dir, _ = run_multiangle_validation(args)
        print("Stage 8 multiangle validation finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_multiangle_pinn_weight_sweep:
        output_dir, _ = run_multiangle_pinn_weight_sweep(args)
        print("Stage 8 multiangle PINN/hybrid-tandem weight sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_multiangle_pinn_layer_extension:
        output_dir, _ = run_multiangle_pinn_layer_extension(args)
        print("Stage 8 multiangle PINN/hybrid-tandem layer extension finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_random_error_beta_sweep_40:
        output_dir, _ = run_random_error_beta_sweep_40(args)
        print("Stage 8 random thickness error beta sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_model_structure_comparison:
        output_dir, _ = run_model_structure_comparison(args)
        print("Stage 8 model structure comparison finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_model_seed_validation:
        output_dir, _ = run_model_seed_validation(args)
        print("Stage 8 model seed validation finished.")
        print(f"Results directory: {output_dir}")
        return
    output_dir, _ = run_single_experiment(args)
    print("Stage 8 random multilayer experiment finished.")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
