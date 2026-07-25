import numpy as np
import os
import json

cache = r'C:\Users\Administrator\Desktop\five_layer_b6_only_portable_v1\data_cache_10layer_v1_10M'

for f in sorted(os.listdir(cache)):
    path = os.path.join(cache, f)
    if f.endswith('.npy'):
        shape = np.load(path, mmap_mode='r').shape
        size_gb = os.path.getsize(path) / 1024**3
        print(f'{f}: shape={shape}, size={size_gb:.2f} GB')
    elif f.endswith('.json'):
        with open(path) as fh:
            data = json.load(fh)
            print(json.dumps(data, indent=2)[:800])

print()
r = np.load(os.path.join(cache, 'train_reflectance.npy'), mmap_mode='r')
t = np.load(os.path.join(cache, 'train_thickness_nm.npy'), mmap_mode='r')
print(f'Reflectance shape: {r.shape}')
print(f'Thickness shape: {t.shape}')
print()

check_rows = [7900000, 7946240, 7950000, 7980000, 8000000, 8007680, 8020000, 8050000, 8100000]
for row in check_rows:
    if row < r.shape[0]:
        rd = r[row]
        td = t[row]
        rz = bool(np.all(rd == 0))
        tz = bool(np.all(td == 0))
        r_mean = float(rd.mean())
        t_mean = float(td.mean())
        print(f'  row {row}: R all_zero={rz} mean={r_mean:.4f} | T all_zero={tz} mean={t_mean:.1f}')
