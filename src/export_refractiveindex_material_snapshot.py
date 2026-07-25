"""从本地 refractiveindex.info 快照导出统一的材料 n/k 表。

本脚本只生成新的版本化目录，不修改旧的 ``materials/*.txt``。旧结果使用的
材料表必须保留，否则已生成的光谱、checkpoint 与评估指标将不可再现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from refractiveindex import NoExtinctionCoefficient, RefractiveIndexMaterial


# 这里固定的是“来源页”，不是运行时自动挑选的材料模型。这样同一版本中的
# 每一条光谱都能追溯到同一数据库快照和同一篇来源数据页。
MATERIAL_SOURCES = {
    "SiO2_Malitson.txt": {
        "shelf": "main", "book": "SiO2", "page": "Malitson",
        "role": "20层体系低折射率层",
    },
    "TiO2_Devore_o.txt": {
        "shelf": "main", "book": "TiO2", "page": "Devore-o",
        "role": "20层体系高折射率层（rutile ordinary ray）",
    },
    "Si_Green_2008.txt": {
        "shelf": "main", "book": "Si", "page": "Green-2008",
        "role": "20层体系基底",
    },
    "Si3N4_Luke.txt": {
        "shelf": "main", "book": "Si3N4", "page": "Luke",
        "role": "论文复现中的氮化硅近似材料；实际工艺需另行确认",
    },
    "aSi_Franta.txt": {
        "shelf": "main", "book": "Si", "page": "Franta",
        "role": "论文复现中的a-Si:H候选材料；实际沉积工艺需另行确认",
    },
    "Cu_Johnson.txt": {
        "shelf": "main", "book": "Cu", "page": "Johnson",
        "role": "论文复现中的铜基底",
    },
}


def sha256(path: Path) -> str:
    """返回文件哈希，用于确认后续没有悄悄更换材料表。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_one(output_path: Path, source: dict, wavelength_nm: np.ndarray, database_dir: Path) -> dict:
    """导出一个材料表，并在超出来源有效范围时立即失败，不做外推。"""
    material = RefractiveIndexMaterial(
        source["shelf"], source["book"], source["page"],
        db_path=database_dir, auto_download=False,
    )
    valid_min, valid_max = map(float, material.get_wl_range("nm"))
    if wavelength_nm[0] < valid_min or wavelength_nm[-1] > valid_max:
        raise ValueError(
            f"{source['book']}/{source['page']} 的有效范围为 "
            f"{valid_min:g}-{valid_max:g} nm，不能导出 "
            f"{wavelength_nm[0]:g}-{wavelength_nm[-1]:g} nm。"
        )

    n = np.asarray(material.get_refractive_index(wavelength_nm), dtype=np.float64)
    try:
        k = np.asarray(material.get_extinction_coefficient(wavelength_nm), dtype=np.float64)
    except NoExtinctionCoefficient:
        # 该来源只给出 n；按无吸收模型明确写入 k=0，而非猜测或插值出 k。
        k = np.zeros_like(n)
    if not (np.isfinite(n).all() and np.isfinite(k).all()):
        raise ValueError(f"{source['book']}/{source['page']} 在目标网格上出现非有限 n/k。")

    table = np.column_stack([wavelength_nm, n, np.maximum(k, 0.0)])
    np.savetxt(
        output_path, table, fmt="%.9g", delimiter="\t",
        header="Wavelength(nm)\tn\tk", comments="",
    )
    return {
        **source,
        "valid_wavelength_nm": [valid_min, valid_max],
        "export_wavelength_nm": [float(wavelength_nm[0]), float(wavelength_nm[-1])],
        "points": int(wavelength_nm.size),
        "sha256": sha256(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出可追溯的 refractiveindex.info 材料快照")
    parser.add_argument("--material-dir", type=Path, default=Path("materials"))
    parser.add_argument("--output-dir", type=Path, default=Path("materials/refractiveindex_v1"))
    parser.add_argument("--start-nm", type=float, default=430.0)
    parser.add_argument("--stop-nm", type=float, default=900.0)
    parser.add_argument("--points", type=int, default=1024)
    args = parser.parse_args()

    if args.points < 2 or args.stop_nm <= args.start_nm:
        raise ValueError("需要至少2个递增的波长点。")
    database_dir = args.material_dir / ".refractiveindex_info_db"
    if not (database_dir / "catalog-nk.yml").exists():
        raise FileNotFoundError(
            f"找不到本地数据库快照：{database_dir}。请先显式下载并固定该快照。"
        )

    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录已存在且非空，拒绝覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    wavelength_nm = np.linspace(args.start_nm, args.stop_nm, args.points, dtype=np.float64)

    manifest = {
        "database_commit": (database_dir / ".version").read_text(encoding="utf-8").strip(),
        "database_dir": str(database_dir),
        "wavelength_grid_nm": [float(args.start_nm), float(args.stop_nm), int(args.points)],
        "policy": "只使用本地快照；不在导出或训练时自动联网更新；旧材料和旧结果不覆盖。",
        "materials": {},
    }
    for filename, source in MATERIAL_SOURCES.items():
        manifest["materials"][filename] = export_one(
            output_dir / filename, source, wavelength_nm, database_dir,
        )
    (output_dir / "material_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"已导出 {len(MATERIAL_SOURCES)} 个统一材料表：{output_dir}")


if __name__ == "__main__":
    main()
