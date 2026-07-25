"""Run after Stage39A audit: fixed subset must remain hash-stable."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_stage39a_fixed_subset_manifest_exists():
    p=ROOT/'results/stage39a_overfit_repair/fixed_subset/sha256.json'
    assert p.exists()
    assert {'indices','thickness','reflectance','input'} <= set(json.loads(p.read_text(encoding='utf-8')))
