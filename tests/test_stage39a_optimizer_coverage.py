"""Run after Stage39A audit: all audited model parameters must be optimized."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_stage39a_optimizer_coverage():
    p=ROOT/'results/stage39a_overfit_repair/tables/optimizer_parameter_coverage.csv'
    assert p.exists()
    for row in csv.DictReader(p.open(encoding='utf-8')):
        assert row['all_covered'] == 'True' and row['duplicates'] == '0'
