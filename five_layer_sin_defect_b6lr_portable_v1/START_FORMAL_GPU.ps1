$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# 独立缓存和结果目录；不会读取或覆盖原五层 B6 的二元周期数据。
python .\run_five_layer_sin_defect_b6lr.py `
  --model b6_gated_fpn `
  --stack sin_defect `
  --device cuda `
  --cache-dir .\data_cache_5layer_sin_defect_400_900_v2 `
  --results-dir .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2 `
  --cache-train-size 1000000 `
  --train-size 1000000 `
  --validation-size 5000 `
  --test-size 10000 `
  --external-size 5000 `
  --epochs 12 `
  --microbatch 256 `
  --accumulation 2 `
  --eval-batch 512 `
  --generation-batch 256 `
  --learning-rate 0.001 `
  --lr-schedule cosine_warmup `
  --seed 5101 `
  --train-seed 5101
