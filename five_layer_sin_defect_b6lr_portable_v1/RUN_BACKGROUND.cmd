@echo off
setlocal
cd /d "%~dp0"

if not exist .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2 mkdir .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2

python -u run_five_layer_sin_defect_b6lr.py ^
  --model b6_gated_fpn ^
  --stack sin_defect ^
  --device cuda ^
  --cache-dir .\data_cache_5layer_sin_defect_400_900_v2 ^
  --results-dir .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2 ^
  --cache-train-size 1000000 ^
  --train-size 1000000 ^
  --validation-size 5000 ^
  --test-size 10000 ^
  --external-size 5000 ^
  --epochs 12 ^
  --microbatch 256 ^
  --accumulation 2 ^
  --eval-batch 512 ^
  --generation-batch 256 ^
  --learning-rate 0.001 ^
  --lr-schedule cosine_warmup ^
  --seed 5101 ^
  --train-seed 5101 ^
  >> .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2\launcher_stdout.log ^
  2>> .\results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2\launcher_stderr.log

endlocal
