@echo off
setlocal

REM 近衬底 Si3N4 缺陷层的正式可比实验：只改变 Si3N4 所在层位置。
REM 100 万样本、12 epoch、B6LR；缓存与此前 25 万探索性缓存严格分开。
cd /d "%~dp0"

if not exist "results\b6lr_1M_sin_shifted_400_900_seed5101_ep12_v1" (
    mkdir "results\b6lr_1M_sin_shifted_400_900_seed5101_ep12_v1"
)

"C:\Users\HJY\AppData\Local\Programs\Python\Python39\python.exe" -u run_five_layer_sin_defect_b6lr.py ^
  --model b6_gated_fpn ^
  --stack sin_shifted_defect ^
  --device cuda ^
  --cache-dir data_cache_5layer_sin_shifted_400_900_1M_v1 ^
  --results-dir results\b6lr_1M_sin_shifted_400_900_seed5101_ep12_v1 ^
  --cache-train-size 1000000 ^
  --train-size 1000000 ^
  --validation-size 5000 ^
  --test-size 10000 ^
  --external-size 5000 ^
  --epochs 12 ^
  --microbatch 256 ^
  --accumulation 2 ^
  --eval-batch 512 ^
  --generation-batch 512 ^
  --learning-rate 0.001 ^
  --lr-schedule cosine_warmup ^
  --weight-decay 0 ^
  --seed 5101 ^
  --train-seed 5101 ^
  1> results\b6lr_1M_sin_shifted_400_900_seed5101_ep12_v1\stdout.log ^
  2> results\b6lr_1M_sin_shifted_400_900_seed5101_ep12_v1\stderr.log

endlocal
