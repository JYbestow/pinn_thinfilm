@echo off
setlocal
cd /d "%~dp0"

rem 只需要在此处确认 B4-W 的冻结缓存位置；若 B4 文件夹改名，只改这一行。
set "B4_CACHE_DIR=..\five_layer_40_160_portable\data_cache_5layer_v1"

if not exist "%B4_CACHE_DIR%\dataset_manifest.json" (
  echo 未找到 B4-W 的 dataset_manifest.json：%B4_CACHE_DIR%
  echo 请修改本文件中的 B4_CACHE_DIR，指向 B4-W 的 data_cache_5layer_v1 文件夹。
  exit /b 1
)

set CUDA_VISIBLE_DEVICES=0
python run_b6.py --device cuda:0 --cache-dir "%B4_CACHE_DIR%" --cache-train-size 50000 --train-size 50000 --validation-size 5000 --test-size 10000 --external-size 5000 --epochs 50 --microbatch 16 --accumulation 16 --eval-batch 128 --generation-batch 128 --seed 5101 --results-dir results\b6_50k_seed5101
