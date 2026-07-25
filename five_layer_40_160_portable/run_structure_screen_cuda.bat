@echo off
setlocal
cd /d "%~dp0"

rem 受控结构筛选：两次运行复用同一份 10k/2k/5k/2k 冻结数据。
rem 不使用 --reset-cache；不要与正在进行的 50k 结果目录混用。
set CUDA_VISIBLE_DEVICES=0

python run_five_layer_b4w.py --model b4w --device cuda:0 --cache-dir architecture_screen_cache_10k_seed5101 --cache-train-size 10000 --train-size 10000 --validation-size 2000 --test-size 5000 --external-size 2000 --epochs 50 --microbatch 16 --accumulation 16 --eval-batch 128 --generation-batch 128 --seed 5101 --results-dir results\screen_b4w_10k_seed5101
if errorlevel 1 exit /b %errorlevel%

python run_five_layer_b4w.py --model b6_gated_fpn --device cuda:0 --cache-dir architecture_screen_cache_10k_seed5101 --cache-train-size 10000 --train-size 10000 --validation-size 2000 --test-size 5000 --external-size 2000 --epochs 50 --microbatch 16 --accumulation 16 --eval-batch 128 --generation-batch 128 --seed 5101 --results-dir results\screen_b6_gated_fpn_10k_seed5101
