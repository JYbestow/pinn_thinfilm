@echo off
cd /d "%~dp0"
python run_five_layer_b4w.py --device cuda --train-size 50000 --results-dir results\train_50000_seed5101
pause
