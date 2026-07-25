@echo off
cd /d "%~dp0"
python run_five_layer_b4w.py --smoke --device cpu
pause
