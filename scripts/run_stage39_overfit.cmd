@echo off
cd /d "%~dp0.."
"C:\Users\HJY\AppData\Local\Programs\Python\Python39\python.exe" src\stage39_backbone_architecture_audit.py --config configs\stage39_backbone_architecture.yaml --phase overfit --resume --device cuda
