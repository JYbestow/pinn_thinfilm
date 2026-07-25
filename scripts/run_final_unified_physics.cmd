@echo off
cd /d "D:\document\已用\学习资料\大三春夏\大三短学期生产实习\pinn_thinfilm"
start "UnifiedV2Monitor" /b python src\final_unified_resource_monitor.py
python src\final_unified_orchestrate.py --resume 1>>"results\final_unified_40_160_v2\logs\physics_orchestrator_stdout.log" 2>>"results\final_unified_40_160_v2\logs\physics_orchestrator_stderr.log"
