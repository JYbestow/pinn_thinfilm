$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$configs = @('configs/final_unified_layer6_completion.yaml', 'configs/final_unified_layer10_completion.yaml')
foreach ($config in $configs) {
    python src/final_unified_40_160_pipeline.py --config $config --phase preflight --resume
    python src/final_unified_train_main.py --config $config --seed 0 --resume
    python src/final_unified_train_physics.py --config $config --model pinn_mse --beta 0.0003 --d1-weight 0.001 --prior 0 --seed 0 --resume
    python src/final_unified_train_physics.py --config $config --model pinn_multiscale --beta 0.003 --d1-weight 0.001 --prior 0 --seed 0 --resume
}
