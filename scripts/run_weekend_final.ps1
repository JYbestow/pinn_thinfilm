param([switch]$Resume = $true)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$args = @('src/final_pipeline.py', '--config', 'configs/final_40_160.yaml', '--all')
if ($Resume) { $args += '--resume' }
python @args 2>&1 | Tee-Object -FilePath 'results/final_40_160_v1/logs/weekend_run.log'
