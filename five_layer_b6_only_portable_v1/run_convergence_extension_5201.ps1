# 受控收敛补训：同一冻结数据、同一 train seed、同一低学习率和附加 epoch。
# 三个任务严格串行，避免同时争用同一张 GPU；原始 50-epoch 结果不会被写入或覆盖。
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$cache = '..\five_layer_40_160_portable\data_cache_5layer_v1'
$outRoot = 'results\convergence_extension_30ep_v4'
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null
$common = @(
    '--cache-dir', $cache,
    '--device', 'cuda:0',
    '--epochs', '30',
    '--patience', '8',
    '--min-delta-nm', '0.005',
    '--learning-rate', '2e-4',
    '--microbatch', '128',
    '--accumulation', '4',
    '--eval-batch', '128',
    '--train-size', '50000',
    '--validation-size', '5000',
    '--test-size', '10000',
    '--external-size', '5000',
    '--train-seed', '5201'
)

function Start-Extension([string]$model, [string]$checkpoint, [string]$name) {
    $resultDir = Join-Path $outRoot $name
    $logPath = Join-Path $outRoot "$name`_console.log"
    if (Test-Path -LiteralPath $resultDir) {
        throw "结果目录已存在，为避免覆盖而停止：$resultDir"
    }
    & python -u fine_tune_best_checkpoint.py --model $model --source-checkpoint $checkpoint --results-dir $resultDir @common 2>&1 |
        Tee-Object -FilePath $logPath
    if ($LASTEXITCODE -ne 0) {
        throw "$name 补训失败，exit code=$LASTEXITCODE"
    }
}

Start-Extension 'b4w' '..\five_layer_40_160_portable\results\b4w_data5101_train5201\best_model.pt' 'b4w_seed5201'
Start-Extension 'b6_gated_fpn' 'results\b6_data5101_train5201\best_model.pt' 'b6_seed5201'
Start-Extension 'b8_layer_query' 'results\b8_data5101_train5201\best_model.pt' 'b8_seed5201'
