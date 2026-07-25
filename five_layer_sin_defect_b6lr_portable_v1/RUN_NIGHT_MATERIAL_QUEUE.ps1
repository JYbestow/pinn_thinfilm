$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# 这不是训练健康监测；它只等待已在运行的任务产生 summary.json，随后顺序启动下一项，
# 以避免多个 TMM/训练进程同时占用同一张 GPU。
$deadline = (Get-Date).AddHours(12)
$currentResult = Join-Path $PSScriptRoot "results\b6lr_1M_sin_defect_400_900_seed5101_ep12_v2"

while (-not (Test-Path -LiteralPath (Join-Path $currentResult "summary.json"))) {
    if ((Get-Date) -ge $deadline) {
        "[$(Get-Date -Format o)] deadline reached before central-defect completion" |
            Add-Content -LiteralPath (Join-Path $PSScriptRoot "night_queue.log")
        exit 0
    }
    Start-Sleep -Seconds 600
}

# 正式、可与中心缺陷层公平比较的二元周期基线：相同材料文件、波段、样本量和训练协议。
New-Item -ItemType Directory -Force -Path .\results\b6lr_1M_binary_periodic_400_900_seed5101_ep12 | Out-Null
python -u .\run_five_layer_sin_defect_b6lr.py `
  --model b6_gated_fpn --stack binary_periodic --device cuda `
  --cache-dir .\data_cache_5layer_binary_periodic_400_900_v1 `
  --results-dir .\results\b6lr_1M_binary_periodic_400_900_seed5101_ep12 `
  --cache-train-size 1000000 --train-size 1000000 `
  --validation-size 5000 --test-size 10000 --external-size 5000 `
  --epochs 12 --microbatch 256 --accumulation 2 --eval-batch 512 --generation-batch 256 `
  --learning-rate 0.001 --lr-schedule cosine_warmup --seed 5101 --train-seed 5101 `
  2>&1 | Tee-Object -FilePath .\results\b6lr_1M_binary_periodic_400_900_seed5101_ep12\console_queue.log

# 若上述正式对照完成且尚未到 12 小时截止线，运行一个明确标记为 exploratory 的位置筛选。
if ((Get-Date) -lt $deadline) {
    New-Item -ItemType Directory -Force -Path .\results\exploratory_b6lr_250k_sin_shifted_400_900_seed5101_ep8 | Out-Null
    python -u .\run_five_layer_sin_defect_b6lr.py `
      --model b6_gated_fpn --stack sin_shifted_defect --device cuda `
      --cache-dir .\data_cache_5layer_sin_shifted_400_900_v1 `
      --results-dir .\results\exploratory_b6lr_250k_sin_shifted_400_900_seed5101_ep8 `
      --cache-train-size 250000 --train-size 250000 `
      --validation-size 5000 --test-size 10000 --external-size 5000 `
      --epochs 8 --microbatch 256 --accumulation 2 --eval-batch 512 --generation-batch 256 `
      --learning-rate 0.001 --lr-schedule cosine_warmup --seed 5101 --train-seed 5101 `
      2>&1 | Tee-Object -FilePath .\results\exploratory_b6lr_250k_sin_shifted_400_900_seed5101_ep8\console_queue.log
}
