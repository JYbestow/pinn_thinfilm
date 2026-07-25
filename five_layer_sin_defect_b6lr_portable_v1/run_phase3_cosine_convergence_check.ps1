# Phase 3 convergence check.  Preserve 18-epoch results and append six epochs
# in a fresh directory with the common cosine schedule 1e-6 -> 1e-7.

$ErrorActionPreference = "Stop"
$package = $PSScriptRoot
$trainer = Join-Path $package "run_five_layer_sin_defect_b6lr.py"
$results = Join-Path $package "results"

function Invoke-Training {
    param([string[]]$ArgsList)
    & python -u $trainer @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Training command failed with exit code $LASTEXITCODE"
    }
}

$common = @(
    "--model", "b6_gated_fpn",
    "--device", "cuda",
    "--cache-train-size", "1000000",
    "--train-size", "1000000",
    "--validation-size", "5000",
    "--test-size", "10000",
    "--external-size", "5000",
    "--epochs", "12",
    "--microbatch", "256",
    "--accumulation", "2",
    "--eval-batch", "128",
    "--generation-batch", "128",
    "--learning-rate", "0.001",
    "--lr-schedule", "cosine_warmup",
    "--seed", "5101",
    "--train-seed", "5101"
)

$jobs = @(
    [PSCustomObject]@{
        Stack = "binary_periodic"
        Cache = (Join-Path $package "data_cache_5layer_binary_periodic_400_900_1M_v1")
        Source = (Join-Path $results "b6lr_1M_binary_periodic_400_900_seed5101_ep12_continuation_cosine_e6_v1")
        Destination = (Join-Path $results "b6lr_1M_binary_periodic_400_900_seed5101_ep18_phase3_cosine_e6_v1")
    },
    [PSCustomObject]@{
        Stack = "sin_defect"
        Cache = (Join-Path $package "data_cache_5layer_sin_defect_400_900_v2")
        Source = (Join-Path $results "b6lr_1M_sin_defect_400_900_seed5101_ep12_continuation_cosine_e6_v1")
        Destination = (Join-Path $results "b6lr_1M_sin_defect_400_900_seed5101_ep18_phase3_cosine_e6_v1")
    },
    [PSCustomObject]@{
        Stack = "sin_shifted_defect"
        Cache = (Join-Path $package "data_cache_5layer_sin_shifted_400_900_1M_v1")
        Source = (Join-Path $results "b6lr_1M_sin_shifted_400_900_seed5101_ep12_continuation_cosine_e6_v1")
        Destination = (Join-Path $results "b6lr_1M_sin_shifted_400_900_seed5101_ep18_phase3_cosine_e6_v1")
    }
)

foreach ($job in $jobs) {
    if (-not (Test-Path -LiteralPath $job.Source)) { throw "Missing 18-epoch source: $($job.Source)" }
    if (-not (Test-Path -LiteralPath $job.Cache)) { throw "Missing frozen data cache: $($job.Cache)" }
    if (-not (Test-Path -LiteralPath $job.Destination)) {
        Copy-Item -LiteralPath $job.Source -Destination $job.Destination -Recurse
    }
    $statePath = Join-Path $job.Destination "run_state.json"
    if (Test-Path -LiteralPath $statePath) {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if ($state.status -eq "completed" -and [int]$state.epoch -ge 24) {
            Write-Host "Phase-3 result already complete; skipping: $($job.Destination)"
            continue
        }
    }
    Invoke-Training (@(
        "--stack", $job.Stack,
        "--cache-dir", $job.Cache,
        "--results-dir", $job.Destination,
        "--resume",
        "--continuation-from-epoch", "18",
        "--continuation-epochs", "6",
        "--continuation-start-lr", "0.000001",
        "--continuation-end-lr", "0.0000001"
    ) + $common)
}

Write-Host "Completed: all stacks reached 24 epochs after the phase-3 convergence check."
