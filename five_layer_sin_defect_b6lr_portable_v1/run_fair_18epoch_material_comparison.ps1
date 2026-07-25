# Controlled material-stack comparison for five-layer B6-LR.
# Stage 1: all stacks use the original 12-epoch cosine schedule, 1e-3 to 1e-5.
# Stage 2: each completed stage-1 directory is copied, then extended by six
# cosine-decay epochs, 1e-5 to 1e-6. Source results are never overwritten.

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

# The binary-periodic baseline must be rerun for 12 (rather than 10) first-stage epochs.
$binaryCache = Join-Path $package "data_cache_5layer_binary_periodic_400_900_1M_v1"
$binaryFirst = Join-Path $results "b6lr_1M_binary_periodic_400_900_seed5101_ep12_v1"
if (-not (Test-Path -LiteralPath $binaryFirst)) {
    Invoke-Training (@("--stack", "binary_periodic", "--cache-dir", $binaryCache, "--results-dir", $binaryFirst) + $common)
} else {
    Write-Host "Binary first-stage result exists: $binaryFirst"
}

$jobs = @(
    [PSCustomObject]@{
        Stack = "binary_periodic"
        Cache = $binaryCache
        Source = $binaryFirst
        Destination = (Join-Path $results "b6lr_1M_binary_periodic_400_900_seed5101_ep12_continuation_cosine_e6_v1")
    },
    [PSCustomObject]@{
        Stack = "sin_defect"
        Cache = (Join-Path $package "data_cache_5layer_sin_defect_400_900_v2")
        Source = (Join-Path $results "b6lr_1M_sin_defect_400_900_seed5101_ep12_v2")
        Destination = (Join-Path $results "b6lr_1M_sin_defect_400_900_seed5101_ep12_continuation_cosine_e6_v1")
    },
    [PSCustomObject]@{
        Stack = "sin_shifted_defect"
        Cache = (Join-Path $package "data_cache_5layer_sin_shifted_400_900_1M_v1")
        Source = (Join-Path $results "b6lr_1M_sin_shifted_400_900_seed5101_ep12_v3")
        Destination = (Join-Path $results "b6lr_1M_sin_shifted_400_900_seed5101_ep12_continuation_cosine_e6_v1")
    }
)

foreach ($job in $jobs) {
    if (-not (Test-Path -LiteralPath $job.Source)) {
        throw "Missing first-stage result: $($job.Source)"
    }
    if (-not (Test-Path -LiteralPath $job.Cache)) {
        throw "Missing frozen data cache: $($job.Cache)"
    }
    if (-not (Test-Path -LiteralPath $job.Destination)) {
        Copy-Item -LiteralPath $job.Source -Destination $job.Destination -Recurse
    } else {
        Write-Host "Continuation directory exists: $($job.Destination)"
    }

    Invoke-Training (@(
        "--stack", $job.Stack,
        "--cache-dir", $job.Cache,
        "--results-dir", $job.Destination,
        "--resume",
        "--continuation-epochs", "6",
        "--continuation-start-lr", "0.00001",
        "--continuation-end-lr", "0.000001"
    ) + $common)
}

Write-Host "Completed: 12-epoch first stage plus a shared six-epoch cosine continuation for all stacks."
