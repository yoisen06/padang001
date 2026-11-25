# Final measurement run for the report. Takes ~25-35 minutes on the RTX 3050 laptop.
# Close Chrome/Discord/games and keep the charger plugged in before starting.
# Usage (from D:\AoL OS):  powershell -ExecutionPolicy Bypass -File .\run_final.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$out = "final"
New-Item -ItemType Directory -Force -Path "results\$out\logs" | Out-Null
$log = "results\$out\logs\run_final.log"

function Step($name, [string[]]$arguments) {
    $t0 = Get-Date
    "[$($t0.ToString('HH:mm:ss'))] START $name" | Tee-Object -FilePath $log -Append
    & $py @arguments 2>&1 | Out-File -FilePath "results\$out\logs\$name.out.txt" -Encoding utf8
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    "[$((Get-Date).ToString('HH:mm:ss'))] END   $name exit=$code ($mins min)" | Tee-Object -FilePath $log -Append
}

nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,temperature.gpu,power.draw --format=csv |
    Out-File "results\$out\logs\gpu_before.txt" -Encoding utf8
Step "q2_strategies"   @("src\run_strategies.py", "--suite", "q2", "--repeats", "3", "--out", $out)
Step "q3_optimizations" @("src\run_optimizations.py", "--repeats", "3", "--out", $out)
Step "q4_taskmanager"  @("src\run_taskmanager.py", "--out", $out)
Step "charts"          @("src\make_charts.py", $out)
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,temperature.gpu,power.draw --format=csv |
    Out-File "results\$out\logs\gpu_after.txt" -Encoding utf8
"done" | Tee-Object -FilePath $log -Append
