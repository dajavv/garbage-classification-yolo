# -*- coding: utf-8 -*-
<#
垃圾分类毕设 · 只跑 baseline（E1），跑满 50 轮后自动做 test 逐类评估，然后停止。
不启动 E2 对照组（E2 用 run_experiments.ps1 或单独命令，等需要时再跑）。

用法：
    pwsh -File E:\桌面\毕设\class\run_baseline_only.ps1
#>

$ErrorActionPreference = 'Continue'
$venv   = 'E:\桌面\毕设\ultralytics-main\.venv'
$py     = Join-Path $venv 'Scripts\python.exe'
$yolo   = Join-Path $venv 'Scripts\yolo.exe'
$repo   = 'E:\桌面\毕设\ultralytics-main'
$proj   = 'E:\桌面\毕设\ultralytics-main\runs'
$status = 'E:\桌面\毕设\run_status.txt'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $repo

# 训练期间阻止系统空闲待机
Add-Type -Namespace Win -Name Native -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
[Win.Native]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null

function Log($msg) {
    $line = "$([DateTime]::Now.ToString('HH:mm:ss'))  $msg"
    Add-Content -LiteralPath $status -Value $line -Encoding utf8
    Write-Output $line
}

function Done-Epochs($name) {
    $csv = Join-Path $proj "$name\results.csv"
    if (-not (Test-Path -LiteralPath $csv)) { return 0 }
    return ((Get-Content -LiteralPath $csv | Measure-Object -Line).Lines - 1)
}

Log "===== 只跑 E1（不跑 E2）====="
$done = Done-Epochs 'baseline'
if ($done -ge 50) {
    Log "baseline 已跑满 $done 轮，直接评估"
} else {
    Log "baseline 已完成 $done/50 轮，从 last.pt 续跑到 50 轮"
    & $yolo classify train resume=True model='runs\baseline\weights\last.pt' *> 'E:\桌面\毕设\train_baseline_resume.log'
    Log "baseline 续跑结束 exit=$LASTEXITCODE，共 $(Done-Epochs 'baseline') 轮"
}

if (Test-Path -LiteralPath (Join-Path $proj 'baseline\weights\best.pt')) {
    & $py -u 'E:\桌面\毕设\class\eval_per_class.py' --model 'runs\baseline\weights\best.pt' --split test --workers 0 --name baseline *> 'E:\桌面\毕设\eval_baseline.log'
    Log "baseline 评估结束 exit=$LASTEXITCODE"
} else {
    Log "无 best.pt，跳过评估"
}

Log "===== E1 完成，E2 未启动 ====="
