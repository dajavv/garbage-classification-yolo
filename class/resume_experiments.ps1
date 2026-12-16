# -*- coding: utf-8 -*-
<#
垃圾分类毕设 · 断点续跑脚本
用途：baseline 训到一半被中断（关机/睡眠/结束进程）后，从 last.pt 接着训，再自动评估、再跑 E2 对照组。

用法：
    pwsh -File E:\桌面\毕设\class\resume_experiments.ps1
#>

$ErrorActionPreference = 'Continue'
$venv   = 'E:\桌面\毕设\ultralytics-main\.venv'
$py     = Join-Path $venv 'Scripts\python.exe'
$yolo   = Join-Path $venv 'Scripts\yolo.exe'
$repo   = 'E:\桌面\毕设\ultralytics-main'
$data   = 'E:\桌面\毕设\class\classification_clean'
$proj   = 'E:\桌面\毕设\ultralytics-main\runs'
$status = 'E:\桌面\毕设\run_status.txt'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $repo

# 训练期间阻止系统待机（ES_CONTINUOUS | ES_SYSTEM_REQUIRED），脚本退出时自动失效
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

function Clear-Run($name) {
    Get-ChildItem -LiteralPath $proj -Directory -Filter "$name*" -ErrorAction SilentlyContinue |
        ForEach-Object {
            Log "清理旧目录: $($_.Name)"
            Remove-Item -LiteralPath $_.FullName -Recurse -Force
        }
}

function Eval-It($name) {
    if (-not (Test-Path -LiteralPath (Join-Path $proj "$name\weights\best.pt"))) {
        Log "$name 无 best.pt，跳过评估"; return
    }
    & $py -u 'E:\桌面\毕设\class\eval_per_class.py' --model "runs\$name\weights\best.pt" --split test --workers 0 --name $name *> "E:\桌面\毕设\eval_$name.log"
    Log "$name 评估结束 exit=$LASTEXITCODE"
}

Log "===== 续跑启动 ====="

# ---------- E1：接着训 ----------
$done = Done-Epochs 'baseline'
if ($done -ge 50) {
    Log "E1 baseline 已跑满 $done 轮，跳过训练"
} elseif (Test-Path -LiteralPath (Join-Path $proj 'baseline\weights\last.pt')) {
    Log "E1 baseline 已完成 $done/50 轮，从 last.pt 续跑"
    & $yolo classify train resume=True model='runs\baseline\weights\last.pt' *> 'E:\桌面\毕设\train_baseline_resume.log'
    Log "E1 续跑结束 exit=$LASTEXITCODE，(此刻 $(Done-Epochs 'baseline') 轮)"
} else {
    Log "E1 无 last.pt，从零开训"
    & $yolo classify train model=yolo26n-cls.pt "data=$data" "project=$proj" epochs=50 imgsz=224 batch=64 workers=0 device=0 seed=0 name=baseline *> 'E:\桌面\毕设\train_baseline.log'
    Log "E1 训练结束 exit=$LASTEXITCODE"
}
Eval-It 'baseline'

# ---------- E2：新跑对照组 ----------
$done2 = Done-Epochs 'cls_pw1'
if ($done2 -ge 50) {
    Log "E2 cls_pw1 已跑满 $done2 轮，跳过训练"
} else {
    Clear-Run 'cls_pw1'
    Log "E2 开始：cls_pw1（与 E1 唯一差异 cls_pw=1.0）"
    & $yolo classify train model=yolo26n-cls.pt "data=$data" "project=$proj" epochs=50 imgsz=224 batch=64 workers=0 device=0 seed=0 cls_pw=1.0 name=cls_pw1 *> 'E:\桌面\毕设\train_cls_pw1.log'
    Log "E2 训练结束 exit=$LASTEXITCODE"
}
Eval-It 'cls_pw1'

Log "===== 全部完成 ====="
