# -*- coding: utf-8 -*-
<#
垃圾分类毕设 · 实验流水线（E1 基线 + E2 类别加权）

用法：
    pwsh -File E:\桌面\毕设\class\run_experiments.ps1

设计要点（都是踩坑后定下来的）：
  1. 显式传 project，输出固定在 runs\<name>
  2. 跑前删除同名目录（含 name-2/-3 这种框架自动续号），避免"评估找不到 best.pt"
  3. workers=0：本机 Windows 上 DataLoader 多进程会长时间卡住，单进程反而稳
  4. 两个实验除 cls_pw 外参数完全一致，保证可比
  5. 训练完自动做 test 集逐类评估

进度：E:\桌面\毕设\run_status.txt
日志：train_baseline.log / eval_baseline.log / train_cls_pw1.log / eval_cls_pw1.log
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

function Log($msg) {
    $line = "$([DateTime]::Now.ToString('HH:mm:ss'))  $msg"
    Add-Content -LiteralPath $status -Value $line -Encoding utf8
    Write-Output $line
}

function Clear-Run($name) {
    Get-ChildItem -LiteralPath $proj -Directory -Filter "$name*" -ErrorAction SilentlyContinue |
        ForEach-Object {
            Log "清理旧目录: $($_.Name)"
            Remove-Item -LiteralPath $_.FullName -Recurse -Force
        }
}

function Run-One($name, $extra) {
    Clear-Run $name
    $trainLog = "E:\桌面\毕设\train_$name.log"
    $evalLog  = "E:\桌面\毕设\eval_$name.log"

    Log "$name 开始训练（50 轮，batch=64，workers=0，$extra）"
    $args = @('classify','train','model=yolo26n-cls.pt',"data=$data","project=$proj",
              'epochs=50','imgsz=224','batch=64','workers=0','device=0','seed=0',"name=$name")
    if ($extra) { $args += $extra }
    & $yolo @args *> $trainLog
    Log "$name 训练结束 exit=$LASTEXITCODE"

    $best = Join-Path $proj "$name\weights\best.pt"
    if (-not (Test-Path -LiteralPath $best)) {
        Log "$name 未产出 best.pt，跳过评估"
        return
    }
    & $py -u 'E:\桌面\毕设\class\eval_per_class.py' --model "runs\$name\weights\best.pt" --split test --workers 0 --name $name *> $evalLog
    Log "$name 评估结束 exit=$LASTEXITCODE"
}

Log "===== 实验流水线启动 ====="
Run-One 'baseline' ''
Run-One 'cls_pw1'  'cls_pw=1.0'
Log "===== 全部完成 ====="
