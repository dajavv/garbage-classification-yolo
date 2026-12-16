# -*- coding: utf-8 -*-
<#
垃圾分类毕设 · E2 类别加权实验（cls_pw=1.0），50 轮后自动做 test 逐类评估。
参数与 E1 完全对齐，只多一个 cls_pw=1.0，保证可比性。

用法：
    pwsh -File E:\桌面\毕设\class\run_e2.ps1
#>

$ErrorActionPreference = 'Continue'
$venv   = 'E:\桌面\毕设\ultralytics-main\.venv'
$py     = Join-Path $venv 'Scripts\python.exe'
$yolo   = Join-Path $venv 'Scripts\yolo.exe'
$repo   = 'E:\桌面\毕设\ultralytics-main'
$proj   = 'E:\桌面\毕设\ultralytics-main\runs'
$data   = 'E:\桌面\毕设\class\classification_clean'
$name   = 'cls_pw1'
$status = 'E:\桌面\毕设\run_status.txt'
$log    = 'E:\桌面\毕设\train_cls_pw1.log'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $repo

# 训练期间阻止系统空闲待机
Add-Type -Namespace Win -Name Native -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
[Win.Native]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null

function Log($msg) {
    $line = "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss'))  $msg"
    Add-Content -LiteralPath $status -Value $line -Encoding utf8
    Write-Output $line
}

function Done-Epochs($n) {
    $csv = Join-Path $proj "$n\results.csv"
    if (-not (Test-Path -LiteralPath $csv)) { return 0 }
    return ((Get-Content -LiteralPath $csv | Measure-Object -Line).Lines - 1)
}

Log "===== E2 启动（cls_pw=1.0）====="
$os = Get-CimInstance Win32_OperatingSystem
Log ("可用内存 {0:N2} GB / 共 {1:N2} GB" -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB))

# 清空同名目录，避免 ultralytics 自动续号成 cls_pw1-2
$dir = Join-Path $proj $name
if (Test-Path -LiteralPath $dir) {
    Log "已存在 $name，先删除旧目录"
    Remove-Item -LiteralPath $dir -Recurse -Force
}

Log "开始训练：50 轮，imgsz=224，batch=64，workers=0，cls_pw=1.0"
& $yolo classify train model='yolo26n-cls.pt' data=$data epochs=50 imgsz=224 batch=64 workers=0 `
    device=0 seed=0 project=$proj name=$name cls_pw=1.0 *> $log
$code = $LASTEXITCODE
Log "训练结束 exit=$code，已完成 $(Done-Epochs $name) 轮"

$best = Join-Path $proj "$name\weights\best.pt"
if (Test-Path -LiteralPath $best) {
    Log "开始 test 集逐类评估"
    & $py -u 'E:\桌面\毕设\class\eval_per_class.py' --model "$proj\$name\weights\best.pt" `
        --data $data --split test --workers 0 --name $name *> 'E:\桌面\毕设\eval_cls_pw1.log'
    Log "评估结束 exit=$LASTEXITCODE"
} else {
    Log "未找到 best.pt，跳过评估"
}

Log "===== E2 全部完成 ===="
