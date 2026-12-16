# -*- coding: utf-8 -*-
<#
E2 续跑：从 runs\cls_pw1\weights\last.pt 继续到 50 轮，跑完自动做 test 逐类评估。
用法：pwsh -File E:\桌面\毕设\class\resume_e2.ps1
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
$log    = 'E:\桌面\毕设\train_cls_pw1_resume.log'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $repo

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

$os = Get-CimInstance Win32_OperatingSystem
Log "===== E2 续跑启动 ====="
Log ("可用内存 {0:N2} GB / 共 {1:N2} GB，已完成 {2}/50 轮" -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB), (Done-Epochs $name))

& $yolo classify train resume=True model="runs\$name\weights\last.pt" *> $log
Log "续跑结束 exit=$LASTEXITCODE，共 $(Done-Epochs $name) 轮"

if (Test-Path -LiteralPath "$proj\$name\weights\best.pt") {
    & $py -u 'E:\桌面\毕设\class\eval_per_class.py' --model "$proj\$name\weights\best.pt" `
        --data $data --split test --workers 0 --name $name *> 'E:\桌面\毕设\eval_cls_pw1.log'
    Log "评估结束 exit=$LASTEXITCODE"
}
Log "===== E2 续跑流程结束 ===="
