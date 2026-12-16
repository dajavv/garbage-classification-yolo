@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
"E:\桌面\毕设\ultralytics-main\.venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo [启动失败] 请把上面的错误信息截图发给我
    pause
)
