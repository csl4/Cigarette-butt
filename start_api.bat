@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\pythonproject\python.exe"
if not exist "%PY%" set "PY=python"
echo [启动] 仅 Flask JSON API(5000)
"%PY%" app.py --mode api %*
pause
