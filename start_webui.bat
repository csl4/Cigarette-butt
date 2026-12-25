@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\pythonproject\python.exe"
if not exist "%PY%" set "PY=python"
echo [启动] 仅 Gradio WebUI(7860)
"%PY%" app.py --mode webui %*
pause
