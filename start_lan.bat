@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\pythonproject\python.exe"
if not exist "%PY%" set "PY=python"

set "LANIP="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-NetIPConfiguration ^| Where-Object { $_.IPv4DefaultGateway -ne $null -and $_.NetAdapter.Status -eq 'Up' } ^| ForEach-Object { $_.IPv4Address.IPAddress } ^| Select-Object -First 1"`) do set "LANIP=%%i"
if not defined LANIP set "LANIP=127.0.0.1"

echo [启动-局域网] Flask JSON API(0.0.0.0:5000) + Gradio WebUI(0.0.0.0:7860)
echo [提示] 同一 Wi-Fi/路由器的设备访问:
echo        WebUI : http://%LANIP%:7860
echo        API   : http://%LANIP%:5000/health
echo [提示] 若手机/其他电脑打不开，请以管理员身份运行 add_lan_firewall_rule.bat 添加入站放行规则
echo [提示] WebUI 的 API 文档页会显示 0.0.0.0:5000，局域网调用时把 0.0.0.0 换成 %LANIP%
"%PY%" app.py --mode all --no-browser --api-host 0.0.0.0 --webui-host 0.0.0.0 %*
pause
