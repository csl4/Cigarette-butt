@echo off
setlocal
title Add LAN firewall rules for Cigarette Butt WebUI 7860 and API 5000
net session >nul 2>&1
if errorlevel 1 goto :elevate
goto :apply

:elevate
echo Requesting administrator privileges...
powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
exit /b

:apply
set "RULE1=CigaretteButt WebUI 7860 - LAN"
set "RULE2=CigaretteButt API 5000 - LAN"
netsh advfirewall firewall delete rule name="%RULE1%" >nul 2>&1
netsh advfirewall firewall add rule name="%RULE1%" dir=in action=allow protocol=TCP localport=7860 remoteip=localsubnet profile=any enable=yes
if errorlevel 1 goto :fail
netsh advfirewall firewall delete rule name="%RULE2%" >nul 2>&1
netsh advfirewall firewall add rule name="%RULE2%" dir=in action=allow protocol=TCP localport=5000 remoteip=localsubnet profile=any enable=yes
if errorlevel 1 goto :fail
echo [OK] Inbound rules added: TCP 7860 and TCP 5000 allow, from local subnet only.
goto :show
:fail
echo [FAILED] Could not add the rule. Run this file as administrator.
:show
echo.
netsh advfirewall firewall show rule name="%RULE1%" | findstr /I /C:"Rule Name" /C:"Enabled" /C:"LocalPort" /C:"RemoteIP" /C:"Action"
echo.
netsh advfirewall firewall show rule name="%RULE2%" | findstr /I /C:"Rule Name" /C:"Enabled" /C:"LocalPort" /C:"RemoteIP" /C:"Action"
echo.
if /i not "%~1"=="--auto" pause
endlocal
