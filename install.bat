@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "APP_ID=WangcaiTranslator"
set "SOURCE=%~dp0"
if "%SOURCE:~-1%"=="\" set "SOURCE=%SOURCE:~0,-1%"
if not defined PUBLIC set "PUBLIC=C:\Users\Public"
set "TARGET=%PUBLIC%\%APP_ID%"

echo Installing Wangcai Translator...
if not exist "%TARGET%" mkdir "%TARGET%"

robocopy "%SOURCE%" "%TARGET%" /E /R:2 /W:1 /NFL /NDL /NJH /NJS ^
 /XD ".git" "work" "experiments" "build" "outputs" "__pycache__" ^
 /XF "*.log" "*.zip"
if errorlevel 8 goto :failed

if not exist "%TARGET%\data" mkdir "%TARGET%\data"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%TARGET%\install_shortcuts.ps1" -TargetDir "%TARGET%" -Variant standard
if errorlevel 1 goto :failed

start "" wscript.exe "%TARGET%\start_wangcai.vbs"
echo.
echo Installation completed.
echo Desktop shortcut: Wangcai Translator
exit /b 0

:failed
echo.
echo Installation failed. Please keep this folder and check the message above.
pause
exit /b 1
