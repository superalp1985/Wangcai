@echo off
setlocal EnableExtensions
chcp 65001 >nul

pushd "%TEMP%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_shortcuts.ps1" -Variant standard
popd
pause
