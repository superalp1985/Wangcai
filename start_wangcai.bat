@echo off
setlocal
cd /d "%~dp0"

set "LAUNCHER=%~dp0launch_wangcai.py"
set "BUNDLED_PYW=%~dp0python\pythonw.exe"
set "BUNDLED_PY=%~dp0python\python.exe"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "VENV_PYW=%~dp0.venv\Scripts\pythonw.exe"

if exist "%BUNDLED_PYW%" (
  start "" "%BUNDLED_PYW%" "%LAUNCHER%"
  exit /b 0
)

if exist "%VENV_PYW%" (
  start "" "%VENV_PYW%" "%LAUNCHER%"
  exit /b 0
)

where pyw >nul 2>nul
if %errorlevel%==0 (
  start "" pyw -3.12 "%LAUNCHER%"
  exit /b 0
)

where pythonw >nul 2>nul
if %errorlevel%==0 (
  start "" pythonw "%LAUNCHER%"
  exit /b 0
)

if exist "%VENV_PY%" (
  start "" "%VENV_PY%" "%LAUNCHER%"
  exit /b %errorlevel%
)

if exist "%BUNDLED_PY%" (
  start "" "%BUNDLED_PY%" "%LAUNCHER%"
  exit /b %errorlevel%
)

where py >nul 2>nul
if %errorlevel%==0 (
  py -3.12 "%LAUNCHER%"
  exit /b %errorlevel%
)

where python >nul 2>nul
if %errorlevel%==0 (
  python "%LAUNCHER%"
  exit /b %errorlevel%
)

echo Python runtime was not found.
echo The bundled Python runtime is missing. Reinstall the package.
pause
exit /b 1
