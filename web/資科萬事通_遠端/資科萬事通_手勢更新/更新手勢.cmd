@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if exist "..\.venv\Scripts\python.exe" goto venv
python.exe -I -B -X utf8 -c "import sys; sys.exit(sys.version_info[:2] < (3,10))" >nul 2>&1
if errorlevel 1 goto pylauncher
python.exe -I -B -X utf8 update.py
goto finish
:pylauncher
py.exe -3 -I -B -X utf8 update.py
goto finish
:venv
"..\.venv\Scripts\python.exe" -I -B -X utf8 update.py
:finish
set "result=%errorlevel%"
popd
pause
exit /b %result%
