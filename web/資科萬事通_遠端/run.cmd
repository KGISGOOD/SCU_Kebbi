@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if defined PY goto ready
python.exe -c "import sys;sys.exit(sys.version_info[:2] < (3,10))" >nul 2>&1
if not errorlevel 1 set "PY=python.exe"
if defined PY goto ready
py.exe -3 -c "import sys;sys.exit(sys.version_info[:2] < (3,10))" >nul 2>&1
if not errorlevel 1 set "PY=py.exe -3"
if not defined PY goto missing
:ready
if /i "%~1"=="health" goto health
if /i "%~1"=="start" goto startsite
if /i "%~1"=="stop" goto stopsite
if /i "%~1"=="install" goto install
echo 請使用資料夾中的啟動、關閉、測試或安裝指令。
goto error
:health
%PY% -B -X utf8 test_api_8001.py --url http://127.0.0.1:8001
if errorlevel 1 goto error
goto done
:startsite
%PY% -B -X utf8 server.py
if errorlevel 1 goto error
goto finish
:stopsite
%PY% -B -X utf8 server.py --stop
if errorlevel 1 goto error
goto finish
:install
echo 網站及文字問答只需 Python。這個選項會下載 Azure Speech SDK 到本資料夾的獨立環境。
if not exist ".venv\Scripts\python.exe" (
  %PY% -m venv .venv
  if errorlevel 1 goto error
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "02_語音服務\requirements-speech.txt"
if errorlevel 1 goto error
echo 安裝完成。設定 Azure 語音後請重新啟動網站。
goto done
:missing
echo 找不到 Python 3.10 以上版本。請在可使用 Python 的 V6 環境開啟本資料夾，再執行 python server.py。
:error
pause
popd
exit /b 1
:done
pause
:finish
popd
exit /b 0
