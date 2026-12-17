@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined SCU_API_PYTHON set "SCU_API_PYTHON=%CD%\.venv-local-api\Scripts\python.exe"
if not defined SCU_LOCAL_CONFIG set "SCU_LOCAL_CONFIG=experiments\configs\local_demo_lightning.local.json"
if not defined SCU_API_HOST set "SCU_API_HOST=127.0.0.1"
if not exist "%SCU_API_PYTHON%" (
  echo Missing Python environment. See LOCAL_DEMO.md.
  goto error
)
if not exist "%SCU_LOCAL_CONFIG%" (
  echo Copy local_demo_lightning.json to local_demo_lightning.local.json and set the existing BGE path.
  goto error
)
"%SCU_API_PYTHON%" -B -m baseline_api.local_check --config "%SCU_LOCAL_CONFIG%"
if errorlevel 1 goto error
echo Starting real V6 Cloud API on %SCU_API_HOST%:8001. Wait for QA ready before opening Django.
"%SCU_API_PYTHON%" -B -m baseline_api.server --config "%SCU_LOCAL_CONFIG%" --host "%SCU_API_HOST%" --port 8001
set "SCU_EXIT=%ERRORLEVEL%"
popd
exit /b %SCU_EXIT%
:error
popd
exit /b 1
