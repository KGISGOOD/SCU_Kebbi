@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv-django\Scripts\python.exe" (
  echo Missing .venv-django. See LOCAL_DEMO.md in the repository root.
  goto error
)
if not defined DJANGO_SECRET_KEY (
  echo Set DJANGO_SECRET_KEY in this terminal; never commit it.
  goto error
)
set "FASTAPI_BASE_URL=http://127.0.0.1:8001"
set "DJANGO_DEBUG=0"
set "DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost"
set "DJANGO_SCRIPT_NAME="
set "DJANGO_HTTPS=0"
set "DJANGO_TRUST_PROXY=0"
set "DJANGO_CSRF_TRUSTED_ORIGINS="
".venv-django\Scripts\python.exe" -B manage.py check
if errorlevel 1 goto error
rem Offline check only. Fail explicitly rather than unknowingly demonstrate browser fallback.
".venv-django\Scripts\python.exe" -B manage.py speech_check --require-azure
if errorlevel 1 goto error
".venv-django\Scripts\python.exe" -B manage.py collectstatic --noinput
if errorlevel 1 goto error
echo Open http://127.0.0.1:2330/ . FastAPI must already be ready on 8001.
".venv-django\Scripts\waitress-serve.exe" --listen=127.0.0.1:2330 --threads=8 scu_site.wsgi:application
set "SCU_EXIT=%ERRORLEVEL%"
popd
exit /b %SCU_EXIT%
:error
popd
exit /b 1
