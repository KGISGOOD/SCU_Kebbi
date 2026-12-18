@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv-django\Scripts\python.exe" (
  echo 請先依 README_DJANGO.md 建立 .venv-django 並安裝網站套件。
  goto error
)
if not defined DJANGO_SECRET_KEY (
  echo 請先在遠端環境設定 DJANGO_SECRET_KEY，不要將金鑰寫入程式。
  goto error
)
if not defined FASTAPI_BASE_URL (
  echo 請先設定 FASTAPI_BASE_URL，指向原本可連線的 FastAPI，不需重啟模型服務。
  goto error
)
set "DJANGO_DEBUG=0"
set "DJANGO_SCRIPT_NAME="
set "DJANGO_HTTPS=0"
set "DJANGO_TRUST_PROXY=0"
set "DJANGO_CSRF_TRUSTED_ORIGINS=https://*.trycloudflare.com"
set "DJANGO_ALLOWED_HOSTS=*"
if not defined DJANGO_ALLOWED_HOSTS (
  echo 請設定 DJANGO_ALLOWED_HOSTS，包含伺服器實際IP，不含 http 或 Port。
  goto error
)
if not defined DJANGO_BIND_HOST set "DJANGO_BIND_HOST=0.0.0.0"
".venv-django\Scripts\python.exe" -B manage.py check
if errorlevel 1 goto error
rem Offline readiness check. The website can still start with browser fallback.
".venv-django\Scripts\python.exe" -B manage.py speech_check
if errorlevel 1 echo Azure Speech 環境檢查失敗，請查看上方診斷。
".venv-django\Scripts\python.exe" -B manage.py collectstatic --noinput
if errorlevel 1 goto error
echo Django 網站啟動於 %DJANGO_BIND_HOST%:2330
echo 請在其他電腦開啟 http://伺服器實際IP:2330/
echo 請保留視窗，Ctrl+C 僅停止網站，不停止 FastAPI 或凱比。
".venv-django\Scripts\waitress-serve.exe" --listen=%DJANGO_BIND_HOST%:2330 --threads=8 scu_site.wsgi:application
set "SCU_EXIT=%ERRORLEVEL%"
popd
exit /b %SCU_EXIT%
:error
popd
exit /b 1
