"""Independent website settings. No model imports, downloads or API calls."""
import os
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from django.core.exceptions import ImproperlyConfigured

BASE_DIR = Path(__file__).resolve().parent.parent


def env_list(name, default=''):
    return [item.strip() for item in os.environ.get(name, default).split(',') if item.strip()]


DEBUG = os.environ.get('DJANGO_DEBUG', '0') == '1'
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', '')
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured('Set DJANGO_SECRET_KEY for production; do not store it in source code.')
    SECRET_KEY = secrets.token_urlsafe(48)  # Development only, replaced on process restart.
ALLOWED_HOSTS = env_list('DJANGO_ALLOWED_HOSTS', 'localhost,127.0.0.1' if DEBUG else '')
if not DEBUG and not ALLOWED_HOSTS:
    raise ImproperlyConfigured('Set DJANGO_ALLOWED_HOSTS for the website IP or domain.')
CSRF_TRUSTED_ORIGINS = env_list('DJANGO_CSRF_TRUSTED_ORIGINS')
FORCE_SCRIPT_NAME = None  # This deployment serves the website at HTTP /.

FASTAPI_BASE_URL = os.environ.get('FASTAPI_BASE_URL', '').rstrip('/')
parsed = urlsplit(FASTAPI_BASE_URL)
if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password
        or parsed.query or parsed.fragment):
    raise ImproperlyConfigured('Set FASTAPI_BASE_URL to the existing HTTP(S) V6 API, without credentials.')
try:
    FASTAPI_TIMEOUT_SECONDS = float(os.environ.get('FASTAPI_TIMEOUT_SECONDS', '55'))
    FASTAPI_HEALTH_TIMEOUT_SECONDS = float(os.environ.get('FASTAPI_HEALTH_TIMEOUT_SECONDS', '5'))
    if not (0 < FASTAPI_TIMEOUT_SECONDS <= 300 and 0 < FASTAPI_HEALTH_TIMEOUT_SECONDS <= 15):
        raise ValueError
except ValueError:
    raise ImproperlyConfigured('Invalid FASTAPI timeout settings.') from None

INSTALLED_APPS = ['website', 'whitenoise.runserver_nostatic', 'django.contrib.staticfiles']
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]
ROOT_URLCONF = 'scu_site.urls'
WSGI_APPLICATION = 'scu_site.wsgi.application'
ASGI_APPLICATION = 'scu_site.asgi.application'
TEMPLATES = [{'BACKEND': 'django.template.backends.django.DjangoTemplates',
              'DIRS': [], 'APP_DIRS': True, 'OPTIONS': {'context_processors': []}}]
# No database, login, admin or conversation history is introduced.
DATABASES = {}
LANGUAGE_CODE = 'zh-hant'
TIME_ZONE = 'Asia/Taipei'
USE_TZ = True
APPEND_SLASH = False
DATA_UPLOAD_MAX_MEMORY_SIZE = 65536
CSRF_FAILURE_VIEW = 'website.views.csrf_failure'
X_FRAME_OPTIONS = 'DENY'
SECURE_CONTENT_TYPE_NOSNIFF = True
CSRF_COOKIE_SECURE = os.environ.get('DJANGO_HTTPS', '0') == '1'
CSRF_COOKIE_SAMESITE = 'Lax'
CSRF_COOKIE_PATH = '/'
SECURE_PROXY_SSL_HEADER = (('HTTP_X_FORWARDED_PROTO', 'https')
                           if os.environ.get('DJANGO_TRUST_PROXY', '0') == '1' else None)
# Existing React and 3D URLs are rooted at /. Serve only public static assets.
STATIC_URL = '/'
WHITENOISE_STATIC_PREFIX = '/'
MEDIA_URL = '/uploads/'  # Distinct from static URLs; no upload endpoint is provided.
STATIC_ROOT = BASE_DIR / 'static_collected'
STATICFILES_DIRS = [BASE_DIR / '01_網站前端' / 'web']
STORAGES = {'default': {'BACKEND': 'django.core.files.storage.FileSystemStorage'},
            'staticfiles': {'BACKEND': 'django.contrib.staticfiles.storage.StaticFilesStorage'}}
WHITENOISE_AUTOREFRESH = DEBUG
WHITENOISE_USE_FINDERS = DEBUG
WHITENOISE_MAX_AGE = 0  # Existing bundles do not have content-hashed names.
WHITENOISE_MIMETYPES = {'.glb': 'model/gltf-binary', '.md': 'text/plain; charset=utf-8'}

# Bounded request-ID replay protection, not a Semantic Cache or dialogue history.
# Use a single website process with threads (Waitress); entries expire in 5 min.
CACHES = {'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
                      'LOCATION': 'website-request-ids', 'TIMEOUT': 300,
                      'OPTIONS': {'MAX_ENTRIES': 256}}}
