from django.urls import path
from website import views

urlpatterns = [
    path('', views.home, name='home'),
    path('api/chat', views.chat, name='chat'),
    path('api/health', views.health, name='health'),
    path('api/site', views.site, name='site'),
    path('api/speech', views.speech, name='speech'),
    path('api/speech/warm', views.speech_warm, name='speech-warm'),
]
