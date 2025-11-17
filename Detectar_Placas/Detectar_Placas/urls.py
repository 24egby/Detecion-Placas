from django.urls import path
from Detectar.views import detectar_placa

urlpatterns = [
    path('api/detectar-placa/', detectar_placa),
]
