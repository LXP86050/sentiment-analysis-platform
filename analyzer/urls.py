from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("api/analyze", views.AnalyzeView.as_view(), name="analyze"),
    path("api/feedback", views.recent_feedback, name="recent-feedback"),
    path("api/stats", views.stats, name="stats"),
]
