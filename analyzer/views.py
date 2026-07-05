"""API + dashboard views.

- ``POST /api/analyze``   -> classify text, persist a Feedback row, return JSON
- ``GET  /api/feedback``  -> recent analyzed feedback
- ``GET  /api/stats``     -> aggregate counts by sentiment (analytics layer)
- ``GET  /``              -> HTML dashboard rendered from those aggregates
"""
from __future__ import annotations

from django.db.models import Avg, Count
from django.shortcuts import render
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework.views import APIView

from ml.predict import ModelNotTrained, model_info, predict

from .models import Feedback
from .serializers import AnalyzeRequestSerializer, FeedbackSerializer


def _stats() -> dict:
    by_sentiment = {
        row["sentiment"]: row["n"]
        for row in Feedback.objects.values("sentiment").annotate(n=Count("id"))
    }
    total = sum(by_sentiment.values())
    avg_conf = Feedback.objects.aggregate(avg=Avg("confidence"))["avg"]
    return {
        "total": total,
        "positive": by_sentiment.get("positive", 0),
        "neutral": by_sentiment.get("neutral", 0),
        "negative": by_sentiment.get("negative", 0),
        "avg_confidence": round(avg_conf, 3) if avg_conf is not None else None,
    }


class AnalyzeView(APIView):
    """Classify a piece of text and store the result."""

    def post(self, request):
        serializer = AnalyzeRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        text = serializer.validated_data["text"]

        try:
            result = predict(text)
        except ModelNotTrained as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)

        feedback = Feedback.objects.create(
            text=text,
            sentiment=result["sentiment"],
            confidence=result["confidence"],
            user=request.user if request.user.is_authenticated else None,
        )
        return Response(
            {
                "id": feedback.id,
                "sentiment": feedback.sentiment,
                "confidence": feedback.confidence,
            },
            status=status.HTTP_201_CREATED,
        )


@api_view(["GET"])
def recent_feedback(request):
    qs = Feedback.objects.all()[:50]
    return Response(FeedbackSerializer(qs, many=True).data)


@api_view(["GET"])
def stats(request):
    payload = _stats()
    try:
        payload["model"] = model_info()
    except ModelNotTrained:
        payload["model"] = None
    return Response(payload)


def dashboard(request):
    context = {
        "stats": _stats(),
        "recent": Feedback.objects.all()[:15],
    }
    try:
        context["model"] = model_info()
    except ModelNotTrained:
        context["model"] = None
    return render(request, "analyzer/dashboard.html", context)
