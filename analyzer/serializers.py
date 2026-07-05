from rest_framework import serializers

from .models import Feedback


class AnalyzeRequestSerializer(serializers.Serializer):
    text = serializers.CharField(min_length=1, max_length=10000, trim_whitespace=True)


class FeedbackSerializer(serializers.ModelSerializer):
    class Meta:
        model = Feedback
        fields = ["id", "text", "sentiment", "confidence", "created_at"]
        read_only_fields = fields
