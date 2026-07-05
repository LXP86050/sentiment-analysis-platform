from django.conf import settings
from django.db import models


class Feedback(models.Model):
    """A single analyzed review — the Postgres analytics layer is built on this.

    Matches the model from the portfolio write-up, with ``confidence`` added for
    the dashboard and ``user`` made optional so the public API accepts anonymous
    submissions.
    """

    SENTIMENT_CHOICES = [
        ("positive", "Positive"),
        ("neutral", "Neutral"),
        ("negative", "Negative"),
    ]

    text = models.TextField()
    sentiment = models.CharField(max_length=20, choices=SENTIMENT_CHOICES, db_index=True)
    confidence = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="feedback",
    )

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        preview = (self.text[:47] + "...") if len(self.text) > 50 else self.text
        return f"[{self.sentiment}] {preview}"
