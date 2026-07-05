"""Smoke tests for the API and model wiring.

Run with:  python manage.py test
The tests train a tiny in-memory pipeline so they do not depend on a prebuilt
model artifact.
"""
from unittest import mock

from django.test import TestCase
from django.urls import reverse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from analyzer.models import Feedback


def _tiny_bundle():
    texts = (
        ["love it great amazing perfect"] * 10
        + ["awful terrible broken hate"] * 10
        + ["okay fine average neutral"] * 10
    )
    labels = ["positive"] * 10 + ["negative"] * 10 + ["neutral"] * 10
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", MultinomialNB())])
    pipe.fit(texts, labels)
    return {"pipeline": pipe, "model_name": "TestNB", "accuracy": 1.0, "classes": list(pipe.classes_)}


class AnalyzeApiTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Patch the lazy loader so predict() uses the tiny in-memory pipeline.
        cls._patch = mock.patch("ml.predict._load", return_value=_tiny_bundle())
        cls._patch.start()

    @classmethod
    def tearDownClass(cls):
        cls._patch.stop()
        super().tearDownClass()

    def test_analyze_creates_feedback(self):
        res = self.client.post(
            reverse("analyze"),
            data={"text": "I absolutely love it, amazing and perfect"},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 201)
        body = res.json()
        self.assertEqual(body["sentiment"], "positive")
        self.assertEqual(Feedback.objects.count(), 1)

    def test_analyze_rejects_empty(self):
        res = self.client.post(
            reverse("analyze"), data={"text": ""}, content_type="application/json"
        )
        self.assertEqual(res.status_code, 400)

    def test_stats_endpoint(self):
        Feedback.objects.create(text="great", sentiment="positive", confidence=0.9)
        Feedback.objects.create(text="bad", sentiment="negative", confidence=0.8)
        res = self.client.get(reverse("stats"))
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["total"], 2)
        self.assertEqual(body["positive"], 1)
        self.assertEqual(body["negative"], 1)

    def test_dashboard_renders(self):
        res = self.client.get(reverse("dashboard"))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Sentiment Analysis Platform")
