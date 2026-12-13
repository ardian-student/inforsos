import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from django.core.cache import cache
from django.test import Client, TestCase

from inforsos_scraping.language import is_supported_language, looks_indonesian
from inforsos_scraping.predictor import SentimentPredictor

try:
    import pandas as pd
except ImportError:
    pd = None


class MockEngine:
    def __init__(self, has_model=True):
        self.has_model = has_model

    def predict(self, text):
        return {"label": "Positif", "confidence": 99.1, "latency": "0.05s"}


class SentimentApiTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.predict_url = "/api/predict/"
        cache.clear()

    def post(self, payload, **kwargs):
        return self.client.post(
            self.predict_url,
            data=json.dumps(payload),
            content_type="application/json",
            **kwargs,
        )

    def test_missing_text_returns_400(self):
        response = self.post({})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json())

    def test_whitespace_text_returns_400(self):
        response = self.post({"text": "   "})
        self.assertEqual(response.status_code, 400)

    def test_malformed_json_returns_400(self):
        response = self.client.post(self.predict_url, data="{not json", content_type="application/json")
        self.assertEqual(response.status_code, 400)

    def test_non_object_json_returns_400(self):
        response = self.client.post(self.predict_url, data=json.dumps([1, 2]), content_type="application/json")
        self.assertEqual(response.status_code, 400)

    def test_non_string_text_returns_400(self):
        response = self.post({"text": 123})
        self.assertEqual(response.status_code, 400)

    def test_too_long_text_returns_400(self):
        response = self.post({"text": "a" * 1001})
        self.assertEqual(response.status_code, 400)

    def test_english_text_returns_400(self):
        response = self.post({"text": "This application is really helpful and easy to use every day."})
        self.assertEqual(response.status_code, 400)

    def test_unsupported_language_field_returns_400(self):
        response = self.post({"text": "Aplikasi ini bagus", "language": "en"})
        self.assertEqual(response.status_code, 400)

    def test_get_method_not_allowed(self):
        response = self.client.get(self.predict_url)
        self.assertEqual(response.status_code, 405)

    @patch("inforsos_scraping.views.get_predictor", return_value=MockEngine(has_model=False))
    def test_missing_model_returns_503(self, _mock):
        response = self.post({"text": "Aplikasi ini sangat membantu"})
        self.assertEqual(response.status_code, 503)

    @patch("inforsos_scraping.views.get_predictor", return_value=MockEngine())
    def test_success_response_structure(self, _mock):
        response = self.post({"text": "Aplikasi ini luar biasa!"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["label"], "Positif")
        self.assertEqual(data["confidence"], 99.1)
        self.assertIn("latency", data)

    @patch("inforsos_scraping.views.RATE_LIMIT_REQUESTS", 1)
    def test_rate_limit_returns_429(self):
        first = self.post({})
        second = self.post({})
        self.assertEqual(first.status_code, 400)
        self.assertEqual(second.status_code, 429)


class LanguageTests(TestCase):
    def test_missing_language_defaults_to_indonesian(self):
        self.assertTrue(is_supported_language(None))

    def test_english_language_code_rejected(self):
        self.assertFalse(is_supported_language("en"))

    def test_short_text_skips_detection(self):
        self.assertTrue(looks_indonesian("mantap"))

    def test_long_english_text_detected(self):
        self.assertFalse(looks_indonesian("This application is really helpful and easy to use every day."))


class PredictorTests(TestCase):
    def test_binary_score_renormalizes_positive_and_negative(self):
        predictor = SentimentPredictor.__new__(SentimentPredictor)
        predictor.positive_index = 0
        predictor.negative_index = 2
        score = predictor._binary_score(torch.tensor([0.7, 0.2, 0.1]))
        self.assertAlmostEqual(score, 0.7 / 0.8, places=5)

    def test_binary_score_ignores_neutral_majority(self):
        predictor = SentimentPredictor.__new__(SentimentPredictor)
        predictor.positive_index = 0
        predictor.negative_index = 2
        score = predictor._binary_score(torch.tensor([0.2, 0.6, 0.2]))
        self.assertAlmostEqual(score, 0.5, places=5)


class PreprocessTests(TestCase):
    def setUp(self):
        if pd is None:
            self.skipTest("pandas tidak terpasang (requirements-train).")

    def test_clean_text_removes_urls_and_symbols(self):
        from preprocess import clean_text

        self.assertEqual(clean_text("Halo https://example.com #seru!"), "halo seru")

    def test_pipeline_drops_duplicates_and_empty_rows(self):
        from preprocess import preprocess_pipeline

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            target = Path(directory) / "clean.csv"
            pd.DataFrame(
                {
                    "content": ["Bagus sekali!", "Bagus sekali!", "   ", "Buruk", None],
                    "score": [5, 5, 5, 1, 1],
                }
            ).to_csv(source, index=False)

            result = preprocess_pipeline(source, target)
            self.assertEqual(len(result), 2)
            self.assertEqual(set(result["label"]), {0, 1})

    def test_pipeline_rejects_single_class(self):
        from preprocess import preprocess_pipeline

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            target = Path(directory) / "clean.csv"
            pd.DataFrame({"content": ["Bagus", "Mantap"], "score": [5, 5]}).to_csv(source, index=False)

            with self.assertRaises(ValueError):
                preprocess_pipeline(source, target)
