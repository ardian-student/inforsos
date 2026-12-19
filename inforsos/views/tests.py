import json
from pathlib import Path
from unittest.mock import patch

import torch
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase

from views import batch
from views.language import is_supported_language, looks_indonesian
from views.predictor import SentimentPredictor


class MockEngine:
    def __init__(self, has_model=True):
        self.has_model = has_model

    def predict(self, text):
        is_negative = "buruk" in text.lower()
        confidence = 88.0 if is_negative else 92.5
        return {
            "label": "Negatif" if is_negative else "Positif",
            "confidence": confidence,
            "latency": "0.05s",
            "probabilities": {
                "Positif": 100 - confidence if is_negative else confidence,
                "Negatif": confidence if is_negative else 100 - confidence,
            },
        }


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

    @patch("views.views.get_predictor", return_value=MockEngine(has_model=False))
    def test_missing_model_returns_503(self, _mock):
        response = self.post({"text": "Aplikasi ini sangat membantu"})
        self.assertEqual(response.status_code, 503)

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_success_response_structure(self, _mock):
        response = self.post({"text": "Aplikasi ini luar biasa!"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["label"], "Positif")
        self.assertEqual(data["confidence"], 92.5)
        self.assertIn("latency", data)
        self.assertEqual(data["probabilities"], {"Positif": 92.5, "Negatif": 7.5})

    @patch("views.views.RATE_LIMIT_REQUESTS", 1)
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

    def test_format_result_probabilities_sum_to_100(self):
        predictor = SentimentPredictor.__new__(SentimentPredictor)
        result = predictor._format_result(0.824, 0.12)

        self.assertEqual(result["label"], "Positif")
        self.assertEqual(result["confidence"], 82.4)
        self.assertEqual(result["probabilities"], {"Positif": 82.4, "Negatif": 17.6})
        self.assertAlmostEqual(sum(result["probabilities"].values()), 100, places=5)
        self.assertEqual(result["latency"], "0.120s")

    def test_format_result_uses_negative_confidence(self):
        predictor = SentimentPredictor.__new__(SentimentPredictor)
        result = predictor._format_result(0.2, 0.05)

        self.assertEqual(result["label"], "Negatif")
        self.assertEqual(result["confidence"], 80.0)
        self.assertEqual(result["probabilities"], {"Positif": 20.0, "Negatif": 80.0})


class BatchApiTests(TestCase):
    url = "/api/batch/"

    def setUp(self):
        cache.clear()

    def upload(self, content, name="ulasan.csv", content_type="text/csv"):
        data = content.encode("utf-8") if isinstance(content, str) else content
        return SimpleUploadedFile(name, data, content_type=content_type)

    def post_file(self, content, name="ulasan.csv"):
        return self.client.post(self.url, {"file": self.upload(content, name=name)})

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_success_summary_and_rows(self, _mock):
        content = (
            "ulasan,rating\n"
            "Aplikasi ini sangat membantu,5\n"
            "Aplikasi ini buruk dan lambat,1\n"
        )
        response = self.post_file(content)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["columns"], ["ulasan", "rating"])
        self.assertEqual(data["text_column"], "ulasan")
        self.assertEqual(data["summary"]["total"], 2)
        self.assertEqual(data["summary"]["positif"], 1)
        self.assertEqual(data["summary"]["negatif"], 1)
        self.assertEqual(data["summary"]["gagal"], 0)
        self.assertEqual(len(data["rows"]), 2)
        self.assertEqual(data["rows"][0]["label"], "Positif")
        self.assertEqual(data["rows"][0]["fields"]["rating"], "5")
        self.assertTrue(data["words"]["Positif"])
        self.assertTrue(data["words"]["Negatif"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_missing_file_returns_400(self, _mock):
        response = self.client.post(self.url, {})
        self.assertEqual(response.status_code, 400)
        self.assertIn("CSV", response.json()["error"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_xlsx_file_returns_400(self, _mock):
        response = self.post_file(b"PK\x03\x04bukan csv", name="ulasan.xlsx")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Hanya file CSV", response.json()["error"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_missing_text_column_returns_400(self, _mock):
        response = self.post_file("komentar\nAplikasi ini sangat membantu\n")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Kolom teks", response.json()["error"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_empty_file_returns_400(self, _mock):
        response = self.post_file(b"")
        self.assertEqual(response.status_code, 400)

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_header_only_file_returns_400(self, _mock):
        response = self.post_file("text\n")
        self.assertEqual(response.status_code, 400)
        self.assertIn("tidak memuat baris", response.json()["error"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    @patch("views.batch.MAX_BATCH_ROWS", 2)
    def test_too_many_rows_returns_400(self, _mock):
        content = "text\nAplikasi ini sangat membantu\nAplikasi ini buruk dan lambat\nAplikasi ini biasa saja\n"
        response = self.post_file(content)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Maksimal 2 baris", response.json()["error"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_blank_rows_are_reported(self, _mock):
        content = "text\nAplikasi ini sangat membantu\n   \n"
        response = self.post_file(content)
        data = response.json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["summary"]["total"], 2)
        self.assertEqual(data["summary"]["kosong"], 1)
        self.assertEqual(data["summary"]["gagal"], 1)
        self.assertEqual(data["rows"][1]["error"], "Teks ulasan kosong.")

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_duplicate_rows_reuse_prediction(self, _mock):
        content = "text\nAplikasi ini sangat membantu\nAplikasi ini sangat membantu\n"
        response = self.post_file(content)
        data = response.json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["summary"]["duplikat"], 1)
        self.assertEqual(data["summary"]["positif"], 2)
        self.assertEqual(data["rows"][1]["label"], data["rows"][0]["label"])

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_non_indonesian_row_is_marked_failed(self, _mock):
        content = (
            "text\n"
            "Aplikasi ini sangat membantu\n"
            "This application is really helpful and easy to use every day.\n"
        )
        response = self.post_file(content)
        data = response.json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["summary"]["gagal"], 1)
        self.assertIn("bukan Bahasa Indonesia", data["rows"][1]["error"])

    @patch("views.views.get_predictor", return_value=MockEngine(has_model=False))
    def test_missing_model_returns_503(self, _mock):
        response = self.post_file("text\nAplikasi ini sangat membantu\n")
        self.assertEqual(response.status_code, 503)

    @patch("views.views.RATE_LIMIT_REQUESTS", 1)
    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_rate_limit_returns_429(self, _mock):
        first = self.client.post(self.url, {})
        second = self.client.post(self.url, {})
        self.assertEqual(first.status_code, 400)
        self.assertEqual(second.status_code, 429)

    @patch("views.views.get_predictor", return_value=MockEngine())
    def test_get_method_not_allowed(self, _mock):
        self.assertEqual(self.client.get(self.url).status_code, 405)


class WordCloudApiTests(TestCase):
    url = "/api/wordcloud/"

    def setUp(self):
        cache.clear()

    def post_json(self, payload):
        return self.client.post(
            self.url,
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_renders_png_image(self):
        response = self.post_json(
            {
                "label": "Positif",
                "words": [
                    {"word": "membantu", "count": 4},
                    {"word": "mudah", "count": 3},
                    {"word": "cepat", "count": 2},
                ],
            }
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/png")
        self.assertTrue(response.content.startswith(b"\x89PNG"))

    def test_unknown_label_returns_400(self):
        response = self.post_json(
            {"label": "Netral", "words": [{"word": "membantu", "count": 2}]}
        )
        self.assertEqual(response.status_code, 400)

    def test_too_few_words_returns_400(self):
        response = self.post_json(
            {
                "label": "Positif",
                "words": [{"word": "membantu", "count": 2}],
            }
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Minimal 3 kata", response.json()["error"])

    def test_malformed_json_returns_400(self):
        response = self.client.post(self.url, data="{bukan json", content_type="application/json")
        self.assertEqual(response.status_code, 400)

    def test_get_method_not_allowed(self):
        self.assertEqual(self.client.get(self.url).status_code, 405)


class BatchModuleTests(TestCase):
    def test_collect_words_filters_stopwords_and_splits_labels(self):
        rows = [
            {"label": "Positif", "text": "Aplikasi ini sangat mudah dan cepat"},
            {"label": "Negatif", "text": "Aplikasi ini sangat lambat dan sering error"},
        ]
        words = batch.collect_words(rows)

        positive_words = [item["word"] for item in words["Positif"]]
        negative_words = [item["word"] for item in words["Negatif"]]
        self.assertEqual(positive_words[0], "aplikasi")
        self.assertNotIn("dan", positive_words)
        self.assertNotIn("ini", positive_words)
        self.assertIn("lambat", negative_words)
        self.assertIn("error", negative_words)

    def test_parse_csv_accepts_supported_text_columns(self):
        for column in ("text", "ulasan", "review"):
            _, records, text_column = batch.parse_csv(
                "data.csv", f"{column}\nAplikasi ini membantu\n".encode("utf-8")
            )
            self.assertEqual(text_column, column)
            self.assertEqual(records[0][column], "Aplikasi ini membantu")

    def test_sample_csv_is_valid_and_has_enough_rows(self):
        path = Path(__file__).resolve().parent.parent / "sample_reviews.csv"
        columns, records, text_column = batch.parse_csv(path.name, path.read_bytes())

        self.assertEqual(text_column, "ulasan")
        self.assertIn("ulasan", columns)
        self.assertGreaterEqual(len(records), 30)
        self.assertLessEqual(len(records), 50)
