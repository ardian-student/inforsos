import json
from django.test import TestCase, Client
from unittest.mock import patch

class SentimentApiTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.predict_url = '/api/predict/'

    def test_predict_endpoint_missing_text(self):
        # Ensures API returns 400 when text payload is missing
        response = self.client.post(
            self.predict_url,
            data=json.dumps({}),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.content)
        self.assertIn("error", data)

    @patch('inforsos_scraping.views.get_predictor')
    def test_predict_endpoint_success(self, mock_get_predictor):
        # Mocks predictor engine to verify successful prediction response structure
        class MockEngine:
            def predict(self, text):
                return {"label": "Positif", "confidence": 99.1, "latency": "0.05s"}
                
        mock_get_predictor.return_value = MockEngine()
        
        response = self.client.post(
            self.predict_url,
            data=json.dumps({"text": "Aplikasi ini luar biasa!"}),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.content)
        self.assertEqual(data["label"], "Positif")
        self.assertEqual(data["confidence"], 99.1)
        self.assertIn("latency", data)
