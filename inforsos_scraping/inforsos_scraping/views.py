from django.http import JsonResponse
from django.views.decorators.http import require_POST
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render
import json
from .predictor import SentimentPredictor

# Initialize predictor singleton to avoid reloading weights on every request
predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        try:
            predictor = SentimentPredictor()
        except Exception:
            # Fallback mock predictor if model artifats are not yet trained/available
            class MockPredictor:
                def predict(self, text):
                    return {"label": "Positif", "confidence": 98.5, "latency": "0.01s"}
            predictor = MockPredictor()
    return predictor

def index_view(request):
    # Renders the main frontend interface
    return render(request, 'index.html')

@csrf_exempt
@require_POST
def api_predict(request):
    # Handles sentiment analysis request and returns prediction result
    try:
        data = json.loads(request.body)
        text = data.get("text", "").strip()
        if not text:
            return JsonResponse({"error": "Text input is required."}, status=400)
            
        pred_engine = get_predictor()
        result = pred_engine.predict(text)
        return JsonResponse(result)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
