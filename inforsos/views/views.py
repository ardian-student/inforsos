import json
import logging
import threading

from django.core.cache import cache
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .batch import (
    MAX_BATCH_BYTES,
    MAX_BATCH_ROWS,
    BatchError,
    analyze_records,
    parse_csv,
)
from .language import is_supported_language, looks_indonesian
from .predictor import MAX_CHARS, ModelNotReadyError, SentimentPredictor
from .wordcloud import WordCloudError, render_wordcloud

logger = logging.getLogger(__name__)

RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_WINDOW = 60

_predictor = None
_predictor_lock = threading.Lock()


# Fungsi untuk mengambil instance model prediksi (singleton pattern) agar model hanya dimuat sekali ke memori
def get_predictor():
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = SentimentPredictor()
    return _predictor


# Fungsi helper untuk mendeteksi IP address atau identitas klien pengakses API
def _client_key(request) -> str:
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR", "unknown")


# Fungsi untuk membatasi jumlah permintaan (rate limiting) guna mencegah spam request ke server
def _is_rate_limited(request) -> bool:
    key = f"predict-rate:{_client_key(request)}"
    if cache.add(key, 1, timeout=RATE_LIMIT_WINDOW):
        return False
    try:
        current = cache.incr(key)
    except ValueError:
        cache.set(key, 1, timeout=RATE_LIMIT_WINDOW)
        return False
    return current > RATE_LIMIT_REQUESTS


# Method/View utama untuk merender halaman antarmuka web (UI) utama
def index_view(request):
    return render(
        request,
        "index.html",
        {
            "model_ready": get_predictor().has_model,
            "max_chars": MAX_CHARS,
            "max_batch_rows": MAX_BATCH_ROWS,
            "max_batch_mb": MAX_BATCH_BYTES // (1024 * 1024),
        },
    )


# Method/API Endpoint utama yang dipanggil saat pengguna mengirim ulasan untuk dianalisis sentimennya
@csrf_exempt
@require_POST
def api_predict(request):
    # Stateless JSON endpoint with no session or cookie authentication, so CSRF does not apply.
    if _is_rate_limited(request):
        return JsonResponse({"error": "Terlalu banyak permintaan. Coba lagi sebentar."}, status=429)

    try:
        data = json.loads(request.body or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Body harus berupa JSON yang valid."}, status=400)

    if not isinstance(data, dict):
        return JsonResponse({"error": "Body JSON harus berupa objek."}, status=400)

    text = data.get("text", "")
    if not isinstance(text, str):
        return JsonResponse({"error": "Field text harus berupa string."}, status=400)

    text = text.strip()
    if not text:
        return JsonResponse({"error": "Teks ulasan wajib diisi."}, status=400)

    if len(text) > MAX_CHARS:
        return JsonResponse(
            {"error": f"Teks maksimal {MAX_CHARS} karakter."},
            status=400,
        )

    if not is_supported_language(data.get("language")):
        return JsonResponse({"error": "Saat ini hanya Bahasa Indonesia yang didukung."}, status=400)

    if not looks_indonesian(text):
        return JsonResponse({"error": "Teks terdeteksi bukan Bahasa Indonesia."}, status=400)

    predictor = get_predictor()
    if not predictor.has_model:
        return JsonResponse(
            {"error": "Model sentimen belum tersedia. Letakkan artefak model di results/final_model/."},
            status=503,
        )

    try:
        return JsonResponse(predictor.predict(text))
    except ModelNotReadyError:
        return JsonResponse({"error": "Model sentimen belum tersedia."}, status=503)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("Prediction failed")
        return JsonResponse({"error": "Terjadi kesalahan saat memproses prediksi."}, status=500)


# Endpoint untuk memproses satu file CSV berisi banyak ulasan sekaligus
@csrf_exempt
@require_POST
def api_batch(request):
    if _is_rate_limited(request):
        return JsonResponse({"error": "Terlalu banyak permintaan. Coba lagi sebentar."}, status=429)

    predictor = get_predictor()
    if not predictor.has_model:
        return JsonResponse(
            {"error": "Model sentimen belum tersedia. Letakkan artefak model di results/final_model/."},
            status=503,
        )

    upload = request.FILES.get("file")
    if upload is None:
        return JsonResponse({"error": "File CSV wajib diunggah."}, status=400)

    try:
        columns, records, text_column = parse_csv(upload.name, upload.read())
        result = analyze_records(columns, records, text_column, predictor)
    except BatchError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except ModelNotReadyError:
        return JsonResponse({"error": "Model sentimen belum tersedia."}, status=503)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("Batch prediction failed")
        return JsonResponse({"error": "Terjadi kesalahan saat memproses file."}, status=500)

    return JsonResponse(result)


# Endpoint untuk merender WordCloud dari frekuensi kata hasil batch prediction
@csrf_exempt
@require_POST
def api_wordcloud(request):
    if _is_rate_limited(request):
        return JsonResponse({"error": "Terlalu banyak permintaan. Coba lagi sebentar."}, status=429)

    try:
        data = json.loads(request.body or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Body harus berupa JSON yang valid."}, status=400)

    if not isinstance(data, dict):
        return JsonResponse({"error": "Body JSON harus berupa objek."}, status=400)

    try:
        image = render_wordcloud(data.get("label"), data.get("words"))
    except WordCloudError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("WordCloud rendering failed")
        return JsonResponse({"error": "Terjadi kesalahan saat membuat WordCloud."}, status=500)

    response = HttpResponse(image, content_type="image/png")
    response["Cache-Control"] = "no-store"
    return response
