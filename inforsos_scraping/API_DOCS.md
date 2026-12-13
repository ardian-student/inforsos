# API Documentation: Web Sistem Prediksi Analisis Sentimen

Aplikasi ini menyediakan REST API berbasis Django untuk melakukan analisis sentimen secara *real-time* pada ulasan pengguna menggunakan pendekatan Deep Learning / Transformer (LLM).

---

## Endpoint: Prediksi Sentimen

* **URL:** `/api/predict/`
* **Method:** `POST`
* **Content-Type:** `application/json`

### Request Body (JSON)
```json
{
  "text": "Aplikasi ini sangat membantu dan mudah digunakan."
}
```

### Response (JSON - Success / 200 OK)
```json
{
  "label": "Positif",
  "confidence": 98.5,
  "latency": "0.150s"
}
```

### Response (JSON - Error / 400 Bad Request)
```json
{
  "error": "Text input is required."
}
```

---

## Konfigurasi & Deployment Production

1. **Prasyarat Server:**
   - Python 3.12+
   - PyTorch & Hugging Face Transformers
   - Web Server (Gunicorn + Nginx)

2. **Menjalankan Server (Gunicorn):**
   ```bash
   gunicorn inforsos_scraping.wsgi:application --bind 0.0.0.0:8000
   ```
