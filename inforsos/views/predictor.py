import logging
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BASE_DIR / "results" / "final_model"
MAX_CHARS = 1000


# Error yang dilempar saat model sentimen belum tersedia atau gagal dimuat.
class ModelNotReadyError(RuntimeError):
    pass


# Kelas predictor aktif yang memuat IndoBERT dan menangani prediksi sentimen biner.
class SentimentPredictor:
    """Kelas utama untuk memuat model Transformer dan memproses prediksi sentimen biner."""

    # Method inisialisasi: Mengatur konfigurasi perangkat (CPU/GPU), direktori model, dan memanggil proses _load()
    def __init__(self, model_path=None, max_chars: int = MAX_CHARS):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_DIR
        self.max_chars = max_chars
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.has_model = False
        self.positive_index = None
        self.negative_index = None
        self._load()

    # Method internal untuk memuat Tokenizer dan Model Fine-Tuned (IndoBERT) dari direktori penyimpanan lokal
    def _load(self):
        if not self.model_path.is_dir():
            logger.warning("Model directory not found: %s", self.model_path)
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_path), use_kernels=False
            )
            self.model.to(self.device)
            self.model.eval()
            self._resolve_label_indices()
            self.has_model = True
            logger.info("Sentiment model loaded from %s on %s", self.model_path, self.device)
        except Exception:
            logger.exception("Failed to load sentiment model from %s", self.model_path)
            self.tokenizer = None
            self.model = None

    # Method untuk mencocokkan indeks label kelas model (memetakan label Positif dan Negatif)
    def _resolve_label_indices(self):
        id2label = getattr(self.model.config, "id2label", None) or {}
        for index, label in id2label.items():
            normalized = str(label).lower()
            if self.positive_index is None and "pos" in normalized:
                self.positive_index = int(index)
            if self.negative_index is None and "neg" in normalized:
                self.negative_index = int(index)

        if self.positive_index is None or self.negative_index is None:
            raise ValueError(f"Model labels must contain positive and negative classes, got {id2label}")

    # Method untuk menghitung skor probabilitas biner antara sentimen positif dan negatif
    def _binary_score(self, probabilities):
        positive = float(probabilities[self.positive_index].item())
        negative = float(probabilities[self.negative_index].item())
        total = positive + negative
        if total <= 0:
            return 0.5
        return positive / total

    # Method untuk menyusun hasil akhir: label, confidence, dan probabilitas kedua kelas
    def _format_result(self, positive_score: float, elapsed: float) -> dict:
        positive_percent = round(positive_score * 100, 2)
        negative_percent = round(100 - positive_percent, 2)
        is_positive = positive_percent >= 50

        return {
            "label": "Positif" if is_positive else "Negatif",
            "confidence": positive_percent if is_positive else negative_percent,
            "latency": f"{elapsed:.3f}s",
            "probabilities": {
                "Positif": positive_percent,
                "Negatif": negative_percent,
            },
        }

    # Method utama yang menjalankan inferensi: Tokenisasi teks ulasan -> Evaluasi Model Transformer -> Mengembalikan Hasil & Confidence Score
    def predict(self, text: str):
        if not self.has_model:
            raise ModelNotReadyError("Model sentimen belum tersedia.")

        start_time = time.time()
        cleaned = (text or "").strip()[: self.max_chars]
        if not cleaned:
            raise ValueError("Teks ulasan tidak boleh kosong.")

        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=1)[0]

        positive_score = self._binary_score(probabilities)
        return self._format_result(positive_score, time.time() - start_time)
