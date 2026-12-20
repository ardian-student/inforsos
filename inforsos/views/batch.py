import csv
import io
import re
from collections import Counter

from .language import looks_indonesian
from .predictor import MAX_CHARS

MAX_BATCH_ROWS = 500
MAX_BATCH_BYTES = 2 * 1024 * 1024
MAX_WORDS = 40
TEXT_COLUMNS = ("text", "ulasan", "review")
WORD_PATTERN = re.compile(r"[a-z]{3,}")

INDONESIAN_STOPWORDS = frozenset(
    """
    ada adalah agar akan aku atau anda antara apa apabila atas bagaimana banyak
    bahwa baik bahkan baru begitu beberapa belum benar bila bisa boleh bukan
    buat cukup dalam dan dapat dari dengan di dia dimana ingin ini itu jadi
    jika juga kalau kami kamu kan karena ke kepada ketika kita lagi lain lalu
    lebih kepada melalui membuat memang mereka masih mau maupun mengenai menjadi
    oleh pada paling para punya saat saja sama sampai sangat saya sebagai
    seorang setelah sebelum serta sesudah sudah supaya tak tanpa telah tentang
    tetapi tidak untuk yang yaitu yakni
    gak ga nggak enggak gitu gini bgt banget aja saja sih deh nih kok lah pun
    tdk sdh udah blm belum yg dgn utk krn jg spt dll dsb
    """.split()
)


# Error validasi khusus untuk pemrosesan file batch.
class BatchError(ValueError):
    pass


# Memvalidasi dan membaca file CSV, lalu mengembalikan kolom, baris data, dan kolom teks.
def parse_csv(filename: str, content: bytes):
    name = (filename or "").lower()
    if not name.endswith(".csv"):
        raise BatchError("Hanya file CSV yang didukung. File .xlsx atau format lain ditolak.")
    if not content:
        raise BatchError("File CSV kosong.")
    if len(content) > MAX_BATCH_BYTES:
        limit_mb = MAX_BATCH_BYTES // (1024 * 1024)
        raise BatchError(f"Ukuran file melebihi batas {limit_mb} MB.")

    try:
        raw_text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BatchError("File CSV harus berencoding UTF-8.") from exc

    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        raise BatchError("File CSV tidak memiliki baris judul kolom.")

    columns = [str(name).strip() for name in reader.fieldnames]
    header_lookup = {column.lower(): column for column in columns}
    text_column = next(
        (header_lookup[option] for option in TEXT_COLUMNS if option in header_lookup),
        None,
    )
    if text_column is None:
        joined = ", ".join(TEXT_COLUMNS)
        raise BatchError(f"Kolom teks tidak ditemukan. Gunakan salah satu kolom: {joined}.")

    raw_columns = list(reader.fieldnames)
    records = []
    for row in reader:
        if len(records) >= MAX_BATCH_ROWS:
            raise BatchError(f"Maksimal {MAX_BATCH_ROWS} baris per unggahan.")
        records.append(
            {
                str(column).strip(): (row.get(column) or "").strip()
                for column in raw_columns
            }
        )

    if not records:
        raise BatchError("File CSV tidak memuat baris ulasan.")

    return columns, records, text_column


# Menganalisis seluruh baris CSV: validasi teks, prediksi sentimen, dan rekap ringkasan.
def analyze_records(columns, records, text_column, predictor):
    seen = {}
    rows = []
    summary = {
        "total": len(records),
        "positif": 0,
        "negatif": 0,
        "gagal": 0,
        "kosong": 0,
        "duplikat": 0,
    }

    for number, record in enumerate(records, start=1):
        text = record.get(text_column, "")
        result = {
            "row": number,
            "fields": record,
            "text": text,
            "label": None,
            "confidence": None,
            "prob_positif": None,
            "prob_negatif": None,
            "error": None,
        }
        duplicate_key = text.casefold()

        if not text:
            summary["kosong"] += 1
            summary["gagal"] += 1
            result["error"] = "Teks ulasan kosong."
        elif duplicate_key in seen:
            result.update(seen[duplicate_key])
            summary["duplikat"] += 1
        elif len(text) > MAX_CHARS:
            summary["gagal"] += 1
            result["error"] = f"Teks melebihi {MAX_CHARS} karakter."
        elif not looks_indonesian(text):
            summary["gagal"] += 1
            result["error"] = "Teks terdeteksi bukan Bahasa Indonesia."
        else:
            prediction = predictor.predict(text)
            probabilities = prediction.get("probabilities") or {}
            result.update(
                {
                    "label": prediction["label"],
                    "confidence": prediction["confidence"],
                    "prob_positif": probabilities.get("Positif"),
                    "prob_negatif": probabilities.get("Negatif"),
                }
            )
            seen[duplicate_key] = {
                "label": result["label"],
                "confidence": result["confidence"],
                "prob_positif": result["prob_positif"],
                "prob_negatif": result["prob_negatif"],
            }

        if result["label"] == "Positif":
            summary["positif"] += 1
        elif result["label"] == "Negatif":
            summary["negatif"] += 1

        rows.append(result)

    return {
        "columns": columns,
        "text_column": text_column,
        "summary": summary,
        "rows": rows,
        "words": collect_words(rows),
    }


# Mengumpulkan frekuensi kata per label dengan membuang stopword Indonesia.
def collect_words(rows):
    buckets = {"Positif": Counter(), "Negatif": Counter()}
    for row in rows:
        counter = buckets.get(row["label"])
        if counter is None:
            continue
        for word in WORD_PATTERN.findall(row["text"].lower()):
            if word not in INDONESIAN_STOPWORDS:
                counter[word] += 1

    return {
        label: [{"word": word, "count": count} for word, count in counter.most_common(MAX_WORDS)]
        for label, counter in buckets.items()
    }
