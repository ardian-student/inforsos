from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

MIN_DETECTION_LENGTH = 20


# Menormalkan nilai language: kosong dianggap "id", selain itu di-trim dan lowercase.
def normalize_language(value) -> str:
    if value is None:
        return "id"
    return str(value).strip().lower()


# Mengecek apakah kode bahasa termasuk yang didukung (id, ind, id-id).
def is_supported_language(value) -> bool:
    return normalize_language(value) in {"id", "ind", "id-id"}


# Mendeteksi apakah teks berbahasa Indonesia; teks pendek dianggap valid.
def looks_indonesian(text: str) -> bool:
    """Short or ambiguous reviews are accepted to avoid false rejections."""
    if len((text or "").strip()) < MIN_DETECTION_LENGTH:
        return True
    try:
        return detect(text) == "id"
    except LangDetectException:
        return True
