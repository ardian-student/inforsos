import io
import random
from pathlib import Path

MAX_WORDS = 100
MAX_WORD_LENGTH = 40
MIN_DISTINCT_WORDS = 3
LABEL_COLORS = {
    "Positif": ("#86EFAC", "#4ADE80", "#22C55E", "#A7F3D0"),
    "Negatif": ("#FCA5A5", "#F87171", "#EF4444", "#FECACA"),
}


# Error validasi khusus untuk pembuatan WordCloud.
class WordCloudError(ValueError):
    pass


# Mencari path font bawaan matplotlib untuk dipakai menggambar WordCloud.
def _font_path():
    try:
        from matplotlib import get_data_path

        path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        return str(path) if path.exists() else None
    except Exception:
        return None


# Memvalidasi kata dan label, lalu merender WordCloud menjadi bytes gambar PNG.
def render_wordcloud(label, words):
    if label not in LABEL_COLORS:
        raise WordCloudError('Label harus "Positif" atau "Negatif".')
    if not isinstance(words, list):
        raise WordCloudError("Field words harus berupa daftar kata.")

    frequencies = {}
    for item in words[:MAX_WORDS]:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", "")).strip()[:MAX_WORD_LENGTH]
        try:
            count = int(item.get("count", 0))
        except (TypeError, ValueError):
            continue
        if word and count > 0:
            frequencies[word] = count

    if len(frequencies) < MIN_DISTINCT_WORDS:
        raise WordCloudError(f"Minimal {MIN_DISTINCT_WORDS} kata berbeda untuk membuat WordCloud.")

    palette = LABEL_COLORS[label]
    rng = random.Random(42)
    from wordcloud import WordCloud

    cloud = WordCloud(
        width=800,
        height=450,
        background_color="#101828",
        max_words=MAX_WORDS,
        prefer_horizontal=0.9,
        random_state=42,
        font_path=_font_path(),
        color_func=lambda *args, **kwargs: rng.choice(palette),
    )
    cloud.generate_from_frequencies(frequencies)

    buffer = io.BytesIO()
    cloud.to_image().save(buffer, format="PNG")
    return buffer.getvalue()
