"""Clean and validate scraped Play Store reviews."""

import argparse
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "raw_reviews.csv"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed_reviews.csv"


# Method untuk membersihkan teks ulasan (menghapus URL, mention, simbol, dan mengubah teks menjadi huruf kecil)
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[@#]", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


# Method untuk menyeimbangkan jumlah dataset kelas positif dan negatif secara proporsional
def balance_dataset(df: pd.DataFrame, target_count: int = 2000) -> pd.DataFrame:
    negative = df[df["label"] == 0]
    positive = df[df["label"] == 1]
    for name, group in (("negatif", negative), ("positif", positive)):
        if len(group) < target_count:
            print(f"Peringatan: hanya ada {len(group)} ulasan {name}, target {target_count}.")
    positive = positive.sample(n=min(target_count, len(positive)), random_state=42)
    negative = negative.sample(n=min(target_count, len(negative)), random_state=42)
    return pd.concat([negative, positive]).sample(frac=1, random_state=42).reset_index(drop=True)


# Method pipeline utama untuk menjalankan pembersihan, filtering ulasan (bintang 1 & 5), dan penyimpanan dataset
def preprocess_pipeline(input_csv, output_csv, balance: bool = False, target_count: int = 2000):
    df = pd.read_csv(input_csv)
    review_column = "content" if "content" in df.columns else "review"
    if review_column not in df.columns or "score" not in df.columns:
        raise ValueError("CSV harus punya kolom score dan content (atau review).")

    df = df[df["score"].isin([1, 5])].copy()
    df["cleaned_text"] = df[review_column].apply(clean_text)
    df = df[df["cleaned_text"].str.len() > 0]
    df = df.drop_duplicates(subset="cleaned_text").reset_index(drop=True)
    df["label"] = df["score"].apply(lambda score: 1 if score == 5 else 0)

    counts = df["label"].value_counts()
    print(f"Ulasan negatif: {int(counts.get(0, 0))}, positif: {int(counts.get(1, 0))}")
    if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
        raise ValueError("Salah satu kelas kosong setelah preprocessing.")

    if balance:
        df = balance_dataset(df, target_count=target_count)

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Dataset tersimpan di {output} dengan {len(df)} baris.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bersihkan data ulasan Play Store.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--balance", action="store_true", help="Samakan jumlah tiap kelas.")
    parser.add_argument("--target-count", type=int, default=2000)
    args = parser.parse_args()
    preprocess_pipeline(args.input, args.output, balance=args.balance, target_count=args.target_count)
