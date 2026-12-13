"""Evaluate the sentiment model on the scraped review dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from inforsos_scraping.predictor import DEFAULT_MODEL_DIR, SentimentPredictor

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "processed_reviews.csv"
DEFAULT_REPORT = BASE_DIR / "results" / "evaluation.txt"


def evaluate(dataset_path: Path, report_path: Path):
    predictor = SentimentPredictor()
    if not predictor.has_model:
        raise SystemExit(f"Model belum tersedia di {DEFAULT_MODEL_DIR}. Jalankan download_model.py dulu.")

    df = pd.read_csv(dataset_path)
    if "cleaned_text" not in df.columns or "label" not in df.columns:
        raise SystemExit("Dataset harus punya kolom cleaned_text dan label.")

    expected = []
    predicted = []
    for row in df.itertuples(index=False):
        result = predictor.predict(row.cleaned_text)
        expected.append(int(row.label))
        predicted.append(1 if result["label"] == "Positif" else 0)

    accuracy = accuracy_score(expected, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, average="binary", pos_label=1, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        expected, predicted, average="macro", zero_division=0
    )
    balanced_accuracy = balanced_accuracy_score(expected, predicted)
    matrix = confusion_matrix(expected, predicted, labels=[0, 1])

    lines = [
        "Laporan Evaluasi Sentimen",
        f"Dataset: {dataset_path}",
        f"Jumlah baris: {len(expected)}",
        f"Negatif: {expected.count(0)}, Positif: {expected.count(1)}",
        "",
        f"Accuracy : {accuracy:.4f}",
        f"Balanced accuracy: {balanced_accuracy:.4f}",
        f"Precision (positif): {precision:.4f}",
        f"Recall (positif)   : {recall:.4f}",
        f"F1-score (positif) : {f1:.4f}",
        f"Macro precision: {macro_precision:.4f}",
        f"Macro recall   : {macro_recall:.4f}",
        f"Macro F1-score : {macro_f1:.4f}",
        "",
        "Confusion matrix (baris aktual, kolom prediksi):",
        f"           Negatif  Positif",
        f"Negatif    {matrix[0][0]:>7}  {matrix[0][1]:>7}",
        f"Positif    {matrix[1][0]:>7}  {matrix[1][1]:>7}",
    ]
    report = "\n".join(lines)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nLaporan tersimpan di {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi model sentimen pada dataset hasil scrape.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    evaluate(Path(args.dataset), Path(args.report))
