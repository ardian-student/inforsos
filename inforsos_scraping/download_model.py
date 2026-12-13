"""Download the Indonesian sentiment model into results/final_model."""

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "w11wo/indonesian-roberta-base-sentiment-classifier"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DESTINATION = BASE_DIR / "results" / "final_model"


def download_model(model_name: str, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh tokenizer dari {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(str(destination))

    print("Mengunduh bobot model (sekitar 500 MB) ...")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, use_kernels=False)
    model.save_pretrained(str(destination))
    print(f"Model tersimpan di {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unduh model sentimen Indonesia.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Nama model di Hugging Face.")
    parser.add_argument("--destination", default=str(DEFAULT_DESTINATION), help="Folder tujuan.")
    args = parser.parse_args()
    download_model(args.model, Path(args.destination))
