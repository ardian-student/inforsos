"""Optional fine-tuning script for a binary Indonesian sentiment model."""

import argparse

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_MODEL = "indobenchmark/indobert-base-p1"


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_sentiment_model(csv_path: str, model_name: str = DEFAULT_MODEL, output_dir: str = "./results"):
    set_seed(42)
    df = pd.read_csv(csv_path)
    if "cleaned_text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV harus punya kolom cleaned_text dan label.")

    validation = df.sample(frac=0.1, random_state=42)
    remaining = df.drop(validation.index)
    test = remaining.sample(frac=0.1, random_state=42)
    train = remaining.drop(test.index)

    def to_dataset(frame):
        return Dataset.from_pandas(frame.reset_index(drop=True), preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["cleaned_text"], padding="max_length", truncation=True, max_length=128)

    train_dataset = to_dataset(train).map(tokenize_function, batched=True)
    validation_dataset = to_dataset(validation).map(tokenize_function, batched=True)
    test_dataset = to_dataset(test).map(tokenize_function, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    test_metrics = trainer.evaluate(test_dataset)
    print(f"Metrik test: {test_metrics}")

    model.save_pretrained(f"{output_dir}/final_model")
    tokenizer.save_pretrained(f"{output_dir}/final_model")
    print(f"Model tersimpan di {output_dir}/final_model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning model sentimen biner.")
    parser.add_argument("csv_path")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", default="./results")
    args = parser.parse_args()
    train_sentiment_model(args.csv_path, model_name=args.model, output_dir=args.output)
