"""Scrape Play Store reviews for the sentiment evaluation dataset."""

import argparse
import csv
import time
from pathlib import Path

from google_play_scraper import Sort, reviews

APP_ID = "com.disney.disneyplus"
LANGUAGE = "id"
COUNTRY = "id"
PAGE_SIZE = 200
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "data" / "raw_reviews.csv"

FIELDS = ["reviewId", "userName", "score", "at", "content", "app", "language"]


def fetch_rating(app_id: str, rating: int, target: int, sleep_seconds: float):
    collected = {}
    token = None
    previous_token = None

    while len(collected) < target:
        batch, token = reviews(
            app_id,
            lang=LANGUAGE,
            country=COUNTRY,
            sort=Sort.NEWEST,
            count=min(PAGE_SIZE, target - len(collected)),
            continuation_token=token,
            filter_score_with=rating,
        )
        if not batch:
            break

        for review in batch:
            review_id = review.get("reviewId")
            if not review_id or review_id in collected:
                continue
            collected[review_id] = review
            if len(collected) >= target:
                break

        if token is None or token == previous_token:
            break
        previous_token = token
        time.sleep(sleep_seconds)

    return list(collected.values())


def scrape(app_id: str, target: int, output: Path, sleep_seconds: float):
    rows = []
    for rating in (1, 5):
        print(f"Mengambil ulasan bintang {rating} (target {target}) ...")
        fetched = fetch_rating(app_id, rating, target, sleep_seconds)
        print(f"  didapat {len(fetched)} ulasan bintang {rating}")
        if len(fetched) < target:
            print("  Play Store tidak menyediakan lebih banyak ulasan untuk rating ini.")
        for review in fetched:
            timestamp = review.get("at")
            rows.append(
                {
                    "reviewId": review.get("reviewId", ""),
                    "userName": review.get("userName", ""),
                    "score": review.get("score", rating),
                    "at": timestamp.isoformat() if hasattr(timestamp, "isoformat") else timestamp,
                    "content": review.get("content", ""),
                    "app": app_id,
                    "language": LANGUAGE,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Tersimpan {len(rows)} baris di {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape ulasan Play Store untuk evaluasi sentimen.")
    parser.add_argument("--app-id", default=APP_ID)
    parser.add_argument("--target", type=int, default=2000, help="Target ulasan per rating.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sleep", type=float, default=1.0, help="Jeda antar halaman dalam detik.")
    args = parser.parse_args()
    scrape(args.app_id, args.target, Path(args.output), args.sleep)
