import pandas as pd
import re

def clean_text(text: str) -> str:
    # Removes URLs, mentions, and special formatting from review text
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+|\#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower().strip()

def balance_dataset(df: pd.DataFrame, target_count: int = 20000) -> pd.DataFrame:
    # Balances dataset to have equal positive (score 5) and negative (score 1) samples
    pos_reviews = df[df['score'] == 5]
    neg_reviews = df[df['score'] == 1]
    
    if len(pos_reviews) >= target_count:
        pos_reviews = pos_reviews.sample(n=target_count, random_state=42)
    if len(neg_reviews) >= target_count:
        neg_reviews = neg_reviews.sample(n=target_count, random_state=42)
        
    balanced_df = pd.concat([pos_reviews, neg_reviews]).sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced_df

def preprocess_pipeline(input_csv: str, output_csv: str):
    # Loads raw Play Store CSV, cleans text, balances classes, and saves processed data
    df = pd.read_csv(input_csv)
    
    # Filter only score 1 and score 5
    df = df[df['score'].isin([1, 5])].copy()
    
    # Apply text cleaning
    df['cleaned_text'] = df['review'].apply(clean_text)
    
    # Map score to binary label: score 5 -> 1 (Positive), score 1 -> 0 (Negative)
    df['label'] = df['score'].apply(lambda x: 1 if x == 5 else 0)
    
    # Balance dataset (20k each if available)
    balanced_df = balance_dataset(df, target_count=20000)
    
    balanced_df.to_csv(output_csv, index=False)
    print(f"Processed and balanced dataset saved to {output_csv}. Total samples: {len(balanced_df)}")

if __name__ == "__main__":
    # Example usage: preprocess_pipeline("raw_reviews.csv", "balanced_sentiment_data.csv")
    pass
