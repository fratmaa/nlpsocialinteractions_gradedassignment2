import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
SEED = 42
INPUT_PATH = "test_set_reddit_breakup.csv"
OUTPUT_FULL = "test_set_cleaned.csv"
OUTPUT_SUBSET = "test_set_cleaned_100.csv"
SAMPLE_SIZE = 100

np.random.seed(SEED)

def process_and_clean(path: str) -> pd.DataFrame:
    """Loads data and extracts only the first response for each seeker post."""
    df = pd.read_csv(path)
    
    # Keep relevant columns and rename
    df = df[["body", "top_comments"]].rename(
        columns={"body": "seeker_post", "top_comments": "response_post"}
    ).dropna(subset=["response_post"])

    # Extract only the first response (before the ||| separator)
    # .str.split().str[0] grabs the first element of the resulting list
    df["response_post"] = df["response_post"].str.split(r"\|\|\|").str[0].str.strip()

    # Remove rows where the first response ended up being empty
    df = df[df["response_post"] != ""].reset_index(drop=True)
    
    print(f"Cleaned dataset: {len(df)} pairs found.")
    return df

def main():
    # 1. Load and clean (keeping only first response)
    df_cleaned = process_and_clean(INPUT_PATH)
    df_cleaned.to_csv(OUTPUT_FULL, index=False)
    
    # 2. Sample for annotation
    sample = df_cleaned.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    sample["label"] = "" # Placeholder for manual entry
    
    sample.to_csv(OUTPUT_SUBSET, index=False)
    
    print(f"Full cleaned data saved to: {OUTPUT_FULL}")
    print(f"Annotation sample saved to: {OUTPUT_SUBSET}")

if __name__ == "__main__":
    main()