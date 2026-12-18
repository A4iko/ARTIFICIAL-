import pandas as pd
from datasets import load_dataset

DATASET_ID = "KidzRizal/twitter-sentiment-analysis"

dataset = load_dataset(DATASET_ID)
data = dataset["train"].to_pandas()

data = data[["original_text", "sentiment_label"]].copy()
data = data.rename(columns={
    "original_text": "text",
    "sentiment_label": "sentiment"
})

data = data.dropna(subset=["text", "sentiment"])
data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
data = data[data["sentiment"].isin(["negative", "positive"])].copy()
data["sentiment"] = data["sentiment"].replace({
    "negative": "negatif",
    "positive": "positif"
})
data = data.drop_duplicates(subset=["text"]).reset_index(drop=True)

data.to_csv("dataset_sentimen_indonesia.csv", index=False, encoding="utf-8-sig")

print("CSV berhasil dibuat: dataset_sentimen_indonesia.csv")
print("Jumlah data:", len(data))
print(data["sentiment"].value_counts())
