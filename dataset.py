
# ==========================================
# EMAIL SPAM DETECTION - DATASET PREPARATION
# ==========================================

import pandas as pd
import numpy as np
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

# ==========================================
# 1. DOWNLOAD EMAIL DATASET
# ==========================================

print("Downloading Email Spam Dataset...")

url = "https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip"

response = urllib.request.urlopen(url, timeout=60)

zip_data = BytesIO(response.read())

# ==========================================
# 2. EXTRACT DATASET
# ==========================================

with zipfile.ZipFile(zip_data, "r") as zip_ref:

    csv_files = [
        name for name in zip_ref.namelist()
        if name.lower().endswith(".csv")
    ]

    if not csv_files:
        raise FileNotFoundError("No CSV file found in dataset ZIP.")

    with zip_ref.open(csv_files[0]) as file:
        df = pd.read_csv(file, encoding="latin-1")

print("\nDataset Downloaded Successfully!")

# ==========================================
# 3. IDENTIFY DATASET COLUMNS
# ==========================================

column_map = {
    col.strip().lower().replace(" ", ""): col
    for col in df.columns
}

subject_col = column_map.get("subject")
message_col = column_map.get("message")

label_col = (
    column_map.get("spam/ham")
    or column_map.get("spam_ham")
    or column_map.get("label")
)

if not subject_col or not message_col or not label_col:
    raise ValueError(
        "Expected Subject, Message and Spam/Ham columns. "
        f"Found: {list(df.columns)}"
    )

# ==========================================
# 4. SELECT REQUIRED COLUMNS
# ==========================================

df = df[[subject_col, message_col, label_col]].copy()

df.columns = ["subject", "message", "category"]

# ==========================================
# 5. COMBINE SUBJECT AND MESSAGE
# ==========================================

df["subject"] = df["subject"].fillna("").astype(str)

df["message"] = df["message"].fillna("").astype(str)

df["email_text"] = (
    df["subject"] + " " + df["message"]
).str.strip()

# ==========================================
# 6. CLEAN DATASET
# ==========================================

df["category"] = (
    df["category"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[df["category"].isin(["spam", "ham"])]

df = df[df["email_text"].str.len() > 0]

df = df.drop_duplicates(subset=["email_text"])

df = df.reset_index(drop=True)

# ==========================================
# 7. CONVERT LABELS INTO NUMERICAL VALUES
# ==========================================

# 0 = Not Spam (Ham)
# 1 = Spam

df["label"] = df["category"].map({
    "ham": 0,
    "spam": 1
})

# ==========================================
# 8. FINAL DATASET
# ==========================================

final_df = df[["email_text", "category", "label"]]

# ==========================================
# 9. SAVE DATASET
# ==========================================

output_path = (
    Path(__file__).resolve().parent
    / "email_spam_dataset.csv"
)

final_df.to_csv(output_path, index=False)

# ==========================================
# 10. DISPLAY DATASET INFORMATION
# ==========================================

print("\nEMAIL SPAM DATASET")
print("==============================")

print("\nFirst 5 Records:")

print(final_df.head())

print("\nDataset Information:")

print(final_df.info())

print("\nClass Distribution:")

print(final_df["category"].value_counts())

print("\nTotal Emails:", len(final_df))

print("\nSpam Emails:",
      (final_df["label"] == 1).sum())

print("\nNot Spam Emails:",
      (final_df["label"] == 0).sum())

print("\nDataset Shape:", final_df.shape)

print("\nDataset saved successfully!")
print(output_path)
