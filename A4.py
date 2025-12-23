import os
import PyPDF2
import string
import pandas as pd
import numpy as np
from collections import defaultdict

# ---------- FOLDER CONTAINING 10 PDFs ----------
folder = "pdfs"   # put all 10 pdf files in this folder

# ---------- DICTIONARIES ----------
total_freq = defaultdict(int)
doc_freq = defaultdict(int)

# ---------- READ PDFs AND EXTRACT UNIGRAMS ----------
for file in os.listdir(folder):
    if file.endswith(".pdf"):
        text = ""
        path = os.path.join(folder, file)

        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                if page.extract_text():
                    text += page.extract_text()

        # clean text
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        words = text.split()

        seen = set()
        for w in words:
            total_freq[w] += 1
            seen.add(w)

        for w in seen:
            doc_freq[w] += 1

# ---------- CREATE TABLE ----------
data = []
for term in total_freq:
    tf = total_freq[term]
    df = doc_freq[term]
    avg = tf / df
    data.append([term, tf, df, avg])

df_words = pd.DataFrame(data, columns=["Term", "TotalFreq", "DocFreq", "AvgFreq"])

# ---------- Z-SCORE OUTLIER METHOD ----------
mean = df_words["AvgFreq"].mean()
std = df_words["AvgFreq"].std()
df_words["Z_score"] = (df_words["AvgFreq"] - mean) / std

z_outliers = df_words[abs(df_words["Z_score"]) > 3]

# ---------- IQR OUTLIER METHOD ----------
Q1 = df_words["AvgFreq"].quantile(0.25)
Q3 = df_words["AvgFreq"].quantile(0.75)
IQR = Q3 - Q1

iqr_outliers = df_words[
    (df_words["AvgFreq"] < Q1 - 1.5 * IQR) |
    (df_words["AvgFreq"] > Q3 + 1.5 * IQR)
]

# ---------- SAVE OUTPUT ----------
df_words.to_csv("term_statistics.csv", index=False)
z_outliers.to_csv("zscore_outliers.csv", index=False)
iqr_outliers.to_csv("iqr_outliers.csv", index=False)

# ---------- DISPLAY RESULT ----------
print("Total terms:", len(df_words))
print("Z-score outliers:", len(z_outliers))
print("IQR outliers:", len(iqr_outliers))
print("Files saved successfully")
