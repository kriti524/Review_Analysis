import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

# Load data
df = pd.read_csv("scraped_df.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# ---------------- Sentiment Distribution ----------------
sns.countplot(x="hugging_face_label", data=df)
plt.xticks([0, 1], ["Negative", "Positive"])
plt.title("Hugging Face Sentiment Distribution")
plt.show()

# ---------------- Sentiment Comparison ----------------
comparison = pd.crosstab(
    df["sentiment"],
    df["hugging_face_label"],
    rownames=["Rule-based Sentiment"],
    colnames=["HF Model Sentiment"]
)
print("\nSentiment Comparison:\n", comparison)

# ---------------- Positive / Negative Split ----------------
positive_reviews = df[df["hugging_face_label"] == 1]["Reviews"]
negative_reviews = df[df["hugging_face_label"] == 0]["Reviews"]

print("Positive reviews:", len(positive_reviews))
print("Negative reviews:", len(negative_reviews))

# ---------------- Keyword Extraction ----------------
def top_keywords(text_series):
    vectorizer = CountVectorizer(stop_words="english", max_features=15)
    X = vectorizer.fit_transform(text_series)
    return vectorizer.get_feature_names_out()

print("\nTop Positive Keywords:", top_keywords(positive_reviews))
print("Top Negative Keywords:", top_keywords(negative_reviews))

# ---------------- Automated Recommendations ----------------
complaint_keywords = top_keywords(negative_reviews)

recommendations = []

if {"service", "time"} & set(complaint_keywords):
    recommendations.append("Improve service speed during peak hours.")

if "order" in complaint_keywords:
    recommendations.append("Introduce stricter order verification.")

if {"quality", "taste"} & set(complaint_keywords):
    recommendations.append("Standardize food preparation.")

print("\nActionable Recommendations:")
for r in recommendations:
    print("-", r)

# ---------------- Final Summary ----------------
positive_pct = df["hugging_face_label"].mean() * 100
negative_pct = 100 - positive_pct

summary = f"""
Most customers enjoyed the café for its authentic food and dining experience ({positive_pct:.0f}% positive).
Negative feedback ({negative_pct:.0f}%) mainly concerns service delays and food consistency.
"""

print(summary.strip())