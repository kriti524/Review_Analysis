import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

st.set_page_config(page_title="Cafe Review Analytics", layout="wide")

df = pd.read_csv("scraped_df.csv")

st.title("☕ Cafe Customer Review Analytics")

# ---------------- Sentiment Split ----------------
st.subheader("Sentiment Distribution")

sentiment_counts = df["hugging_face_label"].value_counts().sort_index()
labels = ["Negative", "Positive"]

fig, ax = plt.subplots(figsize=(4, 3))  # width, height in inches
ax.bar(labels, sentiment_counts)
ax.set_ylabel("Number of Reviews")
ax.set_title("Sentiment Distribution")

st.pyplot(fig, use_container_width=False)


# ---------------- Keyword Analysis ----------------
st.subheader("What Customers Liked vs Disliked")

positive_reviews = df[df["hugging_face_label"] == 1]["Reviews"]
negative_reviews = df[df["hugging_face_label"] == 0]["Reviews"]

def get_keywords(text_series):
    vectorizer = CountVectorizer(stop_words="english", max_features=10)
    X = vectorizer.fit_transform(text_series)
    return vectorizer.get_feature_names_out()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 👍 Liked")
    st.write(get_keywords(positive_reviews))

with col2:
    st.markdown("### 👎 Disliked")
    st.write(get_keywords(negative_reviews))

# ---------------- Review Samples ----------------
st.subheader("Sample Reviews")

st.markdown("**Positive Review Sample**")
st.write(positive_reviews.sample(1).values[0])

st.markdown("**Negative Review Sample**")
st.write(negative_reviews.sample(1).values[0])

# ---------------- Summary ----------------
positive_pct = df["hugging_face_label"].mean() * 100
negative_pct = 100 - positive_pct

st.subheader("Executive Summary")
st.write(
    f"Most customers praised the café for its food and experience ({positive_pct:.0f}% positive). "
    f"Negative feedback ({negative_pct:.0f}%) mainly highlights service delays and food consistency."
)
