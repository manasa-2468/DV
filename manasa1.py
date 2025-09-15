import streamlit as st
import pandas as pd
import re
from collections import Counter
from itertools import islice
import plotly.express as px
from io import StringIO

# ----------------- Setup -----------------
st.set_page_config(page_title="Text Frequency & Bigrams", layout="wide")
st.title("Unigram & Bigram Frequency Visualizer")

# --------- Helper functions --------------
def tokenize(text: str, remove_stops=False):
    """Tokenize to lowercase words, optional stop-word removal."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    if remove_stops:
        stop_words = set("""
            a an the and or of in on for to with is are was were be been being
            he she it they them we you i me my your our their this that these those
        """.split())
        tokens = [t for t in tokens if t not in stop_words]
    return tokens

def count_unigrams(tokens):
    return Counter(tokens)

def count_bigrams(tokens):
    bigrams = zip(tokens, islice(tokens, 1, None))
    return Counter(" ".join(bg) for bg in bigrams)

# -------------- Sidebar controls ---------------
st.sidebar.header("Options")
remove_stops = st.sidebar.checkbox("Remove common stop words", value=False)
top_uni = st.sidebar.slider("Top N unigrams", 5, 50, 15)
top_bi  = st.sidebar.slider("Top N bigrams", 5, 50, 15)

uploaded = st.file_uploader("Upload a .txt file", type=["txt"])

if not uploaded:
    st.info("Upload a text file to begin.")
    st.stop()

# -------------- Process text ------------------
raw_text = uploaded.read().decode("utf-8", errors="ignore")
st.subheader("Text Preview")
st.write(raw_text[:800] + ("..." if len(raw_text) > 800 else ""))

tokens = tokenize(raw_text, remove_stops)
if not tokens:
    st.warning("No tokens found. Try disabling stop-word removal.")
    st.stop()

uni_df = (pd.DataFrame(count_unigrams(tokens).items(), columns=["Word", "Count"])
            .sort_values("Count", ascending=False))
bi_df  = (pd.DataFrame(count_bigrams(tokens).items(), columns=["Bigram", "Count"])
            .sort_values("Count", ascending=False))

# -------------- Tabs for Output ---------------
tab1, tab2 = st.tabs(["Unigrams", "Bigrams"])

with tab1:
    st.header("Unigram Frequency")
    st.dataframe(uni_df)
    st.download_button("Download Unigram CSV", data=uni_df.to_csv(index=False),
                       file_name="unigrams.csv", mime="text/csv")

    st.subheader(f"Top {top_uni} Unigrams — Bar Chart")
    st.plotly_chart(px.bar(uni_df.head(top_uni), x="Word", y="Count"),
                    use_container_width=True)

    st.subheader(f"Top {top_uni} Unigrams — Pie Chart")
    st.plotly_chart(px.pie(uni_df.head(top_uni), names="Word", values="Count"),
                    use_container_width=True)

with tab2:
    st.header("Bigram Frequency")
    st.dataframe(bi_df)
    st.download_button("Download Bigram CSV", data=bi_df.to_csv(index=False),
                       file_name="bigrams.csv", mime="text/csv")

    st.subheader(f"Top {top_bi} Bigrams — Bar Chart")
    st.plotly_chart(px.bar(bi_df.head(top_bi), x="Bigram", y="Count"),
                    use_container_width=True)
