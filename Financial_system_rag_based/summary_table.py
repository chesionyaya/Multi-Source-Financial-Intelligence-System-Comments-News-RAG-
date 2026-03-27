import os
import re
import json
from collections import Counter

import pandas as pd


INPUT_PATH = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/sentiment_results.csv"
OUTPUT_DIR = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready"


# -------- Basic text processing --------
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "than",
    "of", "in", "on", "at", "to", "for", "from", "with", "by", "about",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those",
    "it", "its", "i", "you", "he", "she", "we", "they", "them",
    "my", "your", "his", "her", "our", "their",
    "me", "him", "us",
    "as", "not", "no", "yes", "do", "does", "did", "done",
    "have", "has", "had",
    "just", "very", "really", "much", "more", "most",
    "can", "could", "would", "should", "will",
    "what", "when", "where", "who", "how", "why",
    "there", "here", "also", "too", "still",
    "video", "apple", "iphone", "ipad", "mac", "watch", "pro", "air",
    "one", "two", "get", "got", "make", "makes", "made", "go", "goes",
    "going", "come", "comes", "came", "look", "looks", "looking",
    "good", "bad", "great", "nice", "best", "better", "worst",
    "lol", "omg", "yeah", "ok", "okay"
}


def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str):
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z]{3,}", text)
    return [t for t in tokens if t not in STOPWORDS]


def extract_top_keywords(series: pd.Series, top_n: int = 10):
    counter = Counter()
    for text in series.dropna():
        counter.update(tokenize(str(text)))
    return [w for w, _ in counter.most_common(top_n)]


def safe_mean(series: pd.Series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return None
    return round(float(s.mean()), 4)


def safe_ratio(count, total):
    if total == 0:
        return 0.0
    return round(count / total, 4)


def get_top_comments(group: pd.DataFrame, n: int = 3):
    if "comment_likes" in group.columns:
        temp = group.copy()
        temp["comment_likes_num"] = pd.to_numeric(temp["comment_likes"], errors="coerce").fillna(0)
        temp = temp.sort_values(["comment_likes_num"], ascending=False)
    else:
        temp = group.copy()

    comments = []
    seen = set()

    for _, row in temp.iterrows():
        txt = clean_text(row.get("comment_text", ""))
        if not txt:
            continue
        if txt in seen:
            continue
        seen.add(txt)

        comments.append({
            "text": txt,
            "likes": int(pd.to_numeric(row.get("comment_likes", 0), errors="coerce") or 0),
            "label": row.get("sentiment_label", ""),
        })

        if len(comments) >= n:
            break

    return comments


# -------- Load data --------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Normalize text columns
    text_cols = [
        "video_title", "channel_name", "comment_text", "comment_author",
        "search_query", "sentiment_label"
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # Date parsing
    if "comment_date" in df.columns:
        df["comment_date"] = pd.to_datetime(df["comment_date"], errors="coerce", utc=True)
    else:
        raise ValueError("Column 'comment_date' not found.")

    if "video_published_at" in df.columns:
        df["video_published_at"] = pd.to_datetime(df["video_published_at"], errors="coerce", utc=True)

    df = df.dropna(subset=["comment_date"]).copy()
    df["year_month"] = df["comment_date"].dt.to_period("M").astype(str)

    # Numeric columns
    numeric_cols = [
        "vader_compound", "vader_pos", "vader_neu", "vader_neg",
        "textblob_polarity", "textblob_subjectivity", "bert_score",
        "comment_likes", "view_count", "like_count"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# -------- Aggregation: search_query + month --------
def build_query_month_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []

    group_cols = ["search_query", "year_month"]

    for (search_query, year_month), group in df.groupby(group_cols, dropna=False):
        total_comments = len(group)

        pos_count = int((group["sentiment_label"].str.lower() == "positive").sum()) if "sentiment_label" in group.columns else 0
        neu_count = int((group["sentiment_label"].str.lower() == "neutral").sum()) if "sentiment_label" in group.columns else 0
        neg_count = int((group["sentiment_label"].str.lower() == "negative").sum()) if "sentiment_label" in group.columns else 0

        avg_vader = safe_mean(group["vader_compound"]) if "vader_compound" in group.columns else None
        avg_textblob = safe_mean(group["textblob_polarity"]) if "textblob_polarity" in group.columns else None
        avg_bert = safe_mean(group["bert_score"]) if "bert_score" in group.columns else None

        top_keywords = extract_top_keywords(group["comment_text"], top_n=10) if "comment_text" in group.columns else []
        top_comments = get_top_comments(group, n=3)

        top_videos = []
        if "video_title" in group.columns:
            vc = group["video_title"].value_counts().head(3)
            top_videos = vc.index.tolist()

        channels = []
        if "channel_name" in group.columns:
            cc = group["channel_name"].value_counts().head(3)
            channels = cc.index.tolist()

        row = {
            "search_query": search_query,
            "year_month": year_month,
            "total_comments": total_comments,
            "positive_count": pos_count,
            "neutral_count": neu_count,
            "negative_count": neg_count,
            "positive_ratio": safe_ratio(pos_count, total_comments),
            "neutral_ratio": safe_ratio(neu_count, total_comments),
            "negative_ratio": safe_ratio(neg_count, total_comments),
            "avg_vader_compound": avg_vader,
            "avg_textblob_polarity": avg_textblob,
            "avg_bert_score": avg_bert,
            "top_keywords": ", ".join(top_keywords),
            "top_videos": " | ".join(top_videos),
            "top_channels": " | ".join(channels),
            "top_comments_json": json.dumps(top_comments, ensure_ascii=False),
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(["search_query", "year_month"]).reset_index(drop=True)
    return summary_df


# -------- Aggregation: video_title --------
def build_video_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []

    if "video_title" not in df.columns:
        return pd.DataFrame()

    for video_title, group in df.groupby("video_title", dropna=False):
        total_comments = len(group)

        pos_count = int((group["sentiment_label"].str.lower() == "positive").sum()) if "sentiment_label" in group.columns else 0
        neu_count = int((group["sentiment_label"].str.lower() == "neutral").sum()) if "sentiment_label" in group.columns else 0
        neg_count = int((group["sentiment_label"].str.lower() == "negative").sum()) if "sentiment_label" in group.columns else 0

        avg_vader = safe_mean(group["vader_compound"]) if "vader_compound" in group.columns else None
        avg_textblob = safe_mean(group["textblob_polarity"]) if "textblob_polarity" in group.columns else None
        avg_bert = safe_mean(group["bert_score"]) if "bert_score" in group.columns else None

        top_keywords = extract_top_keywords(group["comment_text"], top_n=10) if "comment_text" in group.columns else []
        top_comments = get_top_comments(group, n=3)

        first_comment_date = group["comment_date"].min()
        last_comment_date = group["comment_date"].max()

        row = {
            "video_title": video_title,
            "search_query": group["search_query"].mode().iloc[0] if "search_query" in group.columns and not group["search_query"].mode().empty else "",
            "channel_name": group["channel_name"].mode().iloc[0] if "channel_name" in group.columns and not group["channel_name"].mode().empty else "",
            "video_published_at": group["video_published_at"].iloc[0] if "video_published_at" in group.columns else None,
            "first_comment_date": first_comment_date,
            "last_comment_date": last_comment_date,
            "total_comments": total_comments,
            "positive_count": pos_count,
            "neutral_count": neu_count,
            "negative_count": neg_count,
            "positive_ratio": safe_ratio(pos_count, total_comments),
            "neutral_ratio": safe_ratio(neu_count, total_comments),
            "negative_ratio": safe_ratio(neg_count, total_comments),
            "avg_vader_compound": avg_vader,
            "avg_textblob_polarity": avg_textblob,
            "avg_bert_score": avg_bert,
            "top_keywords": ", ".join(top_keywords),
            "top_comments_json": json.dumps(top_comments, ensure_ascii=False),
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(["total_comments"], ascending=False).reset_index(drop=True)
    return summary_df


# -------- Build RAG chunks --------
def build_rag_chunks(query_month_summary: pd.DataFrame, output_jsonl_path: str):
    with open(output_jsonl_path, "w", encoding="utf-8") as f:
        for _, row in query_month_summary.iterrows():
            try:
                top_comments = json.loads(row["top_comments_json"]) if pd.notna(row["top_comments_json"]) else []
            except Exception:
                top_comments = []

            example_comments = "\n".join(
                [f'- "{c["text"]}" (likes={c["likes"]}, label={c["label"]})' for c in top_comments]
            )

            chunk_text = f"""
Search query: {row['search_query']}
Period: {row['year_month']}
Total comments: {row['total_comments']}
Sentiment distribution:
- Positive: {row['positive_count']} ({row['positive_ratio']})
- Neutral: {row['neutral_count']} ({row['neutral_ratio']})
- Negative: {row['negative_count']} ({row['negative_ratio']})

Average sentiment scores:
- VADER compound: {row['avg_vader_compound']}
- TextBlob polarity: {row['avg_textblob_polarity']}
- BERT score: {row['avg_bert_score']}

Top keywords: {row['top_keywords']}
Top related videos: {row['top_videos']}
Top related channels: {row['top_channels']}

Representative comments:
{example_comments}
            """.strip()

            record = {
                "id": f"{row['search_query']}__{row['year_month']}",
                "search_query": row["search_query"],
                "year_month": row["year_month"],
                "text": chunk_text,
                "metadata": {
                    "total_comments": int(row["total_comments"]),
                    "positive_ratio": float(row["positive_ratio"]),
                    "neutral_ratio": float(row["neutral_ratio"]),
                    "negative_ratio": float(row["negative_ratio"]),
                }
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data...")
    df = load_data(INPUT_PATH)
    print(f"Loaded {len(df)} rows.")

    print("Building query-month summary...")
    query_month_summary = build_query_month_summary(df)
    query_month_csv = os.path.join(OUTPUT_DIR, "query_month_summary.csv")
    query_month_summary.to_csv(query_month_csv, index=False, encoding="utf-8-sig")
    print(f"Saved: {query_month_csv}")

    print("Building video summary...")
    video_summary = build_video_summary(df)
    video_csv = os.path.join(OUTPUT_DIR, "video_summary.csv")
    video_summary.to_csv(video_csv, index=False, encoding="utf-8-sig")
    print(f"Saved: {video_csv}")

    print("Building RAG chunks...")
    jsonl_path = os.path.join(OUTPUT_DIR, "query_month_chunks.jsonl")
    build_rag_chunks(query_month_summary, jsonl_path)
    print(f"Saved: {jsonl_path}")

    print("Done.")


if __name__ == "__main__":
    main()