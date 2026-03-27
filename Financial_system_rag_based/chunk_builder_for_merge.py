import os
import json
import pandas as pd

INPUT_PATH = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/sentiment_stock_merged.csv"
OUTPUT_PATH = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/query_month_chunks_with_stock.jsonl"


def safe_str(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def safe_float(value, ndigits=4):
    if pd.isna(value):
        return None
    try:
        return round(float(value), ndigits)
    except Exception:
        return None


def format_pct(value):
    if value is None or pd.isna(value):
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "N/A"


def format_num(value, ndigits=4):
    if value is None or pd.isna(value):
        return "N/A"
    try:
        return str(round(float(value), ndigits))
    except Exception:
        return "N/A"


def build_insight(row):
    pos = row.get("positive_ratio")
    neg = row.get("negative_ratio")
    ret = row.get("monthly_return")

    if pd.isna(pos) or pd.isna(neg) or pd.isna(ret):
        return "Stock and sentiment were both recorded for this period, but no clear summary could be generated automatically."

    try:
        pos = float(pos)
        neg = float(neg)
        ret = float(ret)
    except Exception:
        return "Stock and sentiment were both recorded for this period, but no clear summary could be generated automatically."

    if pos >= 0.55 and ret > 0:
        return "Public sentiment was relatively positive in this period, and the stock price also increased."
    if neg >= 0.20 and ret < 0:
        return "Negative sentiment was relatively noticeable in this period, and the stock price declined."
    if pos >= 0.55 and ret < 0:
        return "Public sentiment was relatively positive, but the stock price still declined, which suggests weak short-term alignment."
    if neg >= 0.20 and ret > 0:
        return "Negative sentiment appeared in the comments, but the stock price still increased, which suggests weak short-term alignment."

    return "No strong short-term alignment between sentiment and stock movement was observed in this period."


def parse_top_comments(raw_value):
    if pd.isna(raw_value):
        return []

    raw_value = str(raw_value).strip()
    if not raw_value:
        return []

    try:
        comments = json.loads(raw_value)
        if isinstance(comments, list):
            return comments
        return []
    except Exception:
        return []


def format_comments(comments):
    if not comments:
        return "No representative comments available."

    lines = []
    for c in comments:
        text = safe_str(c.get("text", ""))
        likes = c.get("likes", "")
        label = safe_str(c.get("label", ""))
        if not text:
            continue
        lines.append(f'- "{text}" (likes={likes}, label={label})')

    if not lines:
        return "No representative comments available."

    return "\n".join(lines)


def build_text(row):
    comments = parse_top_comments(row.get("top_comments_json"))
    comments_block = format_comments(comments)
    insight = build_insight(row)

    text = f"""
Search query: {safe_str(row.get('search_query'))}
Period: {safe_str(row.get('year_month'))}

Sentiment summary:
- Total comments: {safe_str(row.get('total_comments'))}
- Positive ratio: {format_pct(row.get('positive_ratio'))}
- Neutral ratio: {format_pct(row.get('neutral_ratio'))}
- Negative ratio: {format_pct(row.get('negative_ratio'))}
- Average VADER compound: {format_num(row.get('avg_vader_compound'))}
- Average TextBlob polarity: {format_num(row.get('avg_textblob_polarity'))}
- Average BERT score: {format_num(row.get('avg_bert_score'))}

Stock summary:
- Monthly return: {format_pct(row.get('monthly_return'))}
- Month open: {format_num(row.get('month_open'))}
- Month close: {format_num(row.get('month_close'))}
- Month high: {format_num(row.get('month_high'))}
- Month low: {format_num(row.get('month_low'))}
- Average volume: {format_num(row.get('avg_volume'), ndigits=2)}

Topic signals:
- Top keywords: {safe_str(row.get('top_keywords'))}
- Top videos: {safe_str(row.get('top_videos'))}
- Top channels: {safe_str(row.get('top_channels'))}

Representative comments:
{comments_block}

Insight:
{insight}
    """.strip()

    return text


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    print("Loaded rows:", len(df))
    print("Columns:", df.columns.tolist())

    records_written = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            text = build_text(row)

            record = {
                "id": f"{safe_str(row.get('search_query'))}__{safe_str(row.get('year_month'))}",
                "text": text,
                "metadata": {
                    "search_query": safe_str(row.get("search_query")),
                    "year_month": safe_str(row.get("year_month")),
                    "total_comments": safe_str(row.get("total_comments")),
                    "positive_ratio": safe_float(row.get("positive_ratio")),
                    "neutral_ratio": safe_float(row.get("neutral_ratio")),
                    "negative_ratio": safe_float(row.get("negative_ratio")),
                    "avg_vader_compound": safe_float(row.get("avg_vader_compound")),
                    "avg_textblob_polarity": safe_float(row.get("avg_textblob_polarity")),
                    "avg_bert_score": safe_float(row.get("avg_bert_score")),
                    "monthly_return": safe_float(row.get("monthly_return")),
                    "month_open": safe_float(row.get("month_open")),
                    "month_close": safe_float(row.get("month_close")),
                    "month_high": safe_float(row.get("month_high")),
                    "month_low": safe_float(row.get("month_low")),
                    "avg_volume": safe_float(row.get("avg_volume"), ndigits=2),
                }
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records_written += 1

    print("Saved to:", OUTPUT_PATH)
    print("Records written:", records_written)


if __name__ == "__main__":
    main()