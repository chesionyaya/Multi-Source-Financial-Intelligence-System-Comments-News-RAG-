import pandas as pd

# ===== 1. 读取数据 =====
sentiment_path = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/query_month_summary.csv"
stock_path = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/stock/aapl_stocks.csv"

sent_df = pd.read_csv(sentiment_path)
stock_df = pd.read_csv(stock_path)

print("Sentiment shape:", sent_df.shape)
print("Stock shape:", stock_df.shape)
print("Stock columns:", stock_df.columns.tolist())

# ===== 2. 处理股票时间 =====
stock_df["date"] = pd.to_datetime(stock_df["timestamp"], unit="ms", errors="coerce")
stock_df = stock_df.dropna(subset=["date"]).copy()

# 转成 year_month
stock_df["year_month"] = stock_df["date"].dt.to_period("M").astype(str)

# ===== 3. 按 month 聚合股票 =====
monthly_stock = (
    stock_df.sort_values("date")
    .groupby("year_month")
    .agg(
        month_open=("open", "first"),
        month_close=("close", "last"),
        month_high=("high", "max"),
        month_low=("low", "min"),
        avg_volume=("volume", "mean"),
        avg_vwap=("vwap", "mean"),
        trading_days=("date", "count")
    )
    .reset_index()
)

# 月收益率
monthly_stock["monthly_return"] = (
    monthly_stock["month_close"] - monthly_stock["month_open"]
) / monthly_stock["month_open"]

print("\nMonthly stock preview:")
print(monthly_stock.head())

# ===== 4. merge =====
merged = sent_df.merge(monthly_stock, on="year_month", how="left")

print("\nMerged shape:", merged.shape)
print(merged[["search_query", "year_month", "positive_ratio", "avg_vader_compound", "monthly_return"]].head())

# ===== 5. 保存 =====
output_path = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/sentiment_stock_merged.csv"
merged.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\nSaved to:", output_path)

# ===== 6. 简单相关性 =====
print("\nCorrelation results:")

if "positive_ratio" in merged.columns:
    print("positive_ratio vs monthly_return:",
          merged["positive_ratio"].corr(merged["monthly_return"]))

if "negative_ratio" in merged.columns:
    print("negative_ratio vs monthly_return:",
          merged["negative_ratio"].corr(merged["monthly_return"]))

if "avg_vader_compound" in merged.columns:
    print("avg_vader_compound vs monthly_return:",
          merged["avg_vader_compound"].corr(merged["monthly_return"]))

if "avg_textblob_polarity" in merged.columns:
    print("avg_textblob_polarity vs monthly_return:",
          merged["avg_textblob_polarity"].corr(merged["monthly_return"]))

if "avg_bert_score" in merged.columns:
    print("avg_bert_score vs monthly_return:",
          merged["avg_bert_score"].corr(merged["monthly_return"]))