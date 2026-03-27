# ============================================================
# run_analysis.py — HuggingFace 数据集分析 (一键运行)
# 数据集:
#   1. suchkow/twitter-sentiment-stock (Twitter 推文情感)
#   2. tablegpt/AppleStockData2025 (Apple 股价数据)
# ============================================================

import os, sys, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
ANALYSIS = os.path.join(BASE, "analysis")
FIGURES = os.path.join(BASE, "figures")
for d in [DATA, ANALYSIS, FIGURES]:
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


# ============================
# STEP 1: Download datasets
# ============================
def download():
    tw_path = os.path.join(DATA, "twitter_aapl.csv")
    st_path = os.path.join(DATA, "apple_stock.csv")

    if os.path.exists(tw_path) and os.path.exists(st_path):
        print("[1] Data already exists, skipping download.")
        return

    from datasets import load_dataset

    if not os.path.exists(tw_path):
        print("[1] Downloading twitter-sentiment-stock ...")
        ds = load_dataset("suchkow/twitter-sentiment-stock", split="train")
        df = ds.to_pandas()
        df_aapl = df[df["Ticker"] == "AAPL"].copy()
        df_aapl.to_csv(tw_path, index=False, encoding="utf-8-sig")
        print(f"    AAPL tweets: {len(df_aapl)}, saved to {tw_path}")
    else:
        print("[1] Twitter data exists.")

    if not os.path.exists(st_path):
        print("[1] Downloading AppleStockData2025 ...")
        ds2 = load_dataset("tablegpt/AppleStockData2025", split="train")
        df2 = ds2.to_pandas()
        if "Unnamed: 0" in df2.columns:
            df2 = df2.rename(columns={"Unnamed: 0": "Date"})
        df2.to_csv(st_path, index=False, encoding="utf-8-sig")
        print(f"    Stock rows: {len(df2)}, saved to {st_path}")
    else:
        print("[1] Stock data exists.")

    print("[1] ✅ Data ready.\n")


# ============================
# STEP 2: Sentiment Analysis
# ============================
def sentiment_analysis():
    print("[2] Running sentiment analysis on AAPL tweets ...")
    out_path = os.path.join(ANALYSIS, "sentiment_results.csv")

    df = pd.read_csv(os.path.join(DATA, "twitter_aapl.csv"))
    print(f"    Total tweets: {len(df)}")
    df = df.dropna(subset=["Tweet"])
    df["Tweet"] = df["Tweet"].astype(str)

    # VADER
    vader = SentimentIntensityAnalyzer()
    print("    Running VADER ...")
    vader_scores = df["Tweet"].apply(lambda t: vader.polarity_scores(t))
    df["vader_compound"] = vader_scores.apply(lambda s: s["compound"])
    df["vader_pos"] = vader_scores.apply(lambda s: s["pos"])
    df["vader_neu"] = vader_scores.apply(lambda s: s["neu"])
    df["vader_neg"] = vader_scores.apply(lambda s: s["neg"])

    # TextBlob
    print("    Running TextBlob ...")
    df["textblob_polarity"] = df["Tweet"].apply(lambda t: TextBlob(t).sentiment.polarity)
    df["textblob_subjectivity"] = df["Tweet"].apply(lambda t: TextBlob(t).sentiment.subjectivity)

    # Label
    df["sentiment_label"] = df["vader_compound"].apply(
        lambda x: "positive" if x > 0.05 else ("negative" if x < -0.05 else "neutral")
    )

    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"    Sentiment distribution: {df['sentiment_label'].value_counts().to_dict()}")
    print(f"    ✅ Saved: {out_path}\n")
    return df


# ============================
# STEP 3: Merge & Correlation
# ============================
def correlation_analysis(sent_df):
    print("[3] Running correlation analysis ...")

    # Load stock data
    stock = pd.read_csv(os.path.join(DATA, "apple_stock.csv"))
    if "Unnamed: 0" in stock.columns:
        stock = stock.rename(columns={"Unnamed: 0": "Date"})
    stock["Date"] = pd.to_datetime(stock["Date"])
    stock = stock.sort_values("Date")

    # Close column
    close_col = "Close" if "Close" in stock.columns else "close"
    stock = stock[["Date", close_col]].rename(columns={close_col: "close"})
    stock["next_close"] = stock["close"].shift(-1)
    stock = stock.dropna(subset=["next_close"])
    stock["price_change"] = (stock["next_close"] > stock["close"]).astype(int)

    # Prepare tweet dates
    sent_df["Date"] = pd.to_datetime(sent_df["Date"], errors="coerce")
    sent_df = sent_df.dropna(subset=["Date"])
    sent_df = sent_df.sort_values("Date")
    stock = stock.sort_values("Date")

    # Normalize to same resolution
    sent_df["Date"] = sent_df["Date"].astype("datetime64[ns]")
    stock["Date"] = stock["Date"].astype("datetime64[ns]")

    # merge_asof
    merged = pd.merge_asof(sent_df, stock, on="Date", direction="backward")
    merged = merged.dropna(subset=["close", "price_change"])
    print(f"    Merged records: {len(merged)}")

    # Save merged
    merged.to_csv(os.path.join(ANALYSIS, "correlation_merged.csv"), index=False, encoding="utf-8-sig")

    # Weekly Pearson
    merged["year_week"] = merged["Date"].dt.to_period("W")
    weekly = merged.groupby("year_week").agg(
        sentiment=("vader_compound", "mean"),
        close_mean=("close", "mean"),
        count=("vader_compound", "size"),
    ).reset_index()
    weekly = weekly[weekly["count"] >= 3]

    if len(weekly) >= 5:
        r, p = stats.pearsonr(weekly["sentiment"], weekly["close_mean"])
        rho, p_s = stats.spearmanr(weekly["sentiment"], weekly["close_mean"])
    else:
        r, p, rho, p_s = 0, 1, 0, 1

    results = {
        "pearson_r": round(r, 4), "pearson_p": round(p, 6),
        "spearman_rho": round(rho, 4), "spearman_p": round(p_s, 6),
        "n_weeks": len(weekly), "n_tweets": len(merged),
    }
    with open(os.path.join(ANALYSIS, "correlation_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"    Pearson r  = {r:.4f} (p={p:.6f})")
    print(f"    Spearman ρ = {rho:.4f} (p={p_s:.6f})")
    print(f"    Weeks used = {len(weekly)}")
    print(f"    ✅ Saved correlation_results.json\n")

    return merged, results, weekly


# ============================
# STEP 4: ML Models
# ============================
def ml_models(merged):
    print("[4] Training ML models ...")

    feat_cols = [c for c in ["vader_compound", "textblob_polarity", "textblob_subjectivity"] if c in merged.columns]
    ml = merged[feat_cols + ["price_change"]].dropna()
    X, y = ml[feat_cols], ml["price_change"]
    print(f"    Features: {feat_cols}, Samples: {len(X)} (Up={y.sum()}, Down={len(y)-y.sum()})")

    if len(X) < 100:
        print("    ⚠️ Too few samples, skipping ML")
        return pd.DataFrame()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "GBDT": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False,
                                           eval_metric="logloss", verbosity=0)

    rows = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        yp = model.predict(Xte)
        yprob = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else yp
        acc = accuracy_score(yte, yp)
        try:
            auc = roc_auc_score(yte, yprob)
        except:
            auc = 0.0
        mf1 = f1_score(yte, yp, average="macro")
        rows.append({"model": name, "accuracy": round(acc, 4), "auc": round(auc, 4), "macro_f1": round(mf1, 4)})
        print(f"    {name:<22s} ACC={acc:.4f}  AUC={auc:.4f}  F1={mf1:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(ANALYSIS, "model_performance.csv"), index=False, encoding="utf-8-sig")
    print(f"    ✅ Saved model_performance.csv\n")
    return res


# ============================
# STEP 5: Visualizations
# ============================
def visualize(sent_df, merged, corr, weekly, ml_df):
    print("[5] Generating visualizations ...")

    # --- 5a: Sentiment Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(sent_df["vader_compound"], bins=50, color="#42A5F5", edgecolor="white", alpha=0.8)
    axes[0].set_title("VADER Compound Score Distribution", fontweight="bold")
    axes[0].set_xlabel("VADER Compound")
    axes[0].set_ylabel("Count")
    axes[0].axvline(x=0, color="red", linestyle="--", alpha=0.5)

    counts = sent_df["sentiment_label"].value_counts().reindex(["negative", "neutral", "positive"])
    axes[1].bar(counts.index, counts.values, color=["#EF5350", "#78909C", "#66BB6A"], edgecolor="white")
    axes[1].set_title("Sentiment Label Distribution", fontweight="bold")
    axes[1].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[1].text(i, v + 500, f"{v:,}", ha="center", fontsize=10)
    plt.suptitle("AAPL Twitter Sentiment Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "sentiment_distribution.png"), bbox_inches="tight")
    plt.close()
    print("    ✅ sentiment_distribution.png")

    # --- 5b: Sentiment vs Stock (dual axis + Pearson r) ---
    fig, ax1 = plt.subplots(figsize=(16, 8))
    weekly["date"] = weekly["year_week"].dt.to_timestamp()
    ax1.plot(weekly["date"], weekly["sentiment"], "o-", color="#2196F3", lw=2, ms=3, label="VADER Sentiment (weekly)")
    ax1.axhline(y=0, color="gray", ls=":", alpha=0.5)
    ax1.set_xlabel("Date", fontsize=13)
    ax1.set_ylabel("Sentiment Score", fontsize=13, color="#2196F3")
    ax1.tick_params(axis="y", labelcolor="#2196F3")

    ax2 = ax1.twinx()
    ax2.plot(weekly["date"], weekly["close_mean"], "-", color="#F44336", lw=2, label="AAPL Close (weekly)")
    ax2.set_ylabel("Stock Price (USD)", fontsize=13, color="#F44336")
    ax2.tick_params(axis="y", labelcolor="#F44336")

    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper left", fontsize=11)

    ax1.text(0.98, 0.02, f"Pearson r = {corr['pearson_r']}\n(p = {corr['pearson_p']})\nSpearman ρ = {corr['spearman_rho']}",
             transform=ax1.transAxes, fontsize=12, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8, ec="gray"))

    plt.title("Twitter Sentiment vs AAPL Stock Price", fontsize=15, fontweight="bold")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "sentiment_vs_stock.png"), bbox_inches="tight")
    plt.close()
    print("    ✅ sentiment_vs_stock.png")

    # --- 5c: Boxplot (price up vs down) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, col, title in [(axes[0], "vader_compound", "VADER"), (axes[1], "textblob_polarity", "TextBlob")]:
        if col not in merged.columns:
            continue
        d0 = merged[merged["price_change"] == 0][col]
        d1 = merged[merged["price_change"] == 1][col]
        bp = ax.boxplot([d0, d1], labels=["Price Down", "Price Up"], patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor("#FFCDD2")
        bp["boxes"][1].set_facecolor("#C8E6C9")
        ax.set_ylabel(f"{title} Score")
        ax.set_title(f"{title} Sentiment by Price Change", fontweight="bold")
        ax.axhline(y=0, color="gray", ls=":", alpha=0.5)
    plt.suptitle("Sentiment Distribution: Price Up vs Down — AAPL", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "sentiment_boxplot.png"), bbox_inches="tight")
    plt.close()
    print("    ✅ sentiment_boxplot.png")

    # --- 5d: Price change probability by sentiment ---
    if "sentiment_label" in merged.columns:
        grp = merged.groupby("sentiment_label").agg(prob=("price_change", "mean"), n=("price_change", "size"))
        grp = grp.reindex(["negative", "neutral", "positive"])
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#EF5350", "#78909C", "#66BB6A"]
        bars = ax.bar(grp.index, grp["prob"], color=colors, width=0.5, edgecolor="white")
        for b, n in zip(bars, grp["n"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{b.get_height():.3f}\n(n={int(n)})", ha="center", va="bottom", fontsize=11)
        ax.set_ylabel("Probability of Price Increase")
        ax.set_title("Price Increase Probability by Sentiment — AAPL", fontsize=14, fontweight="bold")
        ax.set_ylim(0, min(1.0, grp["prob"].max() + 0.1))
        ax.axhline(y=0.5, color="gray", ls="--", alpha=0.5, label="50% baseline")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES, "price_change_by_sentiment.png"), bbox_inches="tight")
        plt.close()
        print("    ✅ price_change_by_sentiment.png")

    # --- 5e: ML model comparison ---
    if not ml_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        metrics = ["accuracy", "auc", "macro_f1"]
        titles = ["Accuracy", "AUC", "Macro-F1"]
        colors = ["#42A5F5", "#66BB6A", "#FFA726", "#EF5350", "#AB47BC"]
        for ax, m, t in zip(axes, metrics, titles):
            bars = ax.bar(ml_df["model"], ml_df[m], color=colors[:len(ml_df)], width=0.6, edgecolor="white")
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2, b.get_height()+0.005, f"{b.get_height():.4f}", ha="center", fontsize=9)
            ax.set_ylabel(t)
            ax.set_title(t, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.tick_params(axis="x", rotation=30)
        plt.suptitle("ML Model Performance — AAPL (Twitter Sentiment)", fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES, "ml_model_comparison.png"), bbox_inches="tight")
        plt.close()
        print("    ✅ ml_model_comparison.png")

    print("[5] ✅ All charts saved.\n")


# ============================
# MAIN
# ============================
if __name__ == "__main__":
    print("=" * 60)
    print("HuggingFace Dataset Analysis — AAPL Twitter + Stock")
    print("=" * 60 + "\n")

    download()
    sent_df = sentiment_analysis()
    merged, corr, weekly = correlation_analysis(sent_df)
    ml_df = ml_models(merged)
    visualize(sent_df, merged, corr, weekly, ml_df)

    print("=" * 60)
    print("🎉 Analysis complete!")
    print(f"  Data:     {DATA}")
    print(f"  Analysis: {ANALYSIS}")
    print(f"  Figures:  {FIGURES}")
    print("=" * 60)
