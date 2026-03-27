# ============================================================
# visualize.py — 可视化 & 股价关联分析脚本
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无 GUI 环境
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from wordcloud import WordCloud

import config
from utils import setup_logger, ensure_dir

logger = setup_logger("Visualize")

ANALYSIS_DIR = None  # Set dynamically per company
FIGURES_DIR = None  # Set dynamically per company

# 全局样式
plt.rcParams.update({
    "figure.figsize": (14, 7),
    "figure.dpi": 150,
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


class Visualizer:
    """分析结果可视化"""

    def __init__(self, company_key: str = "apple"):
        self.company_key = company_key
        self.company_cfg = config.get_company_config(company_key)
        self.data_dir = config.get_company_data_dir(company_key)
        self.analysis_dir = config.get_company_analysis_dir(company_key)
        self.figures_dir = os.path.join(self.analysis_dir, "figures")
        ensure_dir(self.figures_dir)
        self.company_name = self.company_cfg["name"]
        self.df = None
        logger.info(f"Visualizer initialized for: {self.company_name}")

    def load_data(self) -> pd.DataFrame:
        """加载最完整的分析结果"""
        for filename in ["topic_results.csv", "emotion_results.csv", "sentiment_results.csv"]:
            path = os.path.join(self.analysis_dir, filename)
            if os.path.exists(path):
                logger.info(f"Loading data from: {filename}")
                self.df = pd.read_csv(path)
                break
        else:
            # 退回到原始数据
            path = os.path.join(self.data_dir, "youtube_comments.csv")
            self.df = pd.read_csv(path)

        # 解析日期
        self.df["comment_date"] = pd.to_datetime(self.df["comment_date"], errors="coerce")
        self.df["video_published_at"] = pd.to_datetime(
            self.df["video_published_at"], errors="coerce"
        )
        self.df = self.df.dropna(subset=["comment_date"])
        self.df["year_month"] = self.df["comment_date"].dt.to_period("M")
        self.df["year_week"] = self.df["comment_date"].dt.to_period("W")

        logger.info(f"Loaded {len(self.df)} comments.")
        return self.df

    # --------------------------------------------------
    # 1. 情感趋势图
    # --------------------------------------------------
    def plot_sentiment_trend(self) -> None:
        """按月聚合的情感分数时间序列"""
        if "vader_compound" not in self.df.columns:
            logger.warning("No sentiment data found. Skipping sentiment trend plot.")
            return

        logger.info("Plotting sentiment trend...")

        monthly = self.df.groupby("year_month").agg(
            vader_mean=("vader_compound", "mean"),
            textblob_mean=("textblob_polarity", "mean"),
            count=("vader_compound", "count"),
        ).reset_index()
        monthly["year_month"] = monthly["year_month"].dt.to_timestamp()

        fig, ax1 = plt.subplots(figsize=(14, 7))

        # 情感分数
        ax1.plot(monthly["year_month"], monthly["vader_mean"],
                 "o-", color="#2196F3", linewidth=2, label="VADER Compound", markersize=6)
        ax1.plot(monthly["year_month"], monthly["textblob_mean"],
                 "s--", color="#FF9800", linewidth=2, label="TextBlob Polarity", markersize=6)
        ax1.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
        ax1.set_xlabel("Date", fontsize=13)
        ax1.set_ylabel("Sentiment Score", fontsize=13, color="#333")
        ax1.legend(loc="upper left", fontsize=11)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)

        # 评论数量 (次轴)
        ax2 = ax1.twinx()
        ax2.bar(monthly["year_month"], monthly["count"],
                width=20, alpha=0.15, color="#9E9E9E", label="Comment Count")
        ax2.set_ylabel("Comment Count", fontsize=13, color="#999")
        ax2.legend(loc="upper right", fontsize=11)

        plt.title(f"Monthly Sentiment Trend — {self.company_name} YouTube Comments", fontsize=15, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "sentiment_trend.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 2. 情感分布对比图
    # --------------------------------------------------
    def plot_sentiment_distribution(self) -> None:
        """VADER vs TextBlob vs BERT 分布对比"""
        if "vader_compound" not in self.df.columns:
            return

        logger.info("Plotting sentiment distribution...")

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # VADER
        axes[0].hist(self.df["vader_compound"], bins=50, color="#2196F3", alpha=0.7, edgecolor="white")
        axes[0].set_title("VADER Compound Score", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Score (-1 to 1)")
        axes[0].axvline(x=0, color="red", linestyle="--", alpha=0.5)

        # TextBlob
        axes[1].hist(self.df["textblob_polarity"], bins=50, color="#FF9800", alpha=0.7, edgecolor="white")
        axes[1].set_title("TextBlob Polarity", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Polarity (-1 to 1)")
        axes[1].axvline(x=0, color="red", linestyle="--", alpha=0.5)

        # BERT
        if "bert_score" in self.df.columns and self.df["bert_score"].notna().any():
            self.df["bert_score"].dropna().astype(int).hist(
                bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                ax=axes[2], color="#4CAF50", alpha=0.7, edgecolor="white", rwidth=0.8
            )
            axes[2].set_title("BERT Star Rating", fontsize=13, fontweight="bold")
            axes[2].set_xlabel("Stars (1-5)")
            axes[2].set_xticks([1, 2, 3, 4, 5])
        else:
            axes[2].text(0.5, 0.5, "BERT data\nnot available",
                         ha="center", va="center", fontsize=14, color="gray",
                         transform=axes[2].transAxes)
            axes[2].set_title("BERT Star Rating", fontsize=13, fontweight="bold")

        plt.suptitle("Sentiment Score Distributions — Three Models Compared",
                      fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "sentiment_distribution.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 3. 情绪雷达图
    # --------------------------------------------------
    def plot_emotion_radar(self) -> None:
        """八维情绪雷达图"""
        emo_cols = [c for c in self.df.columns if c.startswith("emo_")
                    and c not in ("emo_positive", "emo_negative")]
        if not emo_cols:
            logger.warning("No emotion data found. Skipping radar plot.")
            return

        logger.info("Plotting emotion radar chart...")

        means = self.df[emo_cols].mean()
        labels = [c.replace("emo_", "").capitalize() for c in emo_cols]
        values = means.values.tolist()
        values += values[:1]  # 闭合

        angles = [n / len(labels) * 2 * np.pi for n in range(len(labels))]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        ax.plot(angles, values, "o-", linewidth=2, color="#E91E63")
        ax.fill(angles, values, alpha=0.2, color="#E91E63")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_title("Emotion Distribution — Average Across All Comments",
                      fontsize=14, fontweight="bold", pad=20)
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "emotion_radar.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 4. 情绪趋势图
    # --------------------------------------------------
    def plot_emotion_trend(self) -> None:
        """按月聚合的情绪趋势"""
        emo_cols = [c for c in self.df.columns if c.startswith("emo_")
                    and c not in ("emo_positive", "emo_negative")]
        if not emo_cols:
            return

        logger.info("Plotting emotion trend...")

        monthly = self.df.groupby("year_month")[emo_cols].mean().reset_index()
        monthly["year_month"] = monthly["year_month"].dt.to_timestamp()

        colors = ["#F44336", "#FF9800", "#795548", "#607D8B",
                  "#4CAF50", "#2196F3", "#9C27B0", "#009688"]

        fig, ax = plt.subplots(figsize=(14, 7))
        for col, color in zip(emo_cols, colors):
            label = col.replace("emo_", "").capitalize()
            ax.plot(monthly["year_month"], monthly[col], "o-",
                    label=label, color=color, linewidth=1.5, markersize=4)

        ax.set_xlabel("Date", fontsize=13)
        ax.set_ylabel("Average Emotion Score", fontsize=13)
        ax.legend(loc="upper left", fontsize=10, ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        plt.title(f"Monthly Emotion Trends — {self.company_name} YouTube Comments",
                  fontsize=15, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "emotion_trend.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 5. 主题词云
    # --------------------------------------------------
    def plot_topic_wordclouds(self) -> None:
        """每个主题的词云"""
        topic_col = None
        for col in ["sbert_topic", "lda_topic"]:
            if col in self.df.columns:
                topic_col = col
                break

        if not topic_col:
            logger.warning("No topic data found. Skipping wordcloud.")
            return

        logger.info(f"Plotting topic wordclouds ({topic_col})...")

        topics = self.df[topic_col].dropna().unique()
        n_topics = min(len(topics), 10)

        cols = 5
        rows = (n_topics + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        for idx, topic_id in enumerate(sorted(topics)[:n_topics]):
            row, col = idx // cols, idx % cols
            topic_texts = self.df[self.df[topic_col] == topic_id]["comment_text"]
            all_text = " ".join(topic_texts.dropna().astype(str))

            wc = WordCloud(
                width=400, height=300,
                background_color="white",
                max_words=50,
                colormap="viridis",
            ).generate(all_text if all_text.strip() else "empty")

            axes[row, col].imshow(wc, interpolation="bilinear")
            axes[row, col].set_title(f"Topic {int(topic_id)}", fontsize=12, fontweight="bold")
            axes[row, col].axis("off")

        # 隐藏多余的子图
        for idx in range(n_topics, rows * cols):
            row, col = idx // cols, idx % cols
            axes[row, col].axis("off")

        plt.suptitle(f"Topic Wordclouds ({topic_col.upper().replace('_', ' ')})",
                     fontsize=15, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "topic_wordclouds.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 6. 主题分布图
    # --------------------------------------------------
    def plot_topic_distribution(self) -> None:
        """主题占比柱状图"""
        topic_col = None
        for col in ["sbert_topic", "lda_topic"]:
            if col in self.df.columns:
                topic_col = col
                break

        if not topic_col:
            return

        logger.info("Plotting topic distribution...")

        topic_counts = self.df[topic_col].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(
            topic_counts.index.astype(int),
            topic_counts.values,
            color=plt.cm.Set3(np.linspace(0, 1, len(topic_counts))),
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xlabel("Topic ID", fontsize=13)
        ax.set_ylabel("Number of Comments", fontsize=13)
        ax.set_xticks(topic_counts.index.astype(int))
        plt.title("Topic Distribution — Comment Count per Topic",
                  fontsize=15, fontweight="bold")

        # 在柱顶标注数字
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 50,
                    f"{int(height)}", ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        path = os.path.join(self.figures_dir, "topic_distribution.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 7. 情感 vs 股价 (需要股价数据)
    # --------------------------------------------------
    def plot_sentiment_vs_stock(self, stock_csv_path: str = None) -> None:
        """
        双 Y 轴: 情感分数 vs 股价。
        如果没有股价数据则跳过。
        """
        stock_dir = config.get_company_stock_dir(self.company_key)
        if stock_csv_path is None:
            # 尝试多种文件名
            stock_file = self.company_cfg.get("stock_file", "")
            candidates = [stock_file, "stock.csv"] if stock_file else ["stock.csv"]
            for name in candidates:
                candidate = os.path.join(stock_dir, name)
                if os.path.exists(candidate):
                    stock_csv_path = candidate
                    break
            # 也搜索目录下所有 CSV
            if stock_csv_path is None and os.path.isdir(stock_dir):
                for f in os.listdir(stock_dir):
                    if f.endswith(".csv"):
                        stock_csv_path = os.path.join(stock_dir, f)
                        break

        if stock_csv_path is None or not os.path.exists(stock_csv_path):
            logger.info("No stock price data found. Skipping sentiment vs stock plot.")
            logger.info(f"  (Searched in: {stock_dir})")
            return

        if "vader_compound" not in self.df.columns:
            return

        logger.info(f"Plotting sentiment vs stock price using: {os.path.basename(stock_csv_path)}")

        # 读取股价数据
        stock_df = pd.read_csv(stock_csv_path)

        # 识别日期列 — 支持 "date" 列 或 "timestamp" (Unix ms) 列
        date_col = None
        price_col = None
        for col in stock_df.columns:
            col_lower = col.lower()
            if col_lower == "date":
                date_col = col
            elif col_lower == "timestamp" and date_col is None:
                date_col = col
            if col_lower == "close":
                price_col = col
            elif (col_lower == "price" or col_lower == "adj close") and price_col is None:
                price_col = col

        if not date_col or not price_col:
            logger.warning(f"Cannot identify date/price columns. Columns found: {list(stock_df.columns)}")
            return

        # 解析日期: 如果是 timestamp 列 (Unix ms)，转换为 datetime
        if date_col.lower() == "timestamp":
            stock_df["date"] = pd.to_datetime(stock_df[date_col], unit="ms")
            date_col = "date"
        else:
            stock_df[date_col] = pd.to_datetime(stock_df[date_col])

        stock_df = stock_df.sort_values(date_col)
        logger.info(f"  Stock data range: {stock_df[date_col].min().strftime('%Y-%m-%d')} → {stock_df[date_col].max().strftime('%Y-%m-%d')} ({len(stock_df)} trading days)")

        # 按周聚合情感数据
        weekly_sentiment = self.df.groupby("year_week").agg(
            vader_mean=("vader_compound", "mean"),
        ).reset_index()
        weekly_sentiment["date"] = weekly_sentiment["year_week"].dt.to_timestamp()

        # 按周聚合股价数据（取该周收盘价的均值）
        stock_df["year_week"] = stock_df[date_col].dt.to_period("W")
        weekly_stock = stock_df.groupby("year_week").agg(
            close_mean=(price_col, "mean"),
        ).reset_index()
        weekly_stock["date"] = weekly_stock["year_week"].dt.to_timestamp()

        # 绘图
        fig, ax1 = plt.subplots(figsize=(16, 8))

        # 情感分数
        ax1.plot(weekly_sentiment["date"], weekly_sentiment["vader_mean"],
                 "o-", color="#2196F3", linewidth=2, markersize=4, label="VADER Sentiment (weekly avg)")
        ax1.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
        ax1.set_xlabel("Date", fontsize=13)
        ax1.set_ylabel("Sentiment Score", fontsize=13, color="#2196F3")
        ax1.tick_params(axis="y", labelcolor="#2196F3")

        # 股价 (次轴) — 也按周聚合使两条线对齐
        ax2 = ax1.twinx()
        ticker = self.company_cfg.get('stock_ticker', self.company_name)
        ax2.plot(weekly_stock["date"], weekly_stock["close_mean"],
                 "-", color="#F44336", linewidth=2, label=f"{ticker} Close Price (weekly avg)")
        ax2.set_ylabel("Stock Price (USD)", fontsize=13, color="#F44336")
        ax2.tick_params(axis="y", labelcolor="#F44336")

        # 图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=11)

        plt.title(f"YouTube Sentiment vs {ticker} Stock Price",
                  fontsize=15, fontweight="bold")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "sentiment_vs_stock.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 8. 三种情感模型对比散点图
    # --------------------------------------------------
    def plot_model_comparison(self) -> None:
        """VADER vs TextBlob vs BERT 散点对比"""
        if "vader_compound" not in self.df.columns:
            return

        logger.info("Plotting model comparison...")

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # VADER vs TextBlob
        sample = self.df.sample(min(3000, len(self.df)), random_state=42)
        axes[0].scatter(sample["vader_compound"], sample["textblob_polarity"],
                       alpha=0.15, s=10, c="#2196F3")
        axes[0].set_xlabel("VADER Compound", fontsize=12)
        axes[0].set_ylabel("TextBlob Polarity", fontsize=12)
        axes[0].set_title("VADER vs TextBlob", fontsize=13, fontweight="bold")
        axes[0].plot([-1, 1], [-1, 1], "r--", alpha=0.3)

        # VADER vs BERT
        if "bert_score" in self.df.columns and self.df["bert_score"].notna().any():
            bert_sample = sample.dropna(subset=["bert_score"])
            axes[1].scatter(bert_sample["vader_compound"], bert_sample["bert_score"],
                           alpha=0.15, s=10, c="#4CAF50")
            axes[1].set_xlabel("VADER Compound", fontsize=12)
            axes[1].set_ylabel("BERT Score (1-5)", fontsize=12)
            axes[1].set_title("VADER vs BERT", fontsize=13, fontweight="bold")
        else:
            axes[1].text(0.5, 0.5, "BERT data\nnot available",
                         ha="center", va="center", fontsize=14, color="gray",
                         transform=axes[1].transAxes)
            axes[1].set_title("VADER vs BERT", fontsize=13, fontweight="bold")

        plt.suptitle("Sentiment Model Comparison", fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        path = os.path.join(self.figures_dir, "model_comparison.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {path}")

    # --------------------------------------------------
    # 主流程
    # --------------------------------------------------
    def run(self) -> None:
        """生成所有可视化图表"""
        self.load_data()

        logger.info("\n" + "=" * 60)
        logger.info("Generating visualizations...")
        logger.info("=" * 60)

        self.plot_sentiment_trend()
        self.plot_sentiment_distribution()
        self.plot_emotion_radar()
        self.plot_emotion_trend()
        self.plot_topic_wordclouds()
        self.plot_topic_distribution()
        self.plot_sentiment_vs_stock()
        self.plot_model_comparison()

        logger.info(f"\n✅ All visualizations for {self.company_name} saved to: {self.figures_dir}")


# --------------------------------------------------
# 入口
# --------------------------------------------------
if __name__ == "__main__":
    company = config.parse_company_arg("Visualization")
    viz = Visualizer(company)
    viz.run()
