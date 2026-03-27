# ============================================================
# sentiment_analysis.py — 情感分析脚本
# 使用 VADER, TextBlob, BERT 三种方法
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline, AutoTokenizer

import config
from utils import setup_logger, ensure_dir

logger = setup_logger("SentimentAnalysis")

ANALYSIS_DIR = None  # Set dynamically per company


class SentimentAnalyzer:
    """三合一情感分析器: VADER + TextBlob + BERT"""

    def __init__(self, company_key: str = "apple", use_bert: bool = True):
        self.company_key = company_key
        self.company_cfg = config.get_company_config(company_key)
        self.data_dir = config.get_company_data_dir(company_key)
        self.analysis_dir = config.get_company_analysis_dir(company_key)
        ensure_dir(self.analysis_dir)

        # VADER
        logger.info("Loading VADER...")
        self.vader = SentimentIntensityAnalyzer()

        # BERT (可选，因为模型较大需要下载)
        self.use_bert = use_bert
        self.bert_pipeline = None
        self.bert_tokenizer = None
        if use_bert:
            logger.info("Loading BERT sentiment model (this may take a moment)...")
            model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
            try:
                self.bert_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.bert_pipeline = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    tokenizer=self.bert_tokenizer,
                    device=-1,  # CPU
                )
                logger.info("BERT model loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load BERT model: {e}")
                logger.warning("Continuing without BERT.")
                self.use_bert = False

    # --------------------------------------------------
    # VADER 分析
    # --------------------------------------------------
    def analyze_vader(self, text: str) -> dict:
        """返回 VADER compound, pos, neu, neg 分数"""
        scores = self.vader.polarity_scores(text)
        return {
            "vader_compound": scores["compound"],
            "vader_pos": scores["pos"],
            "vader_neu": scores["neu"],
            "vader_neg": scores["neg"],
        }

    # --------------------------------------------------
    # TextBlob 分析
    # --------------------------------------------------
    def analyze_textblob(self, text: str) -> dict:
        """返回 TextBlob polarity (-1~1) 和 subjectivity (0~1)"""
        blob = TextBlob(text)
        return {
            "textblob_polarity": blob.sentiment.polarity,
            "textblob_subjectivity": blob.sentiment.subjectivity,
        }

    # --------------------------------------------------
    # BERT 分析
    # --------------------------------------------------
    def analyze_bert(self, text: str) -> dict:
        """返回 BERT 1-5 星评分"""
        if not self.use_bert or not self.bert_pipeline:
            return {"bert_score": None}
        try:
            # BERT 模型有 512 token 限制，截断长文本
            truncated = text[:512]
            result = self.bert_pipeline(truncated)[0]
            # label 格式为 "1 star" ~ "5 stars"
            star = int(result["label"].split()[0])
            return {"bert_score": star}
        except Exception:
            return {"bert_score": None}

    # --------------------------------------------------
    # 批量分析
    # --------------------------------------------------
    def analyze_batch_bert(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        """批量 BERT 分析，提高效率"""
        results = []
        if not self.use_bert or not self.bert_pipeline:
            return [{"bert_score": None}] * len(texts)

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # 截断长文本
            batch_truncated = [t[:512] if t else "" for t in batch]
            try:
                batch_results = self.bert_pipeline(batch_truncated)
                for r in batch_results:
                    star = int(r["label"].split()[0])
                    results.append({"bert_score": star})
            except Exception as e:
                logger.warning(f"BERT batch error: {e}")
                results.extend([{"bert_score": None}] * len(batch))

            if (i // batch_size) % 10 == 0 and i > 0:
                logger.info(f"  BERT progress: {i}/{len(texts)}")

        return results

    # --------------------------------------------------
    # 主流程
    # --------------------------------------------------
    def run(self) -> pd.DataFrame:
        """对所有评论执行三种情感分析"""
        input_path = os.path.join(self.data_dir, "youtube_comments.csv")
        output_path = os.path.join(self.analysis_dir, "sentiment_results.csv")

        logger.info(f"[{self.company_cfg['name']}] Reading data from: {input_path}")
        df = pd.read_csv(input_path)
        logger.info(f"Total comments: {len(df)}")

        # 过滤空评论
        df = df.dropna(subset=["comment_text"])
        df["comment_text"] = df["comment_text"].astype(str)

        # --- VADER ---
        logger.info("Running VADER sentiment analysis...")
        vader_results = df["comment_text"].apply(self.analyze_vader)
        vader_df = pd.DataFrame(vader_results.tolist())
        logger.info("  VADER done.")

        # --- TextBlob ---
        logger.info("Running TextBlob sentiment analysis...")
        textblob_results = df["comment_text"].apply(self.analyze_textblob)
        textblob_df = pd.DataFrame(textblob_results.tolist())
        logger.info("  TextBlob done.")

        # --- BERT (批量) ---
        logger.info("Running BERT sentiment analysis...")
        bert_results = self.analyze_batch_bert(df["comment_text"].tolist())
        bert_df = pd.DataFrame(bert_results)
        logger.info("  BERT done.")

        # 合并结果
        result_df = pd.concat(
            [df.reset_index(drop=True), vader_df, textblob_df, bert_df], axis=1
        )

        # 添加情感标签 (基于 VADER compound)
        result_df["sentiment_label"] = result_df["vader_compound"].apply(
            lambda x: "positive" if x >= 0.05 else ("negative" if x <= -0.05 else "neutral")
        )

        # 保存
        result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"\n✅ Sentiment analysis complete! Saved to: {output_path}")

        # 打印统计摘要
        logger.info("\n--- Sentiment Distribution (VADER) ---")
        logger.info(result_df["sentiment_label"].value_counts().to_string())
        logger.info(f"\nVADER mean compound: {result_df['vader_compound'].mean():.4f}")
        logger.info(f"TextBlob mean polarity: {result_df['textblob_polarity'].mean():.4f}")
        if self.use_bert:
            logger.info(f"BERT mean score: {result_df['bert_score'].mean():.2f}/5")

        return result_df


# --------------------------------------------------
# 入口
# --------------------------------------------------
if __name__ == "__main__":
    company = config.parse_company_arg("Sentiment analysis")
    analyzer = SentimentAnalyzer(company_key=company, use_bert=True)
    analyzer.run()
