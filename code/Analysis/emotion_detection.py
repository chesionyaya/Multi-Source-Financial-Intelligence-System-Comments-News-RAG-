# ============================================================
# emotion_detection.py — 情绪检测脚本
# 使用 NRCLex 检测 8 种情绪维度
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from nrclex import NRCLex

import config
from utils import setup_logger, ensure_dir

logger = setup_logger("EmotionDetection")

ANALYSIS_DIR = None  # Set dynamically per company

# NRCLex 提供的情绪维度
EMOTION_CATEGORIES = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "sadness", "surprise", "trust",
    "positive", "negative",
]


class EmotionDetector:
    """NRCLex 情绪检测器"""

    def __init__(self, company_key: str = "apple"):
        self.company_key = company_key
        self.company_cfg = config.get_company_config(company_key)
        self.data_dir = config.get_company_data_dir(company_key)
        self.analysis_dir = config.get_company_analysis_dir(company_key)
        ensure_dir(self.analysis_dir)
        logger.info(f"EmotionDetector initialized for: {self.company_cfg['name']}")

    def detect_emotions(self, text: str) -> dict:
        """
        分析单条文本的情绪。
        返回各情绪维度的频率 (0~1)。
        """
        if not text or not isinstance(text, str) or len(text.strip()) == 0:
            return {emotion: 0.0 for emotion in EMOTION_CATEGORIES}

        try:
            emotion_obj = NRCLex(text)
            freq = emotion_obj.affect_frequencies
            return {
                emotion: freq.get(emotion, 0.0)
                for emotion in EMOTION_CATEGORIES
            }
        except Exception:
            return {emotion: 0.0 for emotion in EMOTION_CATEGORIES}

    def run(self) -> pd.DataFrame:
        """对所有评论执行情绪检测"""
        # 优先读取情感分析结果（包含已有的分析列）
        sentiment_path = os.path.join(self.analysis_dir, "sentiment_results.csv")
        raw_path = os.path.join(self.data_dir, "youtube_comments.csv")

        if os.path.exists(sentiment_path):
            input_path = sentiment_path
            logger.info("Using sentiment_results.csv as input (includes sentiment scores).")
        else:
            input_path = raw_path
            logger.info("Using raw youtube_comments.csv as input.")

        df = pd.read_csv(input_path)
        df = df.dropna(subset=["comment_text"])
        df["comment_text"] = df["comment_text"].astype(str)
        logger.info(f"Total comments to analyze: {len(df)}")

        # 批量情绪检测
        logger.info("Running NRCLex emotion detection...")
        emotion_results = []
        total = len(df)

        for i, text in enumerate(df["comment_text"]):
            result = self.detect_emotions(text)
            emotion_results.append(result)

            if (i + 1) % 5000 == 0:
                logger.info(f"  Progress: {i+1}/{total} ({(i+1)/total*100:.1f}%)")

        emotion_df = pd.DataFrame(emotion_results)

        # 添加前缀以区分列名
        emotion_df.columns = [f"emo_{col}" for col in emotion_df.columns]

        # 找出每条评论的主导情绪
        emo_cols = [c for c in emotion_df.columns if c not in ("emo_positive", "emo_negative")]
        emotion_df["dominant_emotion"] = emotion_df[emo_cols].idxmax(axis=1).str.replace("emo_", "")

        # 合并
        result_df = pd.concat([df.reset_index(drop=True), emotion_df], axis=1)

        # 保存
        output_path = os.path.join(self.analysis_dir, "emotion_results.csv")
        result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"\n✅ Emotion detection complete! Saved to: {output_path}")

        # 打印统计
        logger.info("\n--- Dominant Emotion Distribution ---")
        logger.info(result_df["dominant_emotion"].value_counts().to_string())

        logger.info("\n--- Average Emotion Scores ---")
        for col in [c for c in emotion_df.columns if c.startswith("emo_") and c not in ("emo_positive", "emo_negative")]:
            logger.info(f"  {col.replace('emo_', ''):>14s}: {emotion_df[col].mean():.4f}")

        return result_df


# --------------------------------------------------
# 入口
# --------------------------------------------------
if __name__ == "__main__":
    company = config.parse_company_arg("Emotion detection")
    detector = EmotionDetector(company)
    detector.run()
