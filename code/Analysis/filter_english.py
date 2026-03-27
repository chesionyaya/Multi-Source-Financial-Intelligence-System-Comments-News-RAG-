# ============================================================
# filter_english.py — 过滤非英语评论
# 使用 langdetect 检测语言，仅保留英语评论
# ============================================================

import os
import pandas as pd
from langdetect import detect, LangDetectException

import config
from utils import setup_logger

logger = setup_logger("LanguageFilter")


def detect_language(text: str) -> str:
    """检测文本语言，返回语言代码 (如 'en', 'es', 'hi')"""
    if not text or not isinstance(text, str) or len(text.strip()) < 5:
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def filter_english_comments(company_key: str = "apple"):
    """过滤原始 YouTube 评论，仅保留英语评论"""
    data_dir = config.get_company_data_dir(company_key)
    company_cfg = config.get_company_config(company_key)
    input_path = os.path.join(data_dir, "youtube_comments.csv")
    backup_path = os.path.join(data_dir, "youtube_comments_all_languages.csv")
    output_path = input_path  # 覆盖原文件

    logger.info(f"Reading: {input_path}")
    df = pd.read_csv(input_path)
    original_count = len(df)
    logger.info(f"Total comments: {original_count}")

    # 备份原始文件
    if not os.path.exists(backup_path):
        df.to_csv(backup_path, index=False, encoding="utf-8-sig")
        logger.info(f"Backup saved: {backup_path}")

    # 检测语言
    logger.info("Detecting languages (this may take a few minutes)...")
    df["lang"] = df["comment_text"].astype(str).apply(detect_language)

    # 统计语言分布
    lang_dist = df["lang"].value_counts()
    logger.info("\n--- Language Distribution ---")
    logger.info(lang_dist.head(15).to_string())

    # 仅保留英语
    df_en = df[df["lang"] == "en"].drop(columns=["lang"]).reset_index(drop=True)
    filtered_count = len(df_en)

    logger.info(f"\nFiltered: {original_count} → {filtered_count} comments")
    logger.info(f"Removed: {original_count - filtered_count} non-English comments ({(original_count - filtered_count) / original_count * 100:.1f}%)")

    # 保存
    df_en.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"✅ {company_cfg['name']}: English-only comments saved to: {output_path}")

    return df_en


if __name__ == "__main__":
    company = config.parse_company_arg("Filter English comments")
    filter_english_comments(company)
