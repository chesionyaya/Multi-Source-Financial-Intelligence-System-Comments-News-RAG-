# ============================================================
# utils.py — 通用工具函数
# ============================================================

import os
import re
import logging
import pandas as pd
from datetime import datetime

import config


def setup_logger(name: str) -> logging.Logger:
    """配置并返回一个 Logger 实例"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def ensure_dir(path: str) -> None:
    """确保目录存在，不存在则创建"""
    os.makedirs(path, exist_ok=True)


def clean_text(text: str) -> str:
    """
    清洗文本：
    - 去除 URL
    - 去除 HTML 标签
    - 去除多余空白字符
    - 保留 emoji（情感分析可能需要）
    """
    if not text:
        return ""
    # 去除 URL
    text = re.sub(r"https?://\S+", "", text)
    # 去除 HTML 标签
    text = re.sub(r"<[^>]+>", "", text)
    # 去除多余空白
    text = re.sub(r"\s+", " ", text).strip()
    return text


def save_to_csv(data: list[dict], filepath: str) -> None:
    """将字典列表保存为 CSV 文件"""
    if not data:
        logging.warning(f"No data to save for {filepath}")
        return
    ensure_dir(os.path.dirname(filepath))
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    logging.info(f"Saved {len(df)} rows → {filepath}")


def timestamp_to_str(ts) -> str:
    """将 Unix 时间戳转为可读日期字符串"""
    try:
        return datetime.utcfromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OSError):
        return str(ts)


def is_within_date_range(date_str: str) -> bool:
    """检查日期字符串是否在配置的时间范围内"""
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        start = datetime.strptime(config.DATE_START, "%Y-%m-%d")
        end = datetime.strptime(config.DATE_END, "%Y-%m-%d")
        return start <= dt <= end
    except (ValueError, TypeError):
        return True  # 无法解析时默认保留
