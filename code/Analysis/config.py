# ============================================================
# config.py — 项目配置文件（多公司版本）
# ============================================================

import os
import argparse

# --------------------------------------------------
# 项目根目录 & 数据输出目录
# --------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# --------------------------------------------------
# 时间范围 (近 2 年)
# --------------------------------------------------
DATE_START = "2024-01-01"
DATE_END = "2026-03-01"

# --------------------------------------------------
# YouTube Data API v3
# --------------------------------------------------
YOUTUBE_API_KEY = "AIzaSyDMnJIaA1_qHXxcyr82bLvpjdxVVW_LcCI"  # ← 填入你的 YouTube API Key

# 每个关键词最多搜索多少个视频
YOUTUBE_MAX_VIDEOS_PER_QUERY = 20

# 每个视频最多抓取多少条评论
YOUTUBE_MAX_COMMENTS_PER_VIDEO = 500

# --------------------------------------------------
# 公司配置
# --------------------------------------------------
COMPANIES = {
    "apple": {
        "name": "Apple",
        "stock_ticker": "AAPL",
        "search_queries": [
            "Apple iPhone review",
            "Apple iPhone 16",
            "Apple iPhone 16 Pro",
            "Apple product launch",
            "iPhone 16 unboxing",
            "Apple AI features",
            "Apple Intelligence",
            "Apple Vision Pro review",
        ],
        "stock_file": "9.csv",
    },
    "alibaba": {
        "name": "Alibaba",
        "stock_ticker": "BABA",
        "search_queries": [
            "Alibaba stock analysis",
            "Alibaba Cloud AI",
            "Alibaba Qwen model",
            "Alibaba earnings report",
            "Alibaba business review",
            "Alibaba vs Amazon",
            "Alibaba restructuring",
            "Jack Ma Alibaba news",
        ],
        "stock_file": "BABA_stocks.csv",
    },
    "microsoft": {
        "name": "Microsoft",
        "stock_ticker": "MSFT",
        "search_queries": [
            "Microsoft Copilot review",
            "Microsoft AI features",
            "Microsoft Windows 11",
            "Microsoft Surface review",
            "Microsoft Azure AI",
            "Microsoft OpenAI partnership",
            "Microsoft earnings report",
            "Microsoft vs Google AI",
        ],
        "stock_file": "MSFT_stocks.csv",
    },
    "nvidia": {
        "name": "NVIDIA",
        "stock_ticker": "NVDA",
        "search_queries": [
            "NVIDIA GPU review",
            "NVIDIA RTX 5090",
            "NVIDIA RTX 5080",
            "NVIDIA AI chips",
            "NVIDIA stock analysis",
            "NVIDIA earnings report",
            "NVIDIA data center AI",
            "NVIDIA Jensen Huang",
        ],
        "stock_file": "NVDA_stocks.csv",
    },
    "tesla": {
        "name": "Tesla",
        "stock_ticker": "TSLA",
        "search_queries": [
            "Tesla review",
            "Tesla Model Y",
            "Tesla Cybertruck review",
            "Tesla self driving",
            "Tesla stock analysis",
            "Tesla earnings report",
            "Tesla FSD review",
            "Elon Musk Tesla news",
        ],
        "stock_file": "TSLA_stocks.csv",
    },
}

DEFAULT_COMPANY = "apple"

# --------------------------------------------------
# 日志级别
# --------------------------------------------------
LOG_LEVEL = "INFO"


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def get_company_config(company_key: str) -> dict:
    """获取指定公司的配置"""
    key = company_key.lower()
    if key not in COMPANIES:
        raise ValueError(f"Unknown company: '{company_key}'. Available: {list(COMPANIES.keys())}")
    return COMPANIES[key]


def get_company_data_dir(company_key: str) -> str:
    """获取公司的 YouTube 数据目录: data/{company}/youtube/"""
    return os.path.join(DATA_DIR, company_key.lower(), "youtube")


def get_company_analysis_dir(company_key: str) -> str:
    """获取公司的分析输出目录: data/{company}/analysis/"""
    return os.path.join(DATA_DIR, company_key.lower(), "analysis")


def get_company_stock_dir(company_key: str) -> str:
    """获取公司的股价数据目录: data/{company}/stock/"""
    return os.path.join(DATA_DIR, company_key.lower(), "stock")


def get_company_stock_path(company_key: str) -> str:
    """获取公司的股价 CSV 完整路径"""
    cfg = get_company_config(company_key)
    return os.path.join(get_company_stock_dir(company_key), cfg["stock_file"])


def parse_company_arg(description: str = "") -> str:
    """通用的 --company 参数解析"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--company", "-c",
        type=str,
        default=DEFAULT_COMPANY,
        choices=list(COMPANIES.keys()),
        help=f"Target company (default: {DEFAULT_COMPANY})",
    )
    args, _ = parser.parse_known_args()
    return args.company
