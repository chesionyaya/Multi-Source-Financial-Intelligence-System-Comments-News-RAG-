# ============================================================
# run_pipeline.py — 一键运行分析流程
# 用法:
#   python run_pipeline.py --company apple
#   python run_pipeline.py --company samsung
#   python run_pipeline.py --company apple --skip-collect
#   python run_pipeline.py --company all --skip-collect
# ============================================================

import argparse
import subprocess
import sys
import os

import config
from utils import setup_logger

logger = setup_logger("Pipeline")

STEPS = [
    ("youtube_collector.py", "YouTube 数据收集 (自动过滤非英语)"),
    ("sentiment_analysis.py", "情感分析"),
    ("emotion_detection.py", "情绪检测"),
    ("topic_modeling.py", "主题建模"),
    ("visualize.py", "可视化生成"),
]


def run_step(script: str, company: str, description: str) -> bool:
    """运行单个脚本"""
    logger.info(f"\n{'='*60}")
    logger.info(f"[{company.upper()}] Step: {description} ({script})")
    logger.info(f"{'='*60}")

    cmd = [sys.executable, script, "--company", company]
    result = subprocess.run(cmd, cwd=config.PROJECT_DIR)

    if result.returncode != 0:
        logger.error(f"❌ {script} failed with exit code {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Apple/Samsung/Google Sentiment Analysis Pipeline")
    parser.add_argument(
        "--company", "-c",
        type=str,
        default=config.DEFAULT_COMPANY,
        help=f"Target company or 'all' (default: {config.DEFAULT_COMPANY}). "
             f"Available: {', '.join(list(config.COMPANIES.keys()) + ['all'])}",
    )
    parser.add_argument(
        "--skip-collect",
        action="store_true",
        help="Skip YouTube data collection (use existing data)",
    )
    parser.add_argument(
        "--skip-filter",
        action="store_true",
        help="Skip language filtering (use existing filtered data)",
    )
    args = parser.parse_args()

    # 确定要处理的公司
    if args.company.lower() == "all":
        companies = list(config.COMPANIES.keys())
    else:
        company = args.company.lower()
        if company not in config.COMPANIES:
            logger.error(f"Unknown company: '{args.company}'. Available: {list(config.COMPANIES.keys())}")
            sys.exit(1)
        companies = [company]

    logger.info(f"Pipeline starting for: {', '.join(c.upper() for c in companies)}")

    for company in companies:
        company_cfg = config.get_company_config(company)
        logger.info(f"\n{'#'*60}")
        logger.info(f"# Processing: {company_cfg['name']}")
        logger.info(f"{'#'*60}")

        for script, description in STEPS:
            # 跳过逻辑
            if script == "youtube_collector.py" and args.skip_collect:
                logger.info(f"  ⏭️ Skipping: {description}")
                continue
            if script == "filter_english.py" and args.skip_filter:
                logger.info(f"  ⏭️ Skipping: {description}")
                continue

            success = run_step(script, company, description)
            if not success:
                logger.error(f"Pipeline stopped at: {description}")
                sys.exit(1)

        logger.info(f"\n✅ Pipeline complete for: {company_cfg['name']}")
        logger.info(f"   Results: {config.get_company_analysis_dir(company)}")

    logger.info("\n🎉 All pipelines complete!")


if __name__ == "__main__":
    main()
