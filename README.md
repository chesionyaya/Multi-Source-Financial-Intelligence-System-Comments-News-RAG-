# Tech Sentiment vs. Reality Monitor

## Project Overview

This project aims to analyze the public sentiment surrounding controversial technology products (e.g., iPhone 16, Tesla Cybertruck, AI tools like ChatGPT) before and after their release, and establish a correlation with real-world stock market data. The core objective is to investigate whether fluctuations in user sentiment on social media (such as a surge in negative sentiment post-release) have a substantial impact on the short-term stock prices of the respective companies.

Key Features:
- **Multi-Source Data Integration**: Combines social media comment text with quantitative financial data.
- **Hybrid NLP Approach**: Utilizes both traditional lexicon-based analysis methods and modern deep learning natural language models (e.g., Hugging Face BERT).
- **Academic Rigor**: Employs different sentiment models (VADER vs TextBlob) and topic clustering algorithms (BERTopic vs LDA) to cross-validate the effectiveness of the results.

---

## Directory Structure

The code and data have been modularized as the project evolves:

```text
web intelligence/
├── code/
│   ├── Analysis/                   # Core code for data scraping and text analysis
│   │   ├── config.py               # Global configurations (API Keys, proxies, etc.)
│   │   ├── utils.py                # Common utility functions
│   │   ├── youtube_collector.py    # YouTube API data scraper
│   │   ├── filter_english.py       # Text preprocessing and non-English filtering
│   │   ├── sentiment_analysis.py   # Sentiment analysis (VADER, TextBlob)
│   │   ├── emotion_detection.py    # Specific emotion detection (NRCLex)
│   │   ├── topic_modeling.py       # Topic modeling (BERTopic, LDA)
│   │   ├── visualize.py            # Data visualization (sentiment vs stock charts)
│   │   ├── run_pipeline.py         # One-click execution script for the entire pipeline
│   │   └── hf_analysis/            # Advanced sentiment scoring using Hugging Face models
│   │
│   ├── Stocks_api/                 # Stock market data acquisition module
│   │   └── Stock_Api.py            # Fetches historical K-line data for multiple companies from Polygon (Massive API)
│   │
│   └── Stock/                      # Reserved for future stock prediction or financial indicator calculations
│
├── data/                           # All scraped data is categorized and stored here
│   ├── apple/                      # Stock and comment data for Apple (AAPL)
│   ├── alibaba/                    # Stock and comment data for Alibaba (BABA)
│   ├── microsoft/                  # Stock and comment data for Microsoft (MSFT)
│   ├── tesla/                      # Stock and comment data for Tesla (TSLA)
│   └── nvidia/                     # Stock and comment data for NVIDIA (NVDA)
│
├── Reference/                      # Project references and literature
├── .venv/                          # Python virtual environment
├── requirements.txt                # Project dependencies list
├── 项目介绍.txt                    # Original project requirements document
└── README.md                       # The document you are currently reading
```

---

## Core Technologies and Methodology

### 1. Data Acquisition Layer
- **YouTube API**: Scrapes comment data from review videos by top tech YouTubers (e.g., MKBHD, Linus Tech Tips). Located in `code/Analysis/youtube_collector.py`.
- **Polygon (Massive API)**: Fetches daily or minute-level stock price data for relevant companies over specific timeframes. Located in `code/Stocks_api/Stock_Api.py`.

### 2. Text Analysis Layer
- **Sentiment Analysis**:
  - `VADER`: Optimized for short social media text (including emojis, abbreviations, etc.).
  - `TextBlob`: Traditional rule-based sentiment polarity analysis.
- **Emotion Detection**:
  - `NRCLex`: Analyzes specific psychological emotions behind the comments (e.g., anger, anticipation, fear, trust).
- **Deep Learning Models**:
  - `Hugging Face (BERT)`: Identifies more accurate and advanced scoring dimensions (e.g., using `nlptown/bert-base-multilingual-uncased-sentiment`). Located in the `hf_analysis` module.
- **Topic Modeling**:
  - `BERTopic`: State-of-the-art dynamic topic extraction (identifies specific pain points like "battery life", "pricing", "AI features").
  - `LDA`: Used as a traditional baseline algorithm for comparison in the report.

### 3. Data Integration and Visualization
- **Cross-Comparison**: Aligns the sentiment time-series curves generated from text processing with the stock market's price-volume trends. Analyzes whether product "flops" or surges in negative public opinion correspond to abnormal market price fluctuations.
- Utilizes `matplotlib`, `seaborn`, or `plotly` in `visualize.py` to plot multi-dimensional comparative charts.

---

## Quick Start

### 1. Environment Setup
The project requires Python 3.11. Dependencies are listed in `requirements.txt`:
```bash
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```
*(Note: Fetching stock data requires the `massive` package, please ensure it is installed.)*

### 2. Configure API Keys
Before running the code, supply the necessary API keys in the configurations:
- **`code/Analysis/config.py`**: Configure YouTube API keys, etc.
- **`code/Stocks_api/Stock_Api.py`**: Configure the API Key used for the financial data source and the query time range.

### 3. Running the Pipeline
You can individually run specific modules to fetch data:
- Fetch **Stock Data**:
  ```bash
  python code/Stocks_api/Stock_Api.py
  ```
  *Downloaded CSV stock data will automatically be saved to the corresponding `data/<company_name>/stock/` folder.*

- Run the **Full Analysis Pipeline**:
  ```bash
  python code/Analysis/run_pipeline.py
  ```
