# ============================================================
# topic_modeling.py — 主题建模脚本
# 使用 LDA (sklearn) + Sentence-BERT 聚类 (sklearn)
# ============================================================

import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# LDA (sklearn 替代 gensim，避免 scipy 兼容性问题)
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Sentence-BERT + 聚类
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

# 文本预处理
import nltk
from nltk.corpus import stopwords

import config
from utils import setup_logger, ensure_dir

logger = setup_logger("TopicModeling")

ANALYSIS_DIR = None  # Set dynamically per company

# 确保停用词下载
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)


class TopicModeler:
    """主题建模: LDA (sklearn) + SBERT 聚类"""

    def __init__(self, company_key: str = "apple", num_topics: int = 10, use_sbert: bool = True):
        self.company_key = company_key
        self.company_cfg = config.get_company_config(company_key)
        self.data_dir = config.get_company_data_dir(company_key)
        self.analysis_dir = config.get_company_analysis_dir(company_key)
        ensure_dir(self.analysis_dir)
        self.num_topics = num_topics
        self.use_sbert = use_sbert
        self.stop_words = list(stopwords.words("english"))
        # 添加一些高频但无意义的词
        self.stop_words.extend([
            "like", "get", "got", "one",
            "would", "also", "use", "really", "think", "much", "even",
            "still", "video", "good", "great", "best", "new", "make",
            "want", "need", "just", "know", "people", "thing", "look",
        ])
        logger.info(f"TopicModeler initialized for {self.company_cfg['name']} (num_topics={num_topics})")

    # --------------------------------------------------
    # LDA (sklearn)
    # --------------------------------------------------
    def run_lda(self, texts: list[str]) -> tuple[list[int], list[list[tuple]]]:
        """
        运行 LDA 主题模型 (sklearn 实现)。
        返回: (每条文本的主题ID列表, 每个主题的关键词列表)
        """
        logger.info("Running LDA topic modeling (sklearn)...")

        # 使用 CountVectorizer 构建词频矩阵
        vectorizer = CountVectorizer(
            max_features=5000,
            stop_words=self.stop_words,
            min_df=10,
            max_df=0.5,
            token_pattern=r"[a-zA-Z]{3,}",  # 只保留 3 个字母以上的词
        )
        doc_term_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        # 训练 LDA
        logger.info(f"  Training LDA with {self.num_topics} topics on {doc_term_matrix.shape[0]} docs, {doc_term_matrix.shape[1]} features...")
        lda_model = LatentDirichletAllocation(
            n_components=self.num_topics,
            random_state=42,
            max_iter=20,
            learning_method="online",
            n_jobs=-1,
        )
        doc_topic_dist = lda_model.fit_transform(doc_term_matrix)

        # 每条文本的主题 = 概率最高的主题
        topic_assignments = doc_topic_dist.argmax(axis=1).tolist()

        # 每个主题的关键词
        topic_keywords = []
        for topic_idx, topic_weights in enumerate(lda_model.components_):
            top_indices = topic_weights.argsort()[-10:][::-1]
            keywords = [(feature_names[i], float(topic_weights[i])) for i in top_indices]
            topic_keywords.append(keywords)

        logger.info("  LDA done.")
        return topic_assignments, topic_keywords

    # --------------------------------------------------
    # SBERT + KMeans 聚类
    # --------------------------------------------------
    def run_sbert_clustering(self, texts: list[str]) -> tuple[list[int], dict]:
        """
        使用 Sentence-BERT 嵌入 + KMeans 聚类做主题建模。
        返回: (每条文本的聚类ID, {cluster_id: 关键词列表})
        """
        logger.info("Running SBERT + KMeans topic modeling...")

        # 加载 Sentence-BERT
        logger.info("  Loading Sentence-BERT model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # 批量编码
        logger.info(f"  Encoding {len(texts)} texts...")
        embeddings = model.encode(
            texts, show_progress_bar=True, batch_size=64
        )

        # KMeans 聚类
        logger.info(f"  Clustering into {self.num_topics} topics...")
        kmeans = KMeans(n_clusters=self.num_topics, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)

        # 提取每个聚类的关键词 (用词频)
        logger.info("  Extracting topic keywords...")
        cluster_keywords = {}
        for cluster_id in range(self.num_topics):
            cluster_texts = [
                texts[i] for i in range(len(texts)) if cluster_labels[i] == cluster_id
            ]
            if not cluster_texts:
                cluster_keywords[cluster_id] = []
                continue

            vectorizer = CountVectorizer(
                max_features=1000,
                stop_words=self.stop_words,
                min_df=2,
                token_pattern=r"[a-zA-Z]{3,}",
            )
            try:
                X = vectorizer.fit_transform(cluster_texts)
                word_counts = X.sum(axis=0).A1
                vocab = vectorizer.get_feature_names_out()
                top_indices = word_counts.argsort()[-10:][::-1]
                cluster_keywords[cluster_id] = [
                    (vocab[i], int(word_counts[i])) for i in top_indices
                ]
            except ValueError:
                cluster_keywords[cluster_id] = []

        logger.info("  SBERT clustering done.")
        return cluster_labels.tolist(), cluster_keywords

    # --------------------------------------------------
    # 主流程
    # --------------------------------------------------
    def run(self) -> pd.DataFrame:
        """执行主题建模"""
        # 读取数据 (优先使用含分析结果的文件)
        emotion_path = os.path.join(self.analysis_dir, "emotion_results.csv")
        sentiment_path = os.path.join(self.analysis_dir, "sentiment_results.csv")
        raw_path = os.path.join(self.data_dir, "youtube_comments.csv")

        input_path = raw_path  # 默认
        for path in [emotion_path, sentiment_path]:
            if os.path.exists(path):
                input_path = path
                break

        logger.info(f"Reading data from: {input_path}")
        df = pd.read_csv(input_path)
        df = df.dropna(subset=["comment_text"])
        df["comment_text"] = df["comment_text"].astype(str)
        # 过滤太短的评论
        df = df[df["comment_text"].str.len() > 10].reset_index(drop=True)
        logger.info(f"Total comments for topic modeling: {len(df)}")

        texts = df["comment_text"].tolist()

        # --- LDA ---
        lda_topics, lda_keywords = self.run_lda(texts)
        df["lda_topic"] = lda_topics

        # 打印 LDA 主题
        logger.info("\n--- LDA Topics ---")
        for i, keywords in enumerate(lda_keywords):
            kw_str = ", ".join([f"{word}({prob:.1f})" for word, prob in keywords[:5]])
            logger.info(f"  Topic {i}: {kw_str}")

        # --- SBERT 聚类 ---
        if self.use_sbert:
            sbert_topics, sbert_keywords = self.run_sbert_clustering(texts)
            df["sbert_topic"] = sbert_topics

            logger.info("\n--- SBERT Cluster Topics ---")
            for cluster_id, keywords in sbert_keywords.items():
                kw_str = ", ".join([f"{word}({count})" for word, count in keywords[:5]])
                logger.info(f"  Cluster {cluster_id}: {kw_str}")

            # 保存主题关键词摘要
            summary_rows = []
            for i, keywords in enumerate(lda_keywords):
                summary_rows.append({
                    "method": "LDA",
                    "topic_id": i,
                    "keywords": ", ".join([w for w, _ in keywords[:10]]),
                })
            for cluster_id, keywords in sbert_keywords.items():
                summary_rows.append({
                    "method": "SBERT_KMeans",
                    "topic_id": cluster_id,
                    "keywords": ", ".join([w for w, _ in keywords[:10]]),
                })
            summary_df = pd.DataFrame(summary_rows)
            summary_path = os.path.join(self.analysis_dir, "topic_keywords_summary.csv")
            summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
            logger.info(f"\nTopic keywords summary saved to: {summary_path}")

        # 保存
        output_path = os.path.join(self.analysis_dir, "topic_results.csv")
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"\n✅ Topic modeling complete! Saved to: {output_path}")

        return df


# --------------------------------------------------
# 入口
# --------------------------------------------------
if __name__ == "__main__":
    company = config.parse_company_arg("Topic modeling")
    modeler = TopicModeler(company_key=company, num_topics=10, use_sbert=True)
    modeler.run()
