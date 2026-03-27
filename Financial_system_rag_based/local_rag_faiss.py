import json
import os
import pickle
import re
from typing import List, Dict, Any, Optional

import faiss
from sentence_transformers import SentenceTransformer


# ========= Paths =========
JSONL_PATH = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/query_month_chunks_with_stock.jsonl"

INDEX_DIR = "/src/Multi-Source Financial Intelligence System (Comments + News + RAG)/data/apple/analysis/rag_ready/faiss_index"
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "apple_rag.index")
METADATA_PATH = os.path.join(INDEX_DIR, "apple_rag_metadata.pkl")

# ========= Embedding model =========
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ========= Retrieval settings =========
MIN_COMMENTS = 5


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Skip bad JSON line {line_num}: {e}")
                continue

            if "id" not in item or "text" not in item:
                print(f"Skip line {line_num}: missing 'id' or 'text'")
                continue

            if "metadata" not in item:
                item["metadata"] = {}

            records.append(item)

    return records


def safe_int(value, default=0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def filter_records(records: List[Dict[str, Any]], min_comments: int = MIN_COMMENTS) -> List[Dict[str, Any]]:
    filtered = []

    for r in records:
        md = r.get("metadata", {})
        total_comments = safe_int(md.get("total_comments", 0), default=0)

        if total_comments >= min_comments:
            filtered.append(r)

    return filtered


def build_index():
    os.makedirs(INDEX_DIR, exist_ok=True)

    print("Loading JSONL...")
    records = load_jsonl(JSONL_PATH)
    print(f"Loaded {len(records)} raw records.")

    records = filter_records(records, min_comments=MIN_COMMENTS)
    print(f"Kept {len(records)} records after filtering min_comments >= {MIN_COMMENTS}")

    if not records:
        raise ValueError("No valid records found after filtering.")

    ids = [r["id"] for r in records]
    texts = [r["text"] for r in records]
    metadatas = [r.get("metadata", {}) for r in records]

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Encoding texts...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]

    print("Embedding shape:", embeddings.shape)

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX_PATH)

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(
            {
                "ids": ids,
                "texts": texts,
                "metadatas": metadatas,
                "model_name": MODEL_NAME,
            },
            f,
        )

    print("Saved FAISS index to:", FAISS_INDEX_PATH)
    print("Saved metadata to:", METADATA_PATH)


def load_index_and_data():
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    print("Loading FAISS index...")
    index = faiss.read_index(FAISS_INDEX_PATH)

    print("Loading metadata...")
    with open(METADATA_PATH, "rb") as f:
        data = pickle.load(f)

    model_name = data["model_name"]
    print("Loading embedding model:", model_name)
    model = SentenceTransformer(model_name)

    return index, data, model


def parse_question_filters(question: str) -> Dict[str, Optional[str]]:
    """
    Extract simple filters from the question.
    Currently supports:
    - year_month like 2024-06
    """
    year_month = None

    month_match = re.search(r"(20\d{2}-\d{2})", question)
    if month_match:
        year_month = month_match.group(1)

    return {
        "year_month": year_month
    }


def get_known_queries(data: Dict[str, Any]) -> List[str]:
    queries = set()

    for md in data["metadatas"]:
        q = md.get("search_query", "")
        if q:
            queries.add(q)

    return sorted(list(queries), key=len, reverse=True)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def match_query_from_question(question: str, known_queries: List[str]) -> Optional[str]:
    q_lower = normalize_text(question)

    for candidate in known_queries:
        candidate_norm = normalize_text(candidate)
        if candidate_norm in q_lower:
            return candidate

    return None


def exact_metadata_search(question: str) -> List[Dict[str, Any]]:
    """
    Exact metadata search should ONLY run if at least one valid filter is detected:
    - year_month
    - matched_query
    Otherwise return [] and let vector search handle it.
    """
    index, data, model = load_index_and_data()

    filters = parse_question_filters(question)
    target_month = filters["year_month"]

    known_queries = get_known_queries(data)
    matched_query = match_query_from_question(question, known_queries)

    # Critical fix:
    # If no usable filter is detected, do NOT do exact metadata search.
    if target_month is None and matched_query is None:
        return []

    results = []

    for i, md in enumerate(data["metadatas"]):
        ok = True

        if target_month is not None and md.get("year_month") != target_month:
            ok = False

        if matched_query is not None and md.get("search_query") != matched_query:
            ok = False

        if ok:
            results.append(
                {
                    "rank": len(results) + 1,
                    "score": 1.0,
                    "id": data["ids"][i],
                    "text": data["texts"][i],
                    "metadata": md,
                    "source": "exact_metadata_match",
                }
            )

    return results


def search(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Pure vector search.
    """
    index, data, model = load_index_and_data()

    query_emb = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append(
            {
                "rank": len(results) + 1,
                "score": float(score),
                "id": data["ids"][idx],
                "text": data["texts"][idx],
                "metadata": data["metadatas"][idx],
                "source": "vector_search",
            }
        )

    return results


def filtered_vector_search(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Strategy:
    1. Try exact metadata match first
    2. If found, return those results
    3. Otherwise, do vector search
    """
    exact_results = exact_metadata_search(question)

    if exact_results:
        return exact_results[:top_k]

    return search(question, top_k=top_k)


def pretty_print_result(item: Dict[str, Any], max_text_len: int = 2000):
    print(f"\n[RANK {item['rank']}] score={item['score']:.4f} | source={item.get('source', 'unknown')}")
    print(f"ID: {item['id']}")
    print("Metadata:", item["metadata"])
    print("-" * 80)
    print(item["text"][:max_text_len])
    print("-" * 80)


def ask(question: str, top_k: int = 5):
    results = filtered_vector_search(question, top_k=top_k)

    print("\n" + "=" * 80)
    print("QUESTION:")
    print(question)
    print("=" * 80)

    if not results:
        print("No results found.")
        return

    for item in results:
        pretty_print_result(item)


if __name__ == "__main__":
    # Build index once
    build_index()

    # Test questions
    ask("What was the reaction to Apple AI features in 2024-06?", top_k=3)
    ask("Which periods showed positive sentiment but negative stock return?", top_k=3)
    ask("Did sentiment align with stock movement for Apple Vision Pro discussions?", top_k=3)