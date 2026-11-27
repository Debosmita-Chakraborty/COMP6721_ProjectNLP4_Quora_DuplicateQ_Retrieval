from data_loader import load_dataset
from data_split import split_dataset

from pathlib import Path
from contextlib import redirect_stdout

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import numpy as np
import time
import json


# Output directory

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "results" / "baselines" / "tfidf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
corpus, queries, qrels = load_dataset("dev")

# 2. Split queries into development and validation sets
dev_queries, val_queries, dev_qrels, val_qrels = split_dataset(
    queries, qrels
)

# 3. Prepare corpus questions
corpus_ids = list(corpus.keys())
corpus_texts = [corpus[doc_id]["text"] for doc_id in corpus_ids]

# Map document IDs to their positions in the corpus
corpus_id_to_index = {
    doc_id: index for index, doc_id in enumerate(corpus_ids)
}

# 4. Convert corpus questions into TF-IDF vectors
vectorizer = TfidfVectorizer()

start_time = time.perf_counter()

corpus_vectors = vectorizer.fit_transform(corpus_texts)

indexing_time = time.perf_counter() - start_time

# 5. Retrieve the top K most similar questions

def retrieve(query, query_id, k=50):

    # Convert query into a TF-IDF vector
    query_vector = vectorizer.transform([query])

    # Calculate cosine similarity against the corpus
    scores = linear_kernel(query_vector, corpus_vectors)[0]

    # Exclude the query itself if it exists in the corpus
    if query_id in corpus_id_to_index:
        scores[corpus_id_to_index[query_id]] = -1

    # Find the top K results
    top_indices = np.argpartition(scores, -k)[-k:]

    # Sort results by similarity score
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    return [corpus_ids[index] for index in top_indices]


# 6. Evaluate retrieval performance

def evaluate(query_set, qrel_set):

    ks = [1, 5, 10, 20, 50]

    recalls = {k: [] for k in ks}
    reciprocal_ranks = []
    ndcgs = []
    latencies = []

    start_time = time.perf_counter()

    for query_id, query_text in query_set.items():

        relevant_docs = set(qrel_set.get(query_id, {}).keys())

        if not relevant_docs:
            continue

        # Retrieve the top 50 questions
        query_start = time.perf_counter()

        results = retrieve(query_text, query_id, k=50)

        latencies.append((time.perf_counter() - query_start) * 1000)

        # Calculate Recall@K
        for k in ks:
            relevant_found = len(set(results[:k]) & relevant_docs)
            recalls[k].append(relevant_found / len(relevant_docs))

        # Calculate MRR@10
        reciprocal_rank = 0

        for rank, doc_id in enumerate(results[:10], start=1):
            if doc_id in relevant_docs:
                reciprocal_rank = 1 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

        # Calculate nDCG@10
        dcg = sum(
            1 / np.log2(rank + 1)
            for rank, doc_id in enumerate(results[:10], start=1)
            if doc_id in relevant_docs
        )

        ideal = sum(
            1 / np.log2(rank + 1)
            for rank in range(1, min(len(relevant_docs), 10) + 1)
        )

        ndcgs.append(dcg / ideal)

    retrieval_time = time.perf_counter() - start_time

    # Store metrics
    metrics = {
        "queries_evaluated": len(reciprocal_ranks),
        "recall": {
            f"Recall@{k}": float(np.mean(recalls[k]))
            for k in ks
        },
        "MRR@10": float(np.mean(reciprocal_ranks)),
        "nDCG@10": float(np.mean(ndcgs)),
        "retrieval_time_seconds": retrieval_time,
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95))
    }

    # Print results
    print("Queries evaluated:", metrics["queries_evaluated"])

    for name, value in metrics["recall"].items():
        print(f"{name}: {value:.4f}")

    print(f"MRR@10: {metrics['MRR@10']:.4f}")
    print(f"nDCG@10: {metrics['nDCG@10']:.4f}")

    print("Retrieval time:", round(retrieval_time, 2), "seconds")

    print(
        "Single-query latency (mean / p95):",
        round(metrics["mean_latency_ms"], 2), "/",
        round(metrics["p95_latency_ms"], 2), "ms"
    )

    return metrics


# 7. Inspect an example query

def inspect_query(query_id, k=10):

    query_text = queries[query_id]

    # Get the top K retrieved questions
    results = retrieve(query_text, query_id, k)

    # Display the original query
    print("\n" + "=" * 80)
    print("ORIGINAL QUERY:")
    print(query_text)

    print("\nTOP", k, "RETRIEVED QUESTIONS:")

    query_vector = vectorizer.transform([query_text])
    scores = linear_kernel(query_vector, corpus_vectors)[0]

    for rank, doc_id in enumerate(results, start=1):

        index = corpus_id_to_index[doc_id]
        score = scores[index]

        print("\nRank:", rank)
        print("Similarity:", round(float(score), 4))
        print("Question:", corpus[doc_id]["text"])

        if doc_id in qrels.get(query_id, {}):
            print("Known relevant match: YES")
        else:
            print("Known relevant match: NO")


# 8. Save evaluation results

output_file = OUTPUT_DIR / "tfidf_results.txt"

with open(output_file, "w", encoding="utf-8") as f:

    with redirect_stdout(f):

        print("TF-IDF RETRIEVAL EXPERIMENT")
        print("=" * 80)

        print("Indexing time:", round(indexing_time, 2), "seconds")

        print("\n--- Development Results ---")
        dev_metrics = evaluate(dev_queries, dev_qrels)

        print("\n--- Validation Results ---")
        val_metrics = evaluate(val_queries, val_qrels)

        print("\n--- Example Retrieved Questions ---")

        example_query_id = next(iter(dev_queries))
        inspect_query(example_query_id)


# 9. Save structured metrics separately

metrics_file = OUTPUT_DIR / "tfidf_metrics.json"

with open(metrics_file, "w", encoding="utf-8") as f:

    json.dump({
        "model": "TF-IDF",
        "method": "TfidfVectorizer",
        "indexing_time_seconds": indexing_time,
        "development": dev_metrics,
        "validation": val_metrics
    }, f, indent=4)


print("TF-IDF results saved to:", output_file)
print("TF-IDF metrics saved to:", metrics_file)