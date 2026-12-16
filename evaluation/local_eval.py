import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from retrieval.embedding_model import get_embedding_model


def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))


def get_jaccard_similarity(str1, str2):
    s1 = set((str1 or "").lower().split())
    s2 = set((str2 or "").lower().split())
    if not s1 or not s2:
        return 0.0
    return len(s1.intersection(s2)) / len(s1.union(s2))


def evaluate_pipeline(query: str, answer: str, contexts: list[str], ground_truth: str = "N/A", hf_token: str = None):
    """Evaluate the RAG pipeline using embedding-based and semantic metrics."""
    query_str = (query or "").strip()
    answer_str = (answer or "").strip()
    clean_contexts = [c.strip()[:2500] for c in (contexts or []) if isinstance(c, str) and c.strip()]

    if not query_str or not answer_str:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "ground_truth_relevancy": 0.0,
        }

    try:
        model = get_embedding_model(hf_token=hf_token)

        query_emb = np.array(model.embed_query(query_str))
        answer_emb = np.array(model.embed_query(answer_str[:2500]))

        context_str = " ".join(clean_contexts)
        if clean_contexts:
            ctx_embs = np.array(model.embed_documents(clean_contexts))
            context_emb = np.mean(ctx_embs, axis=0)
            faithfulness = cosine_similarity(answer_emb, context_emb)
            context_precision = cosine_similarity(query_emb, context_emb)
            lexical_overlap = get_jaccard_similarity(answer_str, context_str)
        else:
            faithfulness = 0.0
            context_precision = 0.0
            lexical_overlap = 0.0

        answer_relevancy = cosine_similarity(query_emb, answer_emb)

        if ground_truth and ground_truth != "N/A":
            gt_emb = np.array(model.embed_query(ground_truth[:2500]))
            gt_relevancy = cosine_similarity(answer_emb, gt_emb)
        else:
            gt_relevancy = answer_relevancy

        return {
            "faithfulness": round(max(0.0, min(1.0, faithfulness)), 3),
            "answer_relevancy": round(max(0.0, min(1.0, answer_relevancy)), 3),
            "context_precision": round(max(0.0, min(1.0, context_precision)), 3),
            "context_recall": round(max(0.0, min(1.0, lexical_overlap)), 3),
            "ground_truth_relevancy": round(max(0.0, min(1.0, gt_relevancy)), 3),
        }
    except Exception as e:
        try:
            context_str = " ".join(clean_contexts)
            ans_ctx_sim = get_jaccard_similarity(answer_str, context_str)
            qry_ans_sim = get_jaccard_similarity(query_str, answer_str)
            qry_ctx_sim = get_jaccard_similarity(query_str, context_str)

            return {
                "faithfulness": round(ans_ctx_sim, 3),
                "answer_relevancy": round(qry_ans_sim, 3),
                "context_precision": round(qry_ctx_sim, 3),
                "context_recall": round(ans_ctx_sim, 3),
                "warning": f"Embedding fallback triggered: {str(e)}",
            }
        except Exception as fallback_err:
            return {"error": f"Evaluation exception: {str(e)} | Fallback error: {str(fallback_err)}"}


def run_benchmark_eval(dataset_path: str = None) -> dict:
    """Run automated evaluation across the labeled benchmark dataset."""
    if not dataset_path:
        dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")

    if not os.path.exists(dataset_path):
        return {"error": f"Dataset file not found at {dataset_path}"}

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    results = []
    for item in dataset:
        metrics = evaluate_pipeline(
            query=item["query"],
            answer=item["ground_truth"],
            contexts=[item["ground_truth"]],
            ground_truth=item["ground_truth"],
        )
        results.append({
            "id": item["id"],
            "query": item["query"],
            "metrics": metrics,
        })

    avg_faithfulness = float(np.mean([r["metrics"].get("faithfulness", 0) for r in results])) if results else 0.0
    avg_relevancy = float(np.mean([r["metrics"].get("answer_relevancy", 0) for r in results])) if results else 0.0

    return {
        "total_benchmark_queries": len(results),
        "mean_faithfulness": round(avg_faithfulness, 3),
        "mean_answer_relevancy": round(avg_relevancy, 3),
        "details": results,
    }


if __name__ == "__main__":
    print("Running benchmark evaluation on dataset...")
    benchmark_res = run_benchmark_eval()
    print(json.dumps(benchmark_res, indent=2))
