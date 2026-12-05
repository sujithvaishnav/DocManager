"""Offline retrieval quality evaluation (Precision@K, Recall@K, MRR, nDCG@K)."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.search.embedder import Embedder, SentenceTransformerEmbedder
from app.search.hybrid_engine import SearchMode
from data.seed import seed_database

DEFAULT_BENCHMARK_FILE = Path(__file__).resolve().parent / "benchmark_queries.json"


@dataclass(frozen=True, slots=True)
class QueryEvalResult:
    """Evaluation metrics for a single labeled positive query."""

    query_id: str
    query: str
    query_type: str
    scenario: str
    retrieved_names: list[str]
    precision_at_1: float
    precision_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Aggregate IR evaluation report across positive and negative benchmark queries."""

    mode: SearchMode
    per_query: list[QueryEvalResult]
    mean_precision_at_1: float
    mean_precision_at_3: float
    mean_recall_at_5: float
    mrr: float
    mean_ndcg_at_5: float
    negative_total: int
    negative_false_positives: int
    negative_false_positive_rate: float


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute Precision@K using standard fixed cutoff K."""
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for name in top_k if name in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute Recall@K over all relevant documents."""
    if not relevant or k <= 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for name in top_k if name in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Compute 1 / rank of the first relevant document, or 0.0 if absent."""
    for idx, name in enumerate(retrieved, start=1):
        if name in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved: list[str],
    graded_relevance: dict[str, int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at cutoff K."""
    if k <= 0 or not graded_relevance:
        return 0.0

    def dcg(gains: list[int]) -> float:
        return sum(
            ((2**rel) - 1) / math.log2(idx + 1)
            for idx, rel in enumerate(gains[:k], start=1)
        )

    actual_gains = [graded_relevance.get(name, 0) for name in retrieved[:k]]
    ideal_gains = sorted(graded_relevance.values(), reverse=True)[:k]

    ideal_dcg = dcg(ideal_gains)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg(actual_gains) / ideal_dcg


def evaluate_modes(
    modes: tuple[SearchMode, ...] = ("hybrid",),
    *,
    benchmark_file: Path = DEFAULT_BENCHMARK_FILE,
    embedder: Embedder | None = None,
    settings_override: Settings | None = None,
) -> dict[SearchMode, BenchmarkSummary]:
    """Run labeled queries across one or more retrieval modes on a single seeded DB."""
    data: dict[str, Any] = json.loads(benchmark_file.read_text(encoding="utf-8"))
    active_embedder = embedder or SentenceTransformerEmbedder()

    summaries: dict[SearchMode, BenchmarkSummary] = {}
    with TemporaryDirectory() as tmp_dir:
        db_path = str(Path(tmp_dir) / "eval.db")
        if settings_override is not None:
            settings = settings_override.model_copy(update={"database_path": db_path})
        else:
            settings = Settings(
                app_name="Eval DocManager",
                environment="eval",
                database_path=db_path,
            )

        seed_database(settings=settings)
        app = create_app(settings=settings, embedder=active_embedder)

        with TestClient(app) as client:
            for mode in modes:
                per_query: list[QueryEvalResult] = []
                negative_fps = 0

                for item in data["positive_queries"]:
                    q = item["query"]
                    q_type = item["query_type"]
                    if q_type == "natural_language":
                        resp = client.post(
                            "/documents/query",
                            json={"query": q, "mode": mode, "limit": 10},
                        )
                    else:
                        resp = client.get(
                            "/documents/search",
                            params={"q": q, "mode": mode, "limit": 10},
                        )

                    resp.raise_for_status()
                    retrieved = [r["name"] for r in resp.json()["results"]]
                    rel_map: dict[str, int] = item["relevance"]
                    rel_set = {name for name, grade in rel_map.items() if grade > 0}

                    per_query.append(
                        QueryEvalResult(
                            query_id=item["id"],
                            query=q,
                            query_type=q_type,
                            scenario=item["scenario"],
                            retrieved_names=retrieved,
                            precision_at_1=precision_at_k(retrieved, rel_set, 1),
                            precision_at_3=precision_at_k(retrieved, rel_set, 3),
                            recall_at_5=recall_at_k(retrieved, rel_set, 5),
                            reciprocal_rank=reciprocal_rank(retrieved, rel_set),
                            ndcg_at_5=ndcg_at_k(retrieved, rel_map, 5),
                        )
                    )

                neg_queries = data["negative_queries"]
                for item in neg_queries:
                    q = item["query"]
                    if item["query_type"] == "natural_language":
                        resp = client.post(
                            "/documents/query",
                            json={"query": q, "mode": mode, "limit": 10},
                        )
                    else:
                        resp = client.get(
                            "/documents/search",
                            params={"q": q, "mode": mode, "limit": 10},
                        )
                    resp.raise_for_status()
                    if resp.json()["total_results"] > 0:
                        negative_fps += 1

                count = len(per_query) or 1
                neg_total = len(neg_queries)
                summaries[mode] = BenchmarkSummary(
                    mode=mode,
                    per_query=per_query,
                    mean_precision_at_1=sum(q.precision_at_1 for q in per_query) / count,
                    mean_precision_at_3=sum(q.precision_at_3 for q in per_query) / count,
                    mean_recall_at_5=sum(q.recall_at_5 for q in per_query) / count,
                    mrr=sum(q.reciprocal_rank for q in per_query) / count,
                    mean_ndcg_at_5=sum(q.ndcg_at_5 for q in per_query) / count,
                    negative_total=neg_total,
                    negative_false_positives=negative_fps,
                    negative_false_positive_rate=(
                        (negative_fps / neg_total) if neg_total else 0.0
                    ),
                )

    return summaries


def evaluate_benchmark(
    benchmark_file: Path = DEFAULT_BENCHMARK_FILE,
    *,
    mode: SearchMode = "hybrid",
    embedder: Embedder | None = None,
) -> BenchmarkSummary:
    """Convenience wrapper returning BenchmarkSummary for one retrieval mode."""
    return evaluate_modes(
        (mode,),
        benchmark_file=benchmark_file,
        embedder=embedder,
    )[mode]


def main() -> None:
    """CLI entry point: python -m eval.evaluate (compares keyword, semantic, hybrid)."""
    summaries = evaluate_modes(("keyword", "semantic", "hybrid"))
    print("=== Side-by-Side Retrieval Evaluation (Keyword vs. Semantic vs. Hybrid) ===")
    for mode, summary in summaries.items():
        sem_slice = [q for q in summary.per_query if q.scenario == "semantic_paraphrase"]
        sem_mrr = (
            sum(q.reciprocal_rank for q in sem_slice) / len(sem_slice)
            if sem_slice
            else 0.0
        )
        print(
            f"\n[{mode.upper()}] "
            f"P@1={summary.mean_precision_at_1:.4f} | "
            f"P@3={summary.mean_precision_at_3:.4f} | "
            f"R@5={summary.mean_recall_at_5:.4f} | "
            f"MRR={summary.mrr:.4f} | "
            f"nDCG@5={summary.mean_ndcg_at_5:.4f} | "
            f"SemanticSliceMRR={sem_mrr:.4f} | "
            f"NegFP={summary.negative_false_positives}/{summary.negative_total}"
        )

    print("\n--- Hybrid Per-Query Breakdown ---")
    for item in summaries["hybrid"].per_query:
        print(
            f"[{item.query_id}] ({item.scenario}) "
            f"P@1={item.precision_at_1:.2f} R@5={item.recall_at_5:.2f} "
            f"RR={item.reciprocal_rank:.2f} nDCG@5={item.ndcg_at_5:.2f} "
            f"-> top={item.retrieved_names[:3]}"
        )


if __name__ == "__main__":
    main()
