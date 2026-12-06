"""Compare TF-IDF and embedding retrieval on manually reviewed duplicate pairs."""

import asyncio
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select

from app.db import AsyncSessionLocal, Issue, Repository
from app.ml.duplicate_detection import DuplicateDetector

ROOT = Path(__file__).parent.parent
GROUND_TRUTH_FILE = ROOT / "eval" / "duplicate_ground_truth.csv"
RESULTS_FILE = ROOT / "eval" / "duplicate_detection_results.json"
K_VALUES = (1, 5, 10)


def compute_metrics(relevant: set[tuple[int, int]], retrieved: list[tuple[int, int]]) -> dict:
    """Calculate recall@k and reciprocal rank for one reviewed query."""
    metrics = {
        f"recall@{k}": len(relevant.intersection(retrieved[:k])) / len(relevant)
        for k in K_VALUES
    }
    metrics["mrr"] = next(
        (1 / rank for rank, item in enumerate(retrieved, start=1) if item in relevant), 0.0
    )
    return metrics


def issue_text(issue: Issue) -> str:
    return f"{issue.title}\n\n{issue.body_cleaned or ''}".strip()


def load_ground_truth(issues: list[Issue], repository_names: dict[int, str]):
    """Read human-confirmed duplicate links and resolve them to database issues."""
    by_key = {
        (repository_names[issue.repository_id], issue.number): issue
        for issue in issues
    }
    grouped: dict[int, tuple[Issue, set[tuple[int, int]]]] = {}

    with GROUND_TRUTH_FILE.open(encoding="utf-8", newline="") as ground_truth_file:
        for line_number, row in enumerate(csv.DictReader(ground_truth_file), start=2):
            query_key = (row["query_repository"].strip(), int(row["query_issue"]))
            target_key = (row["duplicate_repository"].strip(), int(row["duplicate_issue"]))
            if not row["reviewer"].strip() or not row["source"].strip():
                raise ValueError(f"Ground-truth row {line_number} needs reviewer and source fields")
            if query_key not in by_key or target_key not in by_key:
                raise ValueError(f"Ground-truth row {line_number} references an unknown issue")

            query = by_key[query_key]
            target = by_key[target_key]
            if query.id == target.id:
                raise ValueError(f"Ground-truth row {line_number} links an issue to itself")
            if query.embedding is None or target.embedding is None:
                raise ValueError(
                    "Reviewed query and target issues need embeddings. "
                    "Run scripts/generate_embeddings.py first."
                )

            if query.id not in grouped:
                grouped[query.id] = (query, set())
            grouped[query.id][1].add((target.repository_id, target.number))

    if not grouped:
        raise ValueError(
            f"No reviewed duplicate pairs found in {GROUND_TRUTH_FILE}. "
            "Add manually verified pairs; the evaluator will not invent labels."
        )
    return list(grouped.values())


def average_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {**{f"recall@{k}": None for k in K_VALUES}, "mrr": None}
    return {
        name: round(sum(row[name] for row in rows) / len(rows), 4)
        for name in [*(f"recall@{k}" for k in K_VALUES), "mrr"]
    }


async def evaluate_duplicate_detection() -> None:
    if not GROUND_TRUTH_FILE.exists():
        raise SystemExit(f"Create the reviewed-pair file first: {GROUND_TRUTH_FILE}")

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Issue).order_by(Issue.id))
        issues = result.scalars().all()
        result = await session.execute(select(Repository.id, Repository.full_name))
        repository_names = dict(result.all())
        reviewed_cases = load_ground_truth(issues, repository_names)

        # Compare both methods over the same candidate set.
        corpus = [
            issue for issue in issues if issue.embedding is not None and (issue.body_cleaned or issue.title)
        ]
        texts = [issue_text(issue) for issue in corpus]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50_000)
        tfidf_matrix = vectorizer.fit_transform(texts)
        detector = DuplicateDetector()

        scopes = {
            "same_repository": lambda query, target: query.repository_id == target[0],
            "cross_repository": lambda _query, _target: True,
        }
        output = {
            "ground_truth": "manually reviewed pairs from eval/duplicate_ground_truth.csv",
            "dataset_issues": len(issues),
            "reviewed_queries": len(reviewed_cases),
            "methods": ["tfidf", "sentence_transformer_cosine"],
            "scopes": {},
        }

        for scope_name, include_target in scopes.items():
            method_rows = {"tfidf": [], "sentence_transformer_cosine": []}
            evaluated_queries = 0

            for query, all_targets in reviewed_cases:
                targets = {target for target in all_targets if include_target(query, target)}
                if not targets:
                    continue
                evaluated_queries += 1

                tfidf_query = vectorizer.transform([issue_text(query)])
                similarities = cosine_similarity(tfidf_query, tfidf_matrix).ravel()
                candidate_indexes = [
                    index
                    for index, candidate in enumerate(corpus)
                    if candidate.id != query.id
                    and (
                        scope_name == "cross_repository"
                        or candidate.repository_id == query.repository_id
                    )
                ]
                ranked_indexes = sorted(
                    candidate_indexes, key=lambda index: similarities[index], reverse=True
                )
                tfidf_order = [
                    (corpus[index].repository_id, corpus[index].number)
                    for index in ranked_indexes
                ]
                method_rows["tfidf"].append(compute_metrics(targets, tfidf_order[:10]))

                embedding_order = await detector.find_similar(
                    session=session,
                    issue_text=issue_text(query),
                    repository_id=query.repository_id,
                    cross_repository=scope_name == "cross_repository",
                    k=10,
                    exclude_issue_id=query.id,
                )
                embedding_keys = [
                    (candidate["repository_id"], candidate["number"])
                    for candidate in embedding_order
                ]
                method_rows["sentence_transformer_cosine"].append(
                    compute_metrics(targets, embedding_keys)
                )

            output["scopes"][scope_name] = {
                "evaluated_queries": evaluated_queries,
                "methods": {
                    method: average_metrics(rows) for method, rows in method_rows.items()
                },
            }

        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output, indent=2))
        print(f"\nSaved results to {RESULTS_FILE}")


if __name__ == "__main__":
    asyncio.run(evaluate_duplicate_detection())
