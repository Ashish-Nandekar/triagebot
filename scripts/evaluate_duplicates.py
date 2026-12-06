"""Evaluate duplicate detection performance."""

import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import select

from app.db import AsyncSessionLocal, Issue
from app.ml.duplicate_detection import DuplicateDetector


def compute_recall_at_k(relevant_items: set, retrieved_items: list, k: int) -> float:
    """Compute recall@k metric.
    
    Args:
        relevant_items: Set of relevant item IDs
        retrieved_items: List of retrieved item IDs (ordered by relevance)
        k: Number of top results to consider
        
    Returns:
        Recall@k score (0-1)
    """
    if not relevant_items:
        return 0.0
    
    retrieved_at_k = set(retrieved_items[:k])
    hits = len(relevant_items & retrieved_at_k)
    return hits / len(relevant_items)


def compute_mrr(relevant_items: set, retrieved_items: list) -> float:
    """Compute Mean Reciprocal Rank.
    
    Args:
        relevant_items: Set of relevant item IDs
        retrieved_items: List of retrieved item IDs (ordered by relevance)
        
    Returns:
        MRR score (0-1)
    """
    for rank, item_id in enumerate(retrieved_items, start=1):
        if item_id in relevant_items:
            return 1.0 / rank
    return 0.0


async def evaluate_duplicate_detection():
    """Evaluate duplicate detection on issues with known duplicates."""
    print("=" * 70)
    print("DUPLICATE DETECTION EVALUATION")
    print("=" * 70)
    
    detector = DuplicateDetector()
    
    async with AsyncSessionLocal() as session:
        # Find issues with duplicate markers
        result = await session.execute(
            select(Issue).where(
                Issue.duplicate_of.is_not(None),
                Issue.embedding.is_not(None)
            )
        )
        test_issues = result.scalars().all()
        
        print(f"\nFound {len(test_issues)} issues with known duplicates")
        
        if len(test_issues) < 2:
            print("\nInsufficient test data (need at least 2 issues with duplicates)")
            print("This is expected for a small dataset.")
            print("\nCreating synthetic evaluation with similar titles...")
            
            # Find issues with similar titles (heuristic)
            result = await session.execute(
                select(Issue).where(Issue.embedding.is_not(None)).limit(100)
            )
            all_issues = result.scalars().all()
            
            # Group by title similarity (simple word overlap)
            title_groups = defaultdict(list)
            for issue in all_issues:
                title_words = set(issue.title.lower().split())
                # Key = first 3 significant words
                key_words = [w for w in title_words if len(w) > 3][:3]
                if key_words:
                    key = " ".join(sorted(key_words))
                    title_groups[key].append(issue)
            
            # Find groups with 2+ issues
            test_cases = []
            for group in title_groups.values():
                if len(group) >= 2:
                    for query_issue in group:
                        relevant = {i.number for i in group if i.id != query_issue.id}
                        if relevant:
                            test_cases.append((query_issue, relevant))
            
            print(f"Found {len(test_cases)} test cases with similar titles")
            
            if not test_cases:
                print("\nNo test cases available. Skipping evaluation.")
                print("Note: This is normal for small datasets without duplicate markers.")
                return
        
        else:
            # Build test cases from duplicate_of field
            test_cases = []
            for issue in test_issues:
                # Relevant items are the duplicate target(s)
                relevant = {issue.duplicate_of}
                test_cases.append((issue, relevant))
        
        # Evaluate each test case
        print(f"\nEvaluating {len(test_cases)} test cases...")
        
        recall_at_1_scores = []
        recall_at_5_scores = []
        recall_at_10_scores = []
        mrr_scores = []
        
        for query_issue, relevant_numbers in test_cases[:20]:  # Limit to 20 for speed
            # Find similar issues
            issue_text = f"{query_issue.title}\n\n{query_issue.body_cleaned or ''}"
            candidates = await detector.find_similar(
                session=session,
                issue_text=issue_text,
                repository_id=query_issue.repository_id,
                k=10,
                exclude_issue_id=query_issue.id,
            )
            
            # Extract retrieved numbers
            retrieved_numbers = [c["number"] for c in candidates]
            
            # Compute metrics
            recall_at_1 = compute_recall_at_k(relevant_numbers, retrieved_numbers, k=1)
            recall_at_5 = compute_recall_at_k(relevant_numbers, retrieved_numbers, k=5)
            recall_at_10 = compute_recall_at_k(relevant_numbers, retrieved_numbers, k=10)
            mrr = compute_mrr(relevant_numbers, retrieved_numbers)
            
            recall_at_1_scores.append(recall_at_1)
            recall_at_5_scores.append(recall_at_5)
            recall_at_10_scores.append(recall_at_10)
            mrr_scores.append(mrr)
        
        # Compute averages
        avg_recall_1 = sum(recall_at_1_scores) / len(recall_at_1_scores) if recall_at_1_scores else 0
        avg_recall_5 = sum(recall_at_5_scores) / len(recall_at_5_scores) if recall_at_5_scores else 0
        avg_recall_10 = sum(recall_at_10_scores) / len(recall_at_10_scores) if recall_at_10_scores else 0
        avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0
        
        # Print results
        print("\n" + "=" * 70)
        print("RESULTS (Semantic Embeddings)")
        print("=" * 70)
        print(f"\nRecall@1:  {avg_recall_1:.3f}")
        print(f"Recall@5:  {avg_recall_5:.3f}")
        print(f"Recall@10: {avg_recall_10:.3f}")
        print(f"MRR:       {avg_mrr:.3f}")
        
        print(f"\nTest cases evaluated: {len(test_cases[:20])}")
        
        # Show example
        if test_cases:
            query_issue, relevant = test_cases[0]
            issue_text = f"{query_issue.title}\n\n{query_issue.body_cleaned or ''}"
            candidates = await detector.find_similar(
                session=session,
                issue_text=issue_text,
                repository_id=query_issue.repository_id,
                k=5,
                exclude_issue_id=query_issue.id,
            )
            
            print("\n" + "=" * 70)
            print("EXAMPLE: Top 5 Similar Issues")
            print("=" * 70)
            print(f"\nQuery issue #{query_issue.number}: {query_issue.title[:60]}...")
            print(f"Relevant: {relevant}")
            print("\nTop 5 results:")
            for i, candidate in enumerate(candidates, 1):
                mark = "***" if candidate["number"] in relevant else "   "
                print(f"  {mark} {i}. #{candidate['number']}: {candidate['title'][:50]}...")
                print(f"       Similarity: {candidate['similarity']:.3f} | State: {candidate['state']}")
        
        # Save results
        results_file = Path(__file__).parent.parent / "eval" / "duplicate_detection_results.json"
        results_file.parent.mkdir(exist_ok=True)
        
        results_data = {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "method": "semantic_embeddings_cosine",
            "metrics": {
                "recall@1": round(avg_recall_1, 3),
                "recall@5": round(avg_recall_5, 3),
                "recall@10": round(avg_recall_10, 3),
                "mrr": round(avg_mrr, 3),
            },
            "test_cases": len(test_cases[:20]),
            "embedding_dim": 384,
            "similarity_threshold": detector.similarity_threshold,
        }
        
        results_file.write_text(json.dumps(results_data, indent=2))
        print(f"\n\nResults saved to: {results_file}")
        
        print("\n" + "=" * 70)
        print("EVALUATION COMPLETE")
        print("=" * 70)
        
        print("\nInterpretation:")
        print("  - Recall@k: Fraction of relevant duplicates found in top k results")
        print("  - MRR: Average inverse rank of first relevant result")
        print("  - Higher is better (max = 1.0)")
        
        if avg_recall_5 >= 0.8:
            print("\n  Status: GOOD - Most duplicates found in top 5")
        elif avg_recall_5 >= 0.5:
            print("\n  Status: FAIR - Some duplicates missed")
        else:
            print("\n  Status: POOR - Many duplicates missed (need more data or better model)")


if __name__ == "__main__":
    asyncio.run(evaluate_duplicate_detection())
