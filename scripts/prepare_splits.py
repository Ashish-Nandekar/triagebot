"""Prepare time-based train/validation/test splits with label normalization."""

import asyncio
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import select

from app.db import AsyncSessionLocal, Issue


# Label normalization mapping
LABEL_MAPPING = {
    # Bug-related
    "bug": "bug",
    "bugs": "bug",
    "regression": "bug",
    "error": "bug",
    "crash": "bug",
    "broken": "bug",
    
    # Feature-related
    "feature-request": "feature",
    "feature": "feature",
    "enhancement": "feature",
    "request": "feature",
    "new-feature": "feature",
    
    # Documentation
    "docs": "docs",
    "documentation": "docs",
    "readme": "docs",
    "typo": "docs",
    
    # Questions
    "question": "question",
    "help": "question",
    "help wanted": "question",
    "support": "question",
    "info-needed": "question",
    
    # Performance
    "performance": "performance",
    "perf": "performance",
    "optimization": "performance",
    "slow": "performance",
    
    # Everything else maps to 'other' or is handled below
}


def normalize_labels(labels_json: str | None) -> list[str]:
    """Normalize issue labels to standard categories.
    
    Returns list of normalized labels. If no labels, returns ['unlabeled'].
    """
    if not labels_json or labels_json == "[]":
        return ["unlabeled"]
    
    try:
        labels = json.loads(labels_json)
    except json.JSONDecodeError:
        return ["unlabeled"]
    
    if not labels:
        return ["unlabeled"]
    
    normalized = set()
    
    for label in labels:
        label_lower = label.lower().strip()
        
        # Check exact mapping
        if label_lower in LABEL_MAPPING:
            normalized.add(LABEL_MAPPING[label_lower])
        # Check if label contains known keywords
        elif any(key in label_lower for key in ["bug", "error", "crash", "broken"]):
            normalized.add("bug")
        elif any(key in label_lower for key in ["feature", "enhancement", "request"]):
            normalized.add("feature")
        elif any(key in label_lower for key in ["doc", "readme", "typo"]):
            normalized.add("docs")
        elif any(key in label_lower for key in ["question", "help", "support"]):
            normalized.add("question")
        elif any(key in label_lower for key in ["performance", "perf", "slow", "optimization"]):
            normalized.add("performance")
        else:
            # Everything else goes to 'other'
            normalized.add("other")
    
    return sorted(list(normalized))


async def analyze_and_split():
    """Analyze issues and create time-based splits."""
    async with AsyncSessionLocal() as session:
        # Fetch all issues
        result = await session.execute(
            select(Issue).order_by(Issue.created_at)
        )
        issues = result.scalars().all()
        
        if not issues:
            print("No issues found in database!")
            return
        
        print("=" * 70)
        print("TIME-BASED SPLIT ANALYSIS")
        print("=" * 70)
        print(f"\nTotal issues: {len(issues)}")
        
        # Analyze dates
        dates = [issue.created_at for issue in issues if issue.created_at]
        min_date = min(dates)
        max_date = max(dates)
        
        print(f"\nDate range:")
        print(f"  Earliest: {min_date.strftime('%Y-%m-%d')}")
        print(f"  Latest:   {max_date.strftime('%Y-%m-%d')}")
        print(f"  Span:     {(max_date - min_date).days} days")
        
        # Define split dates (roughly 70/15/15 split)
        # Train: before 2026-11-28
        # Val: 2026-11-28 to 2026-12-02
        # Test: 2026-12-02 onwards
        train_cutoff = datetime(2026, 11, 28)
        val_cutoff = datetime(2026, 12, 2)
        
        train_issues = [i for i in issues if i.created_at < train_cutoff]
        val_issues = [i for i in issues if train_cutoff <= i.created_at < val_cutoff]
        test_issues = [i for i in issues if i.created_at >= val_cutoff]
        
        print(f"\nSplit strategy (by created_at):")
        print(f"  Train: before {train_cutoff.strftime('%Y-%m-%d')} -> {len(train_issues)} issues ({len(train_issues)/len(issues)*100:.1f}%)")
        print(f"  Val:   {train_cutoff.strftime('%Y-%m-%d')} to {val_cutoff.strftime('%Y-%m-%d')} -> {len(val_issues)} issues ({len(val_issues)/len(issues)*100:.1f}%)")
        print(f"  Test:  {val_cutoff.strftime('%Y-%m-%d')} onwards -> {len(test_issues)} issues ({len(test_issues)/len(issues)*100:.1f}%)")
        
        # Analyze labels before normalization
        print("\n" + "=" * 70)
        print("LABEL ANALYSIS (BEFORE NORMALIZATION)")
        print("=" * 70)
        
        all_raw_labels = []
        for issue in issues:
            if issue.labels and issue.labels != "[]":
                try:
                    labels = json.loads(issue.labels)
                    all_raw_labels.extend(labels)
                except json.JSONDecodeError:
                    pass
        
        raw_label_counts = Counter(all_raw_labels)
        print(f"\nUnique raw labels: {len(raw_label_counts)}")
        print(f"\nTop 20 raw labels:")
        for label, count in raw_label_counts.most_common(20):
            pct = (count / len(issues)) * 100
            print(f"  {label}: {count} ({pct:.1f}%)")
        
        # Normalize labels
        print("\n" + "=" * 70)
        print("LABEL NORMALIZATION")
        print("=" * 70)
        
        normalized_labels_all = []
        for issue in issues:
            normalized = normalize_labels(issue.labels)
            normalized_labels_all.extend(normalized)
        
        normalized_counts = Counter(normalized_labels_all)
        print(f"\nNormalized label distribution:")
        for label, count in normalized_counts.most_common():
            pct = (count / len(issues)) * 100
            print(f"  {label}: {count} ({pct:.1f}%)")
        
        # Analyze distribution per split
        print("\n" + "=" * 70)
        print("LABEL DISTRIBUTION PER SPLIT")
        print("=" * 70)
        
        for split_name, split_issues in [("Train", train_issues), ("Val", val_issues), ("Test", test_issues)]:
            if not split_issues:
                continue
            
            split_labels = []
            for issue in split_issues:
                normalized = normalize_labels(issue.labels)
                split_labels.extend(normalized)
            
            split_counts = Counter(split_labels)
            print(f"\n{split_name} set ({len(split_issues)} issues):")
            for label, count in split_counts.most_common():
                pct = (count / len(split_issues)) * 100
                print(f"  {label}: {count} ({pct:.1f}%)")
        
        # Save label mapping
        mapping_file = Path(__file__).parent.parent / "models" / "label_mapping.json"
        mapping_data = {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "mapping": LABEL_MAPPING,
            "categories": sorted(list(set(LABEL_MAPPING.values()))),
            "statistics": {
                "total_issues": len(issues),
                "unique_raw_labels": len(raw_label_counts),
                "normalized_distribution": dict(normalized_counts),
            }
        }
        
        mapping_file.write_text(json.dumps(mapping_data, indent=2))
        print(f"\n\nLabel mapping saved to: {mapping_file}")
        
        # Save split metadata
        split_file = Path(__file__).parent.parent / "models" / "split_metadata.json"
        split_data = {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "train_cutoff": train_cutoff.isoformat(),
            "val_cutoff": val_cutoff.isoformat(),
            "splits": {
                "train": {
                    "count": len(train_issues),
                    "percentage": round(len(train_issues) / len(issues) * 100, 1),
                    "date_range": [
                        min([i.created_at for i in train_issues]).strftime("%Y-%m-%d"),
                        max([i.created_at for i in train_issues]).strftime("%Y-%m-%d"),
                    ] if train_issues else [None, None],
                },
                "val": {
                    "count": len(val_issues),
                    "percentage": round(len(val_issues) / len(issues) * 100, 1),
                    "date_range": [
                        min([i.created_at for i in val_issues]).strftime("%Y-%m-%d"),
                        max([i.created_at for i in val_issues]).strftime("%Y-%m-%d"),
                    ] if val_issues else [None, None],
                },
                "test": {
                    "count": len(test_issues),
                    "percentage": round(len(test_issues) / len(issues) * 100, 1),
                    "date_range": [
                        min([i.created_at for i in test_issues]).strftime("%Y-%m-%d"),
                        max([i.created_at for i in test_issues]).strftime("%Y-%m-%d"),
                    ] if test_issues else [None, None],
                },
            },
        }
        
        split_file.write_text(json.dumps(split_data, indent=2))
        print(f"Split metadata saved to: {split_file}")
        
        # Class imbalance analysis
        print("\n" + "=" * 70)
        print("CLASS IMBALANCE ANALYSIS")
        print("=" * 70)
        
        total_labels = sum(normalized_counts.values())
        max_count = max(normalized_counts.values())
        min_count = min(normalized_counts.values())
        imbalance_ratio = max_count / min_count
        
        print(f"\nImbalance ratio (max/min): {imbalance_ratio:.2f}")
        print(f"Most common: {normalized_counts.most_common(1)[0][0]} ({max_count} instances)")
        print(f"Least common: {min(normalized_counts.items(), key=lambda x: x[1])[0]} ({min_count} instances)")
        
        if imbalance_ratio > 10:
            print("\nWarning: High class imbalance detected!")
            print("Recommendation: Use class weights during training")
        
        print("\n" + "=" * 70)
        print("SPLIT CREATION COMPLETE")
        print("=" * 70)
        print("\nWhy time-based split?")
        print("  1. Prevents data leakage (future issues don't influence past predictions)")
        print("  2. Realistic evaluation (models deployed on new, unseen issues)")
        print("  3. Detects temporal drift (issue patterns may change over time)")
        print("\nWhy NOT random split?")
        print("  - Random splits leak future information into training")
        print("  - Overestimates real-world performance")
        print("  - Hides temporal drift and seasonality effects")


if __name__ == "__main__":
    asyncio.run(analyze_and_split())
