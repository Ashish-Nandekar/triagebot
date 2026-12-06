"""Generate embeddings for all issues in the database."""

import asyncio
import sys
from pathlib import Path
from time import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import select

from app.db import AsyncSessionLocal, Issue
from app.ml.embeddings import get_embedding_model


async def generate_embeddings():
    """Generate embeddings for all issues without embeddings."""
    print("=" * 70)
    print("EMBEDDING GENERATION")
    print("=" * 70)
    
    # Initialize embedding model
    print(f"\nLoading embedding model...")
    start_time = time()
    embedding_model = get_embedding_model()
    print(f"Model loaded: {embedding_model.model_name}")
    print(f"Embedding dimension: {embedding_model.embedding_dim}")
    print(f"Load time: {time() - start_time:.2f}s")
    
    async with AsyncSessionLocal() as session:
        # Find issues without embeddings
        result = await session.execute(
            select(Issue).where(Issue.embedding.is_(None), Issue.body_cleaned.is_not(None))
        )
        issues = result.scalars().all()
        
        if not issues:
            print("\nNo issues need embeddings!")
            return
        
        print(f"\nFound {len(issues)} issues without embeddings")
        
        # Prepare texts
        texts = []
        issue_ids = []
        for issue in issues:
            text = f"{issue.title}\n\n{issue.body_cleaned}"
            texts.append(text)
            issue_ids.append(issue.id)
        
        # Generate embeddings in batch
        print(f"\nGenerating embeddings (batch size: 32)...")
        start_time = time()
        embeddings = embedding_model.embed_batch(texts, batch_size=32)
        elapsed = time() - start_time
        
        print(f"Generated {len(embeddings)} embeddings")
        print(f"Time: {elapsed:.2f}s ({elapsed/len(embeddings):.3f}s per issue)")
        
        # Store embeddings
        print(f"\nStoring embeddings in database...")
        for issue, embedding in zip(issues, embeddings):
            issue.embedding = embedding.tolist()  # Convert numpy array to list
        
        await session.commit()
        print(f"Stored {len(embeddings)} embeddings")
        
        # Verify
        result = await session.execute(
            select(Issue).where(Issue.embedding.is_not(None))
        )
        total_with_embeddings = len(result.scalars().all())
        
        print("\n" + "=" * 70)
        print("EMBEDDING GENERATION COMPLETE")
        print("=" * 70)
        print(f"\nTotal issues with embeddings: {total_with_embeddings}")
        print(f"Ready for similarity search!")


if __name__ == "__main__":
    asyncio.run(generate_embeddings())
