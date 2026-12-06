"""Duplicate detection using semantic similarity."""

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Issue
from app.ml.embeddings import get_embedding_model


class DuplicateDetector:
    """Detect duplicate issues using semantic similarity."""
    
    def __init__(self, similarity_threshold: float = 0.80):
        """Initialize duplicate detector.
        
        Args:
            similarity_threshold: Minimum cosine similarity to consider as duplicate
        """
        self.similarity_threshold = similarity_threshold
        self.embedding_model = get_embedding_model()
    
    async def find_similar(
        self,
        session: AsyncSession,
        issue_text: str,
        repository_id: Optional[int] = None,
        k: int = 10,
        exclude_issue_id: Optional[int] = None,
        cross_repository: bool = False,
    ) -> list[dict]:
        """Find similar issues using semantic search.
        
        Args:
            session: Database session
            issue_text: Issue title + body to search for
            repository_id: Optional repository filter
            k: Number of results to return
            exclude_issue_id: Optional issue ID to exclude from results
            cross_repository: Search all repositories when True
            
        Returns:
            List of dicts with keys: issue_id, number, title, similarity, state, closed_at
        """
        # Generate embedding for query
        query_embedding = self.embedding_model.embed(issue_text)
        
        # Build query with pgvector similarity search
        query = select(
            Issue.id,
            Issue.repository_id,
            Issue.number,
            Issue.title,
            Issue.state,
            Issue.closed_at,
            Issue.linked_pr,
            Issue.duplicate_of,
            # Cosine distance (1 - cosine_similarity)
            Issue.embedding.cosine_distance(query_embedding).label("distance"),
        ).where(
            Issue.embedding.is_not(None)  # Only issues with embeddings
        )
        
        # Filter by repository if specified
        if repository_id is not None and not cross_repository:
            query = query.where(Issue.repository_id == repository_id)
        
        # Exclude the issue itself
        if exclude_issue_id is not None:
            query = query.where(Issue.id != exclude_issue_id)
        
        # Order by similarity (lower distance = higher similarity)
        query = query.order_by("distance").limit(k)
        
        result = await session.execute(query)
        rows = result.all()
        
        # Convert to list of dicts with similarity score
        similar_issues = []
        for row in rows:
            # Convert distance to similarity (1 - distance)
            similarity = 1.0 - row.distance
            
            similar_issues.append({
                "issue_id": row.id,
                "repository_id": row.repository_id,
                "number": row.number,
                "title": row.title,
                "similarity": float(similarity),
                "state": row.state,
                "closed_at": row.closed_at,
                "linked_pr": row.linked_pr,
                "duplicate_of": row.duplicate_of,
            })
        
        return similar_issues
    
    def categorize_similarity(self, similarity: float) -> str:
        """Categorize similarity score into human-readable labels.
        
        Args:
            similarity: Cosine similarity score (0-1)
            
        Returns:
            Category: "duplicate", "related", or "not_related"
        """
        if similarity >= self.similarity_threshold:
            return "duplicate"
        elif similarity >= 0.60:
            return "related"
        else:
            return "not_related"
    
    async def get_duplicate_candidates(
        self,
        session: AsyncSession,
        issue: Issue,
        k: int = 5,
        cross_repository: bool = False,
    ) -> list[dict]:
        """Get duplicate candidates for an issue.
        
        Args:
            session: Database session
            issue: Issue to find duplicates for
            k: Number of candidates to return
            
        Returns:
            List of candidate issues with similarity scores
        """
        if not issue.body_cleaned:
            return []
        
        # Use cleaned body for search
        issue_text = f"{issue.title}\n\n{issue.body_cleaned}"
        
        candidates = await self.find_similar(
            session=session,
            issue_text=issue_text,
            repository_id=issue.repository_id,
            k=k,
            exclude_issue_id=issue.id,
            cross_repository=cross_repository,
        )
        
        # Add category to each candidate
        for candidate in candidates:
            candidate["category"] = self.categorize_similarity(candidate["similarity"])
        
        return candidates


async def embed_issue(session: AsyncSession, issue: Issue) -> None:
    """Generate and store embedding for an issue.
    
    Args:
        session: Database session
        issue: Issue to embed
    """
    if issue.embedding is not None:
        return  # Already embedded
    
    if not issue.body_cleaned:
        return  # No text to embed
    
    # Combine title and cleaned body
    text = f"{issue.title}\n\n{issue.body_cleaned}"
    
    # Generate embedding
    embedding_model = get_embedding_model()
    embedding = embedding_model.embed(text)
    
    # Store in database
    issue.embedding = embedding
    await session.flush()
