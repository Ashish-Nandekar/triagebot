"""add vector index for similarity search

Revision ID: add_vector_index
Revises: 69c0e344119f
Create Date: 2026-12-06

"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "add_vector_index"
down_revision = "69c0e344119f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add HNSW index for vector similarity search."""
    # HNSW index for fast approximate nearest neighbor search
    # m=16: number of connections per layer (higher = better recall, more memory)
    # ef_construction=64: size of dynamic candidate list (higher = better quality, slower build)
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_issues_embedding_hnsw 
        ON issues USING hnsw (embedding vector_cosine_ops) 
        WITH (m = 16, ef_construction = 64)
        WHERE embedding IS NOT NULL
        """
    )


def downgrade() -> None:
    """Remove vector index."""
    op.execute("DROP INDEX IF EXISTS ix_issues_embedding_hnsw")
