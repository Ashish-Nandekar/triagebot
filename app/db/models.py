"""Database models for TriageBot."""

from datetime import datetime
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


class Repository(Base):
    """GitHub repository being monitored."""

    __tablename__ = "repositories"

    id: Mapped[int] = mapped_column(primary_key=True)
    github_id: Mapped[int] = mapped_column(BigInteger, unique=True, nullable=False, index=True)
    owner: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    # Relationships
    issues: Mapped[list["Issue"]] = relationship(back_populates="repository")

    def __repr__(self) -> str:
        return f"<Repository {self.full_name}>"


class Issue(Base):
    """GitHub issue with embeddings and metadata."""

    __tablename__ = "issues"

    id: Mapped[int] = mapped_column(primary_key=True)
    repository_id: Mapped[int] = mapped_column(ForeignKey("repositories.id"), nullable=False)
    github_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    body_cleaned: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    state: Mapped[str] = mapped_column(String(20), nullable=False, index=True)  # open, closed
    labels: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array as string
    author: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    # Duplicate/linked issue tracking
    linked_pr: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    duplicate_of: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Flags for text processing
    has_code_block: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_stack_trace: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Embedding vector (384 dimensions for all-MiniLM-L6-v2)
    embedding: Mapped[Optional[Vector]] = mapped_column(Vector(384), nullable=True)

    # Relationships
    repository: Mapped["Repository"] = relationship(back_populates="issues")
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="issue", cascade="all, delete-orphan"
    )

    __table_args__ = (
        # Unique constraint on github_id per repository
        Index("ix_issues_repo_github_id", "repository_id", "github_id", unique=True),
        # Composite index for common queries
        Index("ix_issues_repo_state", "repository_id", "state"),
        Index("ix_issues_repo_created", "repository_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Issue #{self.number}: {self.title[:50]}>"


class Prediction(Base):
    """Model predictions for issues (labels, duplicates, etc.)."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    issue_id: Mapped[int] = mapped_column(ForeignKey("issues.id"), nullable=False)

    # Prediction metadata
    type: Mapped[str] = mapped_column(
        String(50), nullable=False, index=True
    )  # 'label', 'duplicate', 'missing_info'
    value: Mapped[str] = mapped_column(Text, nullable=False)  # JSON for complex predictions
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)

    # Applied or just suggested?
    applied: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    issue: Mapped["Issue"] = relationship(back_populates="predictions")
    feedback: Mapped[Optional["Feedback"]] = relationship(
        back_populates="prediction", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        # Index for querying predictions by type
        Index("ix_predictions_issue_type", "issue_id", "type"),
        Index("ix_predictions_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Prediction {self.type} for Issue #{self.issue_id}>"


class Feedback(Base):
    """Maintainer feedback on predictions (accept/override/ignore)."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id"), nullable=False, unique=True
    )

    # Feedback action
    action: Mapped[str] = mapped_column(
        String(20), nullable=False, index=True
    )  # 'accepted', 'overridden', 'ignored'

    # What actually happened (for overrides)
    final_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Who gave feedback
    user: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False, index=True
    )

    # Relationships
    prediction: Mapped["Prediction"] = relationship(back_populates="feedback")

    def __repr__(self) -> str:
        return f"<Feedback {self.action} on Prediction #{self.prediction_id}>"
