"""Database model checks that do not require a running PostgreSQL server."""

from app.db.models import Base, Issue, Prediction


def test_expected_tables_are_registered():
    assert set(Base.metadata.tables) == {"repositories", "issues", "predictions", "feedback"}


def test_issue_has_repository_scoped_github_id_constraint():
    issue_table = Issue.__table__
    unique_indexes = [index for index in issue_table.indexes if index.unique]

    assert any(
        [column.name for column in index.columns] == ["repository_id", "github_id"]
        for index in unique_indexes
    )
    assert issue_table.c.embedding.type.dim == 384


def test_relationship_foreign_keys_are_declared():
    assert next(iter(Issue.__table__.c.repository_id.foreign_keys)).target_fullname == (
        "repositories.id"
    )
    assert next(iter(Prediction.__table__.c.issue_id.foreign_keys)).target_fullname == "issues.id"
