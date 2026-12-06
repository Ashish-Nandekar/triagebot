# TriageBot

**An open, self-hostable project for exploring AI-assisted GitHub issue triage.** TriageBot is being built around three tasks: finding similar issues, suggesting labels, and identifying missing report details.

The current codebase provides a FastAPI service, PostgreSQL/pgvector data models and migrations, GitHub issue collection, text preprocessing, and time-based dataset splitting. Automated triage, model evaluation, and GitHub App integration are planned; this repository does not yet provide an end-to-end triage bot.

## Design scope

The project deliberately excludes priority, severity, and assignee prediction. Those decisions depend on business context, team capacity, and expertise that issue text alone does not provide.

## Stack

Python 3.11 · FastAPI · PostgreSQL with pgvector · SQLAlchemy · Alembic · Docker Compose · pytest

## Run locally

Install dependencies and start the API:

```bash
pip install -r requirements-dev.txt
python run_local.py
```

Check `http://localhost:8000/health`. PostgreSQL with pgvector is required for database migrations and data collection. To start the database and API with Docker, run:

```bash
docker compose up --build
```

Run the tests with `pytest` and lint with `ruff check .`.

## Data tools

- `python scripts/fetch_issues.py` collects and preprocesses public GitHub issues. Set `GITHUB_TOKEN` for higher API limits.
- `python scripts/prepare_splits.py` creates chronological train, validation, and test metadata to reduce temporal leakage.
- `python scripts/generate_embeddings.py` creates embeddings for stored issues.
- `python scripts/evaluate_duplicates.py` compares TF-IDF with embeddings for same-repository and cross-repository retrieval.

## Evaluation status

The current collection contains about 410 issues, which is a small pilot dataset. Evaluation uses only manually reviewed duplicate pairs in `eval/duplicate_ground_truth.csv`; add a row for each confirmed pair and include the reviewer and source. The evaluator refuses to substitute title similarity for ground truth. Until reviewed pairs are added, there are no reliable retrieval metrics to report. A cross-encoder reranker is deferred until the labeled set is large enough to compare it fairly.

Generated dataset metadata and local credentials are kept out of commits. Start with `.env.example` for configuration.
