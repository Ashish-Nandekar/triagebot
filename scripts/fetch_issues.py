"""Fetch issues from GitHub repositories and store in database."""

import asyncio
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from sqlalchemy import select

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db import AsyncSessionLocal, Issue, Repository


class GitHubClient:
    """GitHub API client with rate limiting and pagination."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.getenv("GITHUB_TOKEN")
        if not self.token:
            print("Warning: No GITHUB_TOKEN found. Rate limit: 60 requests/hour (authenticated: 5000)")
            print("Set GITHUB_TOKEN environment variable for higher limits.")
        
        self.base_url = "https://api.github.com"
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"
        
        self.client = httpx.AsyncClient(headers=self.headers, timeout=30.0)
    
    async def get_rate_limit(self) -> dict:
        """Get current rate limit status."""
        response = await self.client.get(f"{self.base_url}/rate_limit")
        response.raise_for_status()
        return response.json()
    
    async def fetch_issues(
        self,
        owner: str,
        repo: str,
        state: str = "all",
        per_page: int = 100,
        max_issues: Optional[int] = None,
    ) -> list[dict]:
        """Fetch issues from a repository with pagination."""
        all_issues = []
        page = 1
        
        print(f"\nFetching issues from {owner}/{repo}...")
        
        while True:
            url = f"{self.base_url}/repos/{owner}/{repo}/issues"
            params = {
                "state": state,
                "per_page": per_page,
                "page": page,
                "filter": "all",
                "sort": "created",
                "direction": "desc",
            }
            
            try:
                response = await self.client.get(url, params=params)
                
                # Handle rate limiting
                if response.status_code == 403 or response.status_code == 429:
                    reset_time = int(response.headers.get("X-RateLimit-Reset", 0))
                    wait_seconds = max(reset_time - int(datetime.now().timestamp()), 60)
                    print(f" Rate limited. Waiting {wait_seconds}s...")
                    await asyncio.sleep(wait_seconds)
                    continue
                
                response.raise_for_status()
                issues = response.json()
                
                if not issues:
                    break
                
                # Filter out pull requests (GitHub API returns both)
                issues = [issue for issue in issues if "pull_request" not in issue]
                all_issues.extend(issues)
                
                print(f"   Page {page}: +{len(issues)} issues (total: {len(all_issues)})")
                
                # Check rate limit
                remaining = int(response.headers.get("X-RateLimit-Remaining", 999))
                if remaining < 10:
                    print(f"     Rate limit low: {remaining} remaining")
                
                # Stop if we hit max_issues
                if max_issues and len(all_issues) >= max_issues:
                    all_issues = all_issues[:max_issues]
                    break
                
                # Check if there's a next page
                link_header = response.headers.get("Link", "")
                if 'rel="next"' not in link_header:
                    break
                
                page += 1
                await asyncio.sleep(0.5)  # Be nice to GitHub
                
            except httpx.HTTPError as e:
                print(f" HTTP error: {e}")
                break
        
        print(f" Fetched {len(all_issues)} issues from {owner}/{repo}")
        return all_issues
    
    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()


class TextCleaner:
    """Clean and process issue text for ML."""
    
    @staticmethod
    def clean_issue_text(title: str, body: Optional[str]) -> tuple[str, bool, bool]:
        """Clean issue text and return (cleaned_text, has_code_block, has_stack_trace)."""
        if not body:
            return title.strip(), False, False
        
        text = f"{title}\n\n{body}"
        
        # Detect code blocks and stack traces before removing
        has_code_block = bool(re.search(r"```[\s\S]*?```|`[^`]+`", text))
        has_stack_trace = bool(re.search(r"at .+\(.+:\d+:\d+\)|File \".+\", line \d+", text))
        
        # Remove code blocks but keep a marker
        text = re.sub(r"```[\s\S]*?```", "[CODE_BLOCK]", text)
        text = re.sub(r"`[^`]+`", "[CODE]", text)
        
        # Truncate long stack traces
        lines = text.split("\n")
        cleaned_lines = []
        in_stack_trace = False
        stack_trace_lines = 0
        
        for line in lines:
            if re.match(r"\s*(at |File \"|Traceback|  File)", line):
                if not in_stack_trace:
                    cleaned_lines.append("[STACK_TRACE]")
                    in_stack_trace = True
                stack_trace_lines += 1
                if stack_trace_lines <= 3:  # Keep first 3 lines
                    cleaned_lines.append(line)
            else:
                in_stack_trace = False
                stack_trace_lines = 0
                cleaned_lines.append(line)
        
        text = "\n".join(cleaned_lines)
        
        # Remove markdown formatting
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)  # Images
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # Links
        text = re.sub(r"[*_]{1,2}([^*_]+)[*_]{1,2}", r"\1", text)  # Bold/italic
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)  # Headers
        
        # Remove HTML
        text = re.sub(r"<[^>]+>", "", text)
        
        # Normalize whitespace
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
        text = re.sub(r" +", " ", text)
        
        # Limit length (for embedding model context)
        max_length = 2000
        if len(text) > max_length:
            text = text[:max_length] + "..."
        
        return text.strip(), has_code_block, has_stack_trace


async def save_repository(session, owner: str, name: str, github_id: int) -> Repository:
    """Save or get existing repository."""
    full_name = f"{owner}/{name}"
    
    # Check if exists
    result = await session.execute(
        select(Repository).where(Repository.full_name == full_name)
    )
    repo = result.scalar_one_or_none()
    
    if repo:
        return repo
    
    # Create new
    repo = Repository(
        github_id=github_id,
        owner=owner,
        name=name,
        full_name=full_name,
        is_active=True,
    )
    session.add(repo)
    await session.flush()
    return repo


async def save_issues(session, repo: Repository, issues_data: list[dict]) -> int:
    """Save issues to database and return count of new issues."""
    new_count = 0
    
    for issue_data in issues_data:
        # Check if exists
        result = await session.execute(
            select(Issue).where(
                Issue.repository_id == repo.id,
                Issue.github_id == issue_data["id"],
            )
        )
        existing = result.scalar_one_or_none()
        
        if existing:
            continue  # Skip duplicates
        
        # Extract labels
        labels = [label["name"] for label in issue_data.get("labels", [])]
        labels_json = json.dumps(labels) if labels else None
        
        # Clean text
        title = issue_data["title"]
        body = issue_data.get("body")
        body_cleaned, has_code_block, has_stack_trace = TextCleaner.clean_issue_text(title, body)
        
        # Parse dates (remove timezone info for SQLAlchemy)
        created_at = datetime.fromisoformat(issue_data["created_at"].replace("Z", "+00:00")).replace(tzinfo=None)
        updated_at = datetime.fromisoformat(issue_data["updated_at"].replace("Z", "+00:00")).replace(tzinfo=None)
        closed_at = None
        if issue_data.get("closed_at"):
            closed_at = datetime.fromisoformat(issue_data["closed_at"].replace("Z", "+00:00")).replace(tzinfo=None)
        
        # Check for duplicate markers in body
        duplicate_of = None
        if body:
            # Look for "Duplicate of #123" patterns
            match = re.search(r"duplicate\s+of\s+#(\d+)", body, re.IGNORECASE)
            if match:
                duplicate_of = int(match.group(1))
        
        # Create issue
        issue = Issue(
            repository_id=repo.id,
            github_id=issue_data["id"],
            number=issue_data["number"],
            title=title,
            body=body,
            body_cleaned=body_cleaned,
            state=issue_data["state"],
            labels=labels_json,
            author=issue_data["user"]["login"] if issue_data.get("user") else None,
            created_at=created_at,
            updated_at=updated_at,
            closed_at=closed_at,
            has_code_block=has_code_block,
            has_stack_trace=has_stack_trace,
            duplicate_of=duplicate_of,
        )
        session.add(issue)
        new_count += 1
    
    await session.commit()
    return new_count


async def generate_report(session) -> None:
    """Generate and print data quality report."""
    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    
    # Total counts
    repo_result = await session.execute(select(Repository))
    repositories = repo_result.scalars().all()
    
    issue_result = await session.execute(select(Issue))
    issues = issue_result.scalars().all()
    
    print(f"\n Summary:")
    print(f"   Repositories: {len(repositories)}")
    print(f"   Total Issues: {len(issues)}")
    
    if not issues:
        print("\n  No issues found!")
        return
    
    # State breakdown
    state_counts = Counter(issue.state for issue in issues)
    print(f"\n State Distribution:")
    for state, count in state_counts.most_common():
        pct = (count / len(issues)) * 100
        print(f"   {state}: {count} ({pct:.1f}%)")
    
    # Label distribution
    all_labels = []
    for issue in issues:
        if issue.labels:
            all_labels.extend(json.loads(issue.labels))
    
    label_counts = Counter(all_labels)
    print(f"\n  Top 15 Labels:")
    for label, count in label_counts.most_common(15):
        pct = (count / len(issues)) * 100
        print(f"   {label}: {count} ({pct:.1f}%)")
    
    # Issues without labels
    no_labels = sum(1 for issue in issues if not issue.labels or issue.labels == "[]")
    print(f"\n   Unlabeled: {no_labels} ({(no_labels/len(issues))*100:.1f}%)")
    
    # Date range
    dates = [issue.created_at for issue in issues if issue.created_at]
    if dates:
        print(f"\n Date Range:")
        print(f"   Oldest: {min(dates).strftime('%Y-%m-%d')}")
        print(f"   Newest: {max(dates).strftime('%Y-%m-%d')}")
    
    # Text features
    with_code = sum(1 for issue in issues if issue.has_code_block)
    with_stack_trace = sum(1 for issue in issues if issue.has_stack_trace)
    duplicates = sum(1 for issue in issues if issue.duplicate_of is not None)
    
    print(f"\n Text Features:")
    print(f"   Has code blocks: {with_code} ({(with_code/len(issues))*100:.1f}%)")
    print(f"   Has stack traces: {with_stack_trace} ({(with_stack_trace/len(issues))*100:.1f}%)")
    print(f"   Marked as duplicate: {duplicates} ({(duplicates/len(issues))*100:.1f}%)")
    
    # Per-repository breakdown
    print(f"\n Per-Repository:")
    for repo in repositories:
        repo_issues = [i for i in issues if i.repository_id == repo.id]
        open_count = sum(1 for i in repo_issues if i.state == "open")
        closed_count = sum(1 for i in repo_issues if i.state == "closed")
        print(f"   {repo.full_name}:")
        print(f"      Total: {len(repo_issues)} (open: {open_count}, closed: {closed_count})")
    
    print("\n" + "=" * 60)
    print(" Data collection complete!")
    print("=" * 60)


async def main():
    """Main entry point."""
    # Repositories to fetch from
    REPOS = [
        ("microsoft", "vscode", 300),  # (owner, name, max_issues)
        ("facebook", "react", 300),
        ("vercel", "next.js", 300),
    ]
    
    client = GitHubClient()
    
    try:
        # Check rate limit
        rate_limit = await client.get_rate_limit()
        core_limit = rate_limit["resources"]["core"]
        print(f"\n GitHub API Rate Limit:")
        print(f"   Remaining: {core_limit['remaining']}/{core_limit['limit']}")
        print(f"   Resets at: {datetime.fromtimestamp(core_limit['reset']).strftime('%Y-%m-%d %H:%M:%S')}")
        
        async with AsyncSessionLocal() as session:
            for owner, name, max_issues in REPOS:
                # Fetch issues from GitHub
                issues_data = await client.fetch_issues(owner, name, state="all", max_issues=max_issues)
                
                if not issues_data:
                    print(f"  No issues fetched from {owner}/{name}")
                    continue
                
                # Get repository info
                repo_url = f"{client.base_url}/repos/{owner}/{name}"
                repo_data = await client.client.get(repo_url)
                repo_data.raise_for_status()
                repo_info = repo_data.json()
                
                # Save to database
                repo_obj = await save_repository(session, owner, name, repo_info["id"])
                new_count = await save_issues(session, repo_obj, issues_data)
                
                print(f" Saved {new_count} new issues to database")
            
            # Generate report
            await generate_report(session)
        
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())

