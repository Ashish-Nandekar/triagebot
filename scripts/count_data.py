"""Quick script to count data in database."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import func, select

from app.db import AsyncSessionLocal, Issue, Repository


async def main():
    async with AsyncSessionLocal() as session:
        # Count repositories
        result = await session.execute(select(func.count()).select_from(Repository))
        repo_count = result.scalar()
        
        # Count issues
        result = await session.execute(select(func.count()).select_from(Issue))
        issue_count = result.scalar()
        
        # Count by state
        result = await session.execute(
            select(Issue.state, func.count()).select_from(Issue).group_by(Issue.state)
        )
        state_counts = dict(result.all())
        
        print(f"Repositories: {repo_count}")
        print(f"Issues: {issue_count}")
        print(f"  Open: {state_counts.get('open', 0)}")
        print(f"  Closed: {state_counts.get('closed', 0)}")


if __name__ == "__main__":
    asyncio.run(main())
