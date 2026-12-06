"""Inspect database schema and report statistics."""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text

from app.db import AsyncSessionLocal


async def inspect_database():
    """Inspect database schema and show statistics."""
    async with AsyncSessionLocal() as session:
        print("=" * 60)
        print("DATABASE SCHEMA INSPECTION")
        print("=" * 60)
        print()

        # Check pgvector extension
        print(" Extensions:")
        result = await session.execute(
            text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector'")
        )
        extensions = result.fetchall()
        for ext in extensions:
            print(f"   {ext[0]} v{ext[1]}")
        print()

        # List tables
        print(" Tables:")
        result = await session.execute(
            text(
                """
                SELECT tablename 
                FROM pg_tables 
                WHERE schemaname = 'public' 
                ORDER BY tablename
                """
            )
        )
        tables = result.fetchall()
        for table in tables:
            print(f"   {table[0]}")
        print()

        # Show table details
        for table_name in ["repositories", "issues", "predictions", "feedback"]:
            print(f" Table: {table_name}")

            # Columns
            result = await session.execute(
                text(
                    f"""
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_name = '{table_name}'
                    ORDER BY ordinal_position
                    """
                )
            )
            columns = result.fetchall()
            print("  Columns:")
            for col in columns:
                nullable = "NULL" if col[2] == "YES" else "NOT NULL"
                print(f"    - {col[0]}: {col[1]} ({nullable})")

            # Indexes
            result = await session.execute(
                text(
                    f"""
                    SELECT indexname, indexdef
                    FROM pg_indexes
                    WHERE tablename = '{table_name}'
                    ORDER BY indexname
                    """
                )
            )
            indexes = result.fetchall()
            if indexes:
                print("  Indexes:")
                for idx in indexes:
                    print(f"    - {idx[0]}")

            # Row count
            result = await session.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
            count = result.scalar()
            print(f"  Rows: {count}")
            print()

        print("=" * 60)
        print(" Database schema is ready!")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(inspect_database())

