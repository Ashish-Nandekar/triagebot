"""Tests for the GitHub issue collection helpers."""

import httpx
import pytest

from scripts.fetch_issues import GitHubClient, TextCleaner


def test_clean_issue_text_marks_code_and_stack_traces():
    cleaned, has_code, has_stack = TextCleaner.clean_issue_text(
        "Crash on startup", "Example: ```python\nraise RuntimeError()\n```\n at app.py(x.py:4:2)"
    )

    assert has_code is True
    assert has_stack is True
    assert "[CODE_BLOCK]" in cleaned
    assert "[STACK_TRACE]" in cleaned


def test_clean_issue_text_handles_missing_body():
    assert TextCleaner.clean_issue_text("  Title  ", None) == ("Title", False, False)


@pytest.mark.asyncio
async def test_fetch_issues_follows_pages_and_excludes_pull_requests(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params["page"]
        if page == "1":
            return httpx.Response(
                200,
                json=[
                    {"id": 1, "title": "issue"},
                    {"id": 2, "title": "pull", "pull_request": {}},
                ],
                headers={
                    "Link": '<https://api.github.com/repos/o/r/issues?page=2>; rel="next"'
                },
            )
        return httpx.Response(200, json=[{"id": 3, "title": "next page"}])

    client = GitHubClient(token="test-token")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("scripts.fetch_issues.asyncio.sleep", _no_sleep)

    try:
        result = await client.fetch_issues("o", "r")
    finally:
        await client.close()

    assert [issue["id"] for issue in result] == [1, 3]


async def _no_sleep(_seconds):
    return None
