"""Render bounded engine notice text for structural response processors."""

from __future__ import annotations

NOTICE_HEADING = "PII protection notice"


def notice_title(status: str) -> str:
    """Keep the prefix stable for the guard and chat clients."""
    return f"{NOTICE_HEADING} — {status} — powered by neurwerk"


def render_notice(messages: list[str], report: str = "", *, status: str) -> str:
    """Keep important messages visible even when the report is collapsed."""
    sections = [message.strip() for message in messages if message.strip()]
    if report := report.strip():
        sections.append(f"<details>\n<summary>Show details</summary>\n\n{report}\n\n</details>")
    if not sections:
        return ""
    return f"\n\n---\n**{notice_title(status)}**\n\n" + "\n\n".join(sections)
