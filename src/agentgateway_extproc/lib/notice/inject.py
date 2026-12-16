"""Render bounded engine notice text for structural response processors."""

from __future__ import annotations

NOTICE_HEADING = "PII protection notice"
WARNING_STATUS = "⚠\ufe0e Warning"


def notice_title(status: str) -> str:
    """Keep the prefix stable for the guard and chat clients."""
    return f"{NOTICE_HEADING} — {status} — powered by neurwerk"


def render_notice(messages: list[str], report: str = "", *, status: str) -> str:
    """Keep important messages visible even when the report is collapsed."""
    sections = [message.strip() for message in messages if message.strip()]
    title = notice_title(status)
    if report := report.strip():
        summary = "Show details" if sections else title
        details = f"<details>\n<summary>{summary}</summary>\n\n{report}\n\n</details>"
        if not sections:
            return f"\n\n---\n{details}"
        sections.append(details)
    if not sections:
        return ""
    return f"\n\n---\n**{title}**\n\n" + "\n\n".join(sections)
