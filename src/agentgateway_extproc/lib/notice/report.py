"""Pure rendering for the engine's detailed PII report."""

from __future__ import annotations

from agentgateway_extproc.lib.notice.analysis import render_analysis_notice
from agentgateway_extproc.lib.notice.inject import WARNING_STATUS, render_notice
from agentgateway_extproc.lib.notice.preferences import DEFAULT_PREFERENCES, NoticePreferences
from agentgateway_extproc.models.engine import (
    AnalysisMetadata,
    PIIReport,
    PIIReportRow,
    VisualFindings,
)

_ACTION_STATUS = {
    "reversible_replace": "◈ Tokenized",
    "encrypt": "◈ Encrypted",
    "mask": "◈ Masked",
    "redact": "◈ Redacted",
    "hash": "◈ Hashed",
    "replace": "◈ Replaced",
}


def render_report(
    report: PIIReport,
    analysis: AnalysisMetadata,
    restored_counts: dict[str, int],
    *,
    decision: str,
    route_class: str | None,
    visual_findings: VisualFindings | None = None,
    text_pii_enabled: bool = True,
    images_forwarded: bool | None = None,
    preferences: NoticePreferences = DEFAULT_PREFERENCES,
    messages: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
) -> str:
    """Render provenance and per-entity counts without including literal PII."""
    if not preferences.notices_enabled:
        return ""
    alerts, lines = _scan_sections(
        messages, warnings, analysis, visual_findings, text_pii_enabled, preferences
    )
    rows = [row for row in report.rows if row_visible(row, preferences)]
    show_result = bool(rows) or (not report.rows and decision == "pass" and preferences.show_no_pii)
    if show_result and analysis.source == "cached_decision":
        alerts.append(
            "Entity rows describe the cached policy decision; current-request PII analysis "
            "was skipped."
        )
    elif show_result and analysis.cached_decision_applied and preferences.show_reroutes:
        lines.append(
            "Routing includes a cached policy decision; entity rows describe the current request."
        )
    rerouted = decision == "reroute" and preferences.show_reroutes
    if any(row.action == "text-only" for row in rows) and not warnings and decision != "block":
        alerts.append("Images were withheld. Only extracted text was forwarded.")
    scanned = (
        analysis.scan_performed
        and text_pii_enabled
        and show_result
        and len(rows) == len(report.rows)
    )
    status = _status(rows, decision, rerouted, bool(alerts), scanned)
    if rerouted and route_class:
        route_label = "self-hosted model" if route_class == "local" else f"`{route_class}`"
        alerts.append(f"Effective route: {route_label}.")
    if rows:
        lines.extend(
            [
                "| Entity | Request | Response |",
                "| --- | --- | --- |",
                *[
                    _render_row(
                        row,
                        restored_counts.get(row.entity_type, 0),
                        decision=decision,
                        images_forwarded=images_forwarded,
                    )
                    for row in rows
                ],
            ]
        )
    return render_notice(alerts, "\n".join(lines), status=status)


def _scan_sections(
    messages: tuple[str, ...],
    warnings: tuple[str, ...],
    analysis: AnalysisMetadata,
    visual_findings: VisualFindings | None,
    text_pii_enabled: bool,
    preferences: NoticePreferences,
) -> tuple[list[str], list[str]]:
    """Only fold known routine prose. Custom policy messages may contain warnings."""
    alerts = list(warnings)
    lines: list[str] = []
    for message in messages:
        if message == "Sensitive data was detected and passed through by policy.":
            continue
        if message in {
            "No sensitive data was detected by the configured policy.",
            "Note: Sensitive data in this conversation was anonymized.",
        }:
            lines.extend([message, ""])
        else:
            alerts.append(message)
    if preferences.show_timing and (operational := render_analysis_notice(analysis)):
        lines.append(operational)
    if visual_findings is not None:
        faces = visual_findings.faces
        if face_status_visible(faces.scan_status, faces.count, preferences):
            if not text_pii_enabled:
                alerts.append("Text PII analysis was disabled.")
            if faces.scan_status == "complete":
                lines.append(f"Face scan completed: {faces.count} detected.")
            elif faces.scan_status == "not_scanned":
                alerts.append("Faces were not scanned.")
            else:
                alerts.append("Face scan failed.")
    return alerts, lines


def _status(
    rows: list[PIIReportRow],
    decision: str,
    rerouted: bool,
    has_alerts: bool,
    scanned: bool,
) -> str:
    """Only claim a clean scan or protection when the visible evidence supports it."""
    if decision == "block" or any(row.action == "block" for row in rows):
        return "✕ Blocked"
    if rerouted:
        return "↪ Rerouted"
    if has_alerts or any(row.action == "text-only" for row in rows):
        return WARNING_STATUS
    if scanned:
        actions = {row.action for row in rows if row.transformed_count}
        if len(actions) == 1:
            return _ACTION_STATUS.get(actions.pop(), "◈ Shielded")
        if actions:
            return "◈ Shielded"
        if decision == "pass":
            return "✓ Passed" if rows else "✓ OK"
    return "Report"


def row_visible(row: PIIReportRow, preferences: NoticePreferences) -> bool:
    """Show face counts only with both face and action visibility enabled."""
    if row.entity_type == "FACE" and not preferences.show_detected_faces:
        return False
    if row.action == "pass":
        return preferences.show_pass
    if row.action == "reroute":
        return preferences.show_reroutes
    return preferences.show_changes


def face_status_visible(status: str, count: int | None, preferences: NoticePreferences) -> bool:
    """Keep a skipped scan distinct from a completed zero-count scan."""
    if status == "complete":
        return preferences.show_detected_faces if count else preferences.show_no_faces
    if status == "not_scanned":
        return preferences.show_unscanned_faces
    return True  # A failed scan is a safety warning, never a clean result.


def _render_row(
    row: PIIReportRow, restored_count: int, *, decision: str, images_forwarded: bool | None
) -> str:
    request = _request_cell(row, blocked=decision == "block", images_forwarded=images_forwarded)
    response = f"{restored_count} restored" if restored_count else "-"
    return f"| {_label(row.entity_type)} | {request} | {response} |"


def _request_cell(row: PIIReportRow, *, blocked: bool, images_forwarded: bool | None) -> str:
    prefix = f"`{row.action}`: {row.detected_count} detected"
    if blocked and row.action in {"reroute", "text-only"}:
        return f"{prefix}; not forwarded (request blocked)"
    if row.entity_type == "FACE":
        if row.action == "reroute":
            if images_forwarded is False:
                return (
                    f"{prefix}; images withheld; extracted text forwarded to approved "
                    "self-hosted model"
                )
            return f"{prefix}; images forwarded to approved self-hosted model without masking"
        if row.action == "text-only":
            return f"{prefix}; all request images withheld; extracted text only"
        return f"{prefix}; images blocked"
    if row.action == "reroute":
        if not row.transformed_count:
            return f"{prefix}; forwarded without masking"
        return f"{prefix}; {row.transformed_count} masked ({row.unique_transformed_count} unique)"
    if not row.transformed_count:
        return prefix
    return f"{prefix}; {row.transformed_count} transformed ({row.unique_transformed_count} unique)"


def _label(entity_type: str) -> str:
    return entity_type.lower().replace("_", " ").title()
