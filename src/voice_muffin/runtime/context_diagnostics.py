# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared, evidence-only context diagnostics for panels and copied explanations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from voice_muffin.insertion.context_view import InsertionCaptureDiagnostics
from voice_muffin.runtime.explanation_wording import CONTINUITY_REASON_WORDING

ContextSide = Literal["left", "right"]


def capture_diagnostic_fields(
    capture: InsertionCaptureDiagnostics | None,
) -> dict[str, str]:
    """Flatten only the selected capture, never a neighboring log event."""

    if capture is None:
        return {"capture_source": "unknown"}
    quality = capture.quality
    caret = quality.caret
    values = {
        "capture_source": capture.source,
        "capture_snapshot_id": capture.snapshot_id,
        "capture_backend": capture.backend,
        "capture_content_status": capture.content_status,
        "capture_app_rule_applied": str(capture.app_rule_applied).lower(),
        "capture_unavailable_fields": ",".join(quality.unavailable_fields) or "none",
        "capture_permission_denied_fields": ",".join(quality.permission_denied_fields) or "none",
        "capture_approximate_fields": ",".join(quality.approximate_fields) or "none",
        "capture_errors": ",".join(_diagnostic_code(error) for error in quality.errors) or "none",
        "capture_caret_source": caret.source,
        "capture_caret_active": _optional_bool(caret.active),
        "capture_caret_contained": _optional_bool(caret.contained),
        "capture_caret_repair": caret.repair,
        "capture_caret_retry": caret.retry_disposition,
        "capture_caret_retry_skip_reason": caret.retry_skip_reason or "none",
        "capture_caret_retry_yield_ms": str(caret.retry_yield_applied_ms),
        # repr preserves exact provider text, including newlines, in one logical
        # diagnostic line. The runtime already applies explicit text policy.
        "capture_error_details": repr(quality.errors) if quality.errors else "none",
    }
    for side in ("left", "right"):
        status, reason, codes = _side_capture_issue(capture, side)
        values[f"{side}_capture_status"] = status
        values[f"{side}_capture_reason"] = reason
        values[f"{side}_capture_codes"] = ",".join(codes) or "none"
    return values


def _optional_bool(value: bool | None) -> str:
    return "unknown" if value is None else str(value).lower()


def _diagnostic_code(detail: str) -> str:
    """Keep a stable diagnostic code alongside the full provider details."""

    code = detail.partition(":")[0].strip()[:96]
    if code and code.isascii() and all(
        character.islower() or character.isdigit() or character in "_.-"
        for character in code
    ):
        return code
    return "provider_detail"


_SUMMARY_REASON_KEYS = ("reason", "retry_trigger", "trigger", "hresult")


def _detail_reason(detail: str) -> str | None:
    """Surface the provider's own reason token without its full field dump."""

    values = dict(
        token.partition("=")[::2]
        for token in detail.split()
        if "=" in token
    )
    for key in _SUMMARY_REASON_KEYS:
        value = values.get(key, "").strip("'\"")
        if value:
            return value[:48]
    return None


def capture_error_summary(errors: tuple[str, ...], *, limit: int = 3) -> str:
    """Compress provider failures to codes and counts for one panel line.

    Panels cannot carry the full provider text: a single capture failure can
    include kilobytes of range and preview fields. Copy and JSON keep the exact
    details, so this only has to identify what failed and why.
    """

    grouped: dict[str, int] = {}
    for detail in errors:
        reason = _detail_reason(detail)
        code = _diagnostic_code(detail)
        label = code if reason is None else f"{code} ({reason})"
        grouped[label] = grouped.get(label, 0) + 1
    if not grouped:
        return "none"
    shown = [
        label if count == 1 else f"{label} x{count}"
        for label, count in list(grouped.items())[:limit]
    ]
    omitted = len(grouped) - len(shown)
    if omitted > 0:
        shown.append(f"+{omitted} more")
    return ", ".join(shown)


def _side_capture_issue(
    capture: InsertionCaptureDiagnostics,
    side: ContextSide,
) -> tuple[str, str, tuple[str, ...]]:
    """Qualify each side independently and attribute only relevant failures."""

    statuses = (capture.content_status, getattr(capture, f"{side}_status"))
    status = next(
        (
            value
            for value in ("permission_denied", "not_requested", "approximate", "unavailable")
            if value in statuses
        ),
        "available",
    )
    if capture.app_rule_applied:
        return status, "app_rule", ()
    if status == "available":
        return status, "available", ()
    if capture.source == "disabled":
        return status, "context_disabled", ("context_disabled",)

    details = tuple(
        detail
        for detail in capture.quality.errors
        if _failure_applies_to_side(detail, side)
    )
    codes = tuple(dict.fromkeys(_diagnostic_code(detail) for detail in details))
    directional_field = "surrounding_text.before" if side == "left" else "surrounding_text.after"
    denied = any(
        field in {"text", "surrounding_text", "surrounding_text.content", directional_field,
                  f"surrounding_text.{side}_edge"}
        or field.startswith("selection.")
        for field in capture.quality.permission_denied_fields
    )
    if status == "permission_denied" or denied or any(
        "hresult=0x80070005" in detail.lower() for detail in details
    ):
        return "permission_denied", "permission_denied", codes
    if status == "not_requested":
        return status, "not_requested", codes
    if any(
        any(token in code for token in ("timeout", "timed_out", "deadline_expired"))
        for code in codes
    ):
        return status, "timeout", codes
    if any("unsupported" in code or "not_supported" in code for code in codes):
        return status, "unsupported", codes
    if status == "approximate":
        return status, "approximate", codes
    if any(
        "mismatch" in code or "inconsistent" in code or "changed_during_capture" in code
        for code in codes
    ):
        return status, "inconsistent", codes
    if any("unavailable" in code for code in codes):
        return status, "provider_unavailable", codes
    if codes:
        return status, "capture_failed", codes
    reason = "boundary_unavailable" if capture.content_status == "available" else "unavailable"
    return status, reason, ()


def _failure_applies_to_side(detail: str, side: ContextSide) -> bool:
    """Avoid blaming a document or opposite-side failure for this boundary."""

    code = _diagnostic_code(detail)
    markers = (
        "failed", "failure", "unavailable", "unsupported", "not_supported",
        "timed_out", "timeout", "deadline_expired", "denied", "blocked",
        "mismatch", "inconsistent", "error", "exhausted", "closed", "abandoned",
        "changed_during_capture",
    )
    if not any(marker in code for marker in markers):
        return False
    own = "before" if side == "left" else "after"
    other = "after" if side == "left" else "before"
    other_side = "right" if side == "left" else "left"
    if code.startswith((f"surrounding_text.{other}", f"surrounding_text.{other_side}")):
        return False
    if code.startswith((f"surrounding_text.{own}", "surrounding_text.", "selection.")):
        return True
    if code.startswith(("uia_deadline_expired", "uia_timeout")) and ":" in detail:
        operation = detail.partition(":")[2].strip()
        # A before-side abort also prevents reading after; an after-side abort
        # does not explain a separate before-side failure.
        if operation.startswith("surrounding_text."):
            return side == "right" or not operation.startswith("surrounding_text.after")
        return operation.startswith(("selection.", "focus."))
    return code.startswith(("text_capture_", "capture_", "uia_", "focus_capture_", "caret_retry_"))


def context_retry_annotation(
    fields: Mapping[str, str],
    *,
    context_source: str | None = None,
) -> str | None:
    """Describe retry activity only when a caret mismatch triggered it."""

    retry = fields.get("capture_caret_retry", "")
    yield_ms = fields.get("capture_caret_retry_yield_ms", "")
    if retry == "repaired":
        # A repaired caret can coexist with an unrelated unavailable side; do
        # not imply that the unavailable side itself recovered.
        if context_source not in {None, "captured"}:
            return None
        if yield_ms == "0":
            return "recovered on immediate retry"
        if yield_ms:
            return f"recovered on retry after {yield_ms} ms"
        return "recovered on retry"
    if retry == "still_mismatched":
        if yield_ms == "0":
            return "immediate retry still mismatched"
        if yield_ms:
            return f"retry still mismatched after {yield_ms} ms"
        return "retry still mismatched"
    if retry != "not_attempted":
        return None
    return {
        "deadline_insufficient": "retry skipped: insufficient time",
        "reacquire_failed": "retry failed to reacquire the control",
        "identity_changed": "focused control changed before retry",
    }.get(fields.get("capture_caret_retry_skip_reason", ""))


def context_source_label(
    source: str,
    capture_source: str = "unknown",
    *,
    retry_annotation: str | None = None,
) -> str:
    """Name application capture separately from retained, inferred dictation."""

    if source == "captured":
        origin = {
            "fresh": "fresh",
            "prefetch": "prefetched",
            "execution_observation": "after command",
            "degraded": "degraded capture",
            "disabled": "disabled capture",
        }.get(capture_source, "source unknown")
        retry = "" if retry_annotation is None else f"; {retry_annotation}"
        return f"Captured from app ({origin}{retry}):"
    label = {
        "dictation_continuity": "Inferred from last dictation",
        "app_rule": "Application rule",
        "unavailable": "No usable context",
    }.get(source, source.replace("_", " ").title())
    if retry_annotation is None:
        return label
    retry = (
        retry_annotation
        if source == "unavailable"
        else f"app context {retry_annotation}"
    )
    return f"{label} ({retry})"


def context_note(fields: Mapping[str, str], side: ContextSide) -> str | None:
    """Explain capture and inference independently, using the renderer decision."""

    source = fields.get(f"{side}_context_source", "unavailable")
    if source not in {"unavailable", "dictation_continuity"}:
        return None
    reason = fields.get(f"{side}_capture_reason", "unknown")
    app = "Application UIA" if fields.get("capture_backend") == "windows" else "Application"
    wording = {
        "unknown": "Application capture diagnostics were not recorded",
        "app_rule": "Application rule replaced provider context",
        "available": "Application context was captured but not used for this insertion",
        "context_disabled": "Application context capture was disabled",
        "not_requested": "Application text capture was not requested",
        "permission_denied": f"{app} text capture was denied permission",
        "timeout": f"{app} text capture timed out",
        "unsupported": f"{app} text capture operation was unsupported",
        "approximate": "Application text evidence was approximate, not usable context",
        "inconsistent": "Application returned conflicting text or cursor information",
        "provider_unavailable": f"{app} text capture provider was unavailable",
        "capture_failed": f"{app} text capture failed",
        "boundary_unavailable": (
            "Application supplied text but not a usable caret-side boundary; "
            "the provider did not report a specific cause"
        ),
        "unavailable": (
            "Application did not provide usable adjacent text; "
            "the provider did not report a specific cause"
        ),
    }.get(reason, "Application context was unavailable; its cause was not recorded")
    if reason == "available" and fields.get("resolution_mode") in {
        "exact", "exact_seed", "inferred_left"
    }:
        wording = "Application context was captured but deliberately excluded by the dictation fallback"
    if reason == "inconsistent":
        codes = fields.get(f"{side}_capture_codes", "").split(",")
        if "capture_changed_during_capture" in codes:
            wording = "Application context changed during text capture"
        elif "caret_retry_still_mismatched" in codes:
            # A mismatch does not prove cursor movement; its position could
            # not be verified. New records show the typed retry on the context
            # line; retain this wording for older records without that field.
            wording = (
                ""
                if fields.get("capture_caret_retry") == "still_mismatched"
                else "Application text capture could not verify the cursor position after retrying"
            )
    sentences = [] if not wording else [wording + "."]
    if side == "right":
        sentences.append("Right-side context is never inferred.")
    elif source == "unavailable":
        sentences.append(_inference_note(fields))
    return " ".join(sentences) or None


def _inference_note(fields: Mapping[str, str]) -> str:
    """Keep an earlier clear cause distinct from this attempt's resolution."""

    reason = fields.get("resolution_reason", "unavailable")
    if reason in {"unavailable", "none", ""}:
        return "Inference decision was not recorded."
    cause = fields.get("continuity_unavailable_reason", "unavailable")
    if reason == "no_chain" and cause not in {"unavailable", "none", ""}:
        wording = "previous continuity was not retained: " + _continuity_wording(cause)
    else:
        wording = _continuity_wording(reason)
        if reason.startswith("lease_changed_") and cause not in {"unavailable", "none", ""}:
            wording += ": " + _continuity_wording(cause)
    return f"No inferred dictation: {wording}."


def _continuity_wording(reason: str) -> str:
    if reason.startswith("attempt_failed:"):
        return "the previous insertion failed and its continuity was cleared"
    return CONTINUITY_REASON_WORDING.get(reason, reason.replace("_", " "))
