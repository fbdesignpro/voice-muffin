# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared user-facing wording for explanation renderers.

This module is intentionally presentation-only and dependency-light.  The
legacy concise renderer and the GUI-ready presenter import the same immutable
registries so wording has one owner.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

DICTATION_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "selection_state_unknown": (
            "the selection state could not be classified, so we could not "
            "tell which target to use"
        ),
        "scope_unstable": (
            "the target scope changed while it was being classified"
        ),
        "no_record": (
            "there is no retained last-dictation record to act on"
        ),
        "scope_changed": "focus moved away from the recorded target",
        "target_not_editable": "the target is known not to be editable",
        # Compatibility-only wording. Password classification is observe-only.
        "target_is_password": (
            "a legacy registered password refusal was reported; live password "
            "classification is observe-only"
        ),
        "verification_unavailable": (
            "the target text could not be read for verification"
        ),
        "span_not_tappable": (
            "the recorded text span could not be selected safely"
        ),
        "text_not_adjacent": (
            "the expected text was not found touching the caret; the caret, "
            "user text, or application formatting may have changed, or the "
            "text before the caret was not captured"
        ),
        "selection_failed": (
            "the platform could not establish the requested selection"
        ),
        "selection_mismatch": (
            "readback did not match the text that was selected"
        ),
        "no_correction_candidates": "no correction alternatives were available",
        "chooser_unavailable": "the correction chooser could not be shown",
        "correction_target_changed": (
            "the offered target changed, so no text was replaced; selection and "
            "caret recovery may have been attempted"
        ),
        "transform_no_op": (
            "the requested transform would not change the target text"
        ),
        "effect_failed": (
            "the edit was sent but the platform did not report completion"
        ),
        "state_publication_failed": (
            "the edit was sent, but the updated last-dictation state could "
            "not be published"
        ),
    }
)


RECORD_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "created_from_dictation": (
            "created the last-dictation record from this dictation"
        ),
        "replaced_from_dictation": (
            "replaced the last-dictation record with this dictation"
        ),
        "replaced_from_record_transform": (
            "updated the last-dictation record after transforming last "
            "dictation"
        ),
        "created_from_selection_transform": (
            "created the last-dictation record from the transformed selection"
        ),
        "replaced_from_selection_transform": (
            "replaced the last-dictation record with the transformed selection"
        ),
        "cleared_after_delete": (
            "cleared the last-dictation record after verified deletion"
        ),
        "cleared_post_effect_failure": (
            "cleared the last-dictation record as a post-effect fail-safe"
        ),
        # Compatibility-only wording. Password classification is observe-only.
        "suppressed_password": (
            "legacy password suppression disposition was recorded "
            "(unreachable live)"
        ),
        "suppressed_privacy": (
            "did not retain a record because capture privacy denied it"
        ),
        "suppressed_empty_intrinsic": (
            "did not retain a record because the intrinsic inserted span was "
            "empty"
        ),
    }
)


RECOGNITION_STATUS_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "success": "recognized",
        "no_speech": "no speech was detected",
        "no_text": "speech produced no text",
        "overflow": "audio input overflowed",
        "deadline_exceeded": "recognition missed its deadline",
        "recognizer_error": "the recognizer reported an error",
        "cancelled": "recognition was cancelled",
        "stopped": "recognition stopped",
        "source_overloaded": "the recognition source was overloaded",
        "disabled": "the recognition source was disabled",
    }
)


SHOW_ERROR_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "number_out_of_range": "No such cell",
        "number_unavailable": "Cell is not available",
        "number_unmapped": "No such cell",
        "unknown_consumed": "Invalid show number",
        "constrained_unknown": "Could not recognize a complete show number",
        "general_number_mismatch": "Recognizers disagreed",
        "general_non_numeric": "General recognition was not a complete number",
        "general_unavailable": "General recognition is unavailable",
        "routing_changed": "Show mode changed before the action",
        "show_not_ready": "Show hints are not ready",
        "show_refresh_in_progress": "Show hints are refreshing",
        "show_snapshot_changed": "Show hints changed before the action",
        "show_click_unavailable": "Show clicking is unavailable",
        "show_click_refused": "Show click was refused",
        "show_click_error": "Show click failed",
        "show_click_partial_failure": "Show click only partly completed",
        "show_resolution_failed": "Show number could not be resolved",
    }
)


GRID_ERROR_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "grid_label_not_displayed": "No such cell",
        "invalid_code": "Invalid grid coordinate",
        "ambiguous_code": "Ambiguous grid coordinate",
        "unknown_or_unbounded": "Could not recognize a complete grid coordinate",
        "repeated_modifier": "Repeated modifier",
        "modifier_requires_click": "Modifiers require an explicit click",
        "recognition_disagreement": "Recognizers disagreed",
        "grid_recognition_failed": "Grid recognition failed",
        "grid_snapshot_stale": "Grid changed before the action",
        "grid_display_changed": "Display changed before the action",
        "grid_monitor_removed": "Grid monitor is no longer available",
        "grid_renderer_failed": "Grid renderer failed",
        "grid_render_failed": "Grid redraw failed",
        "grid_shift_limit": "Movement would hide every grid point",
        "grid_action_error": "Grid action failed",
        "grid_action_precondition_failed": "Grid action precondition failed",
        "grid_action_partial_failure": "Grid action only partly completed",
        "grid_action_cancelled": "Grid action cancelled",
        "grid_action_unsupported": "Grid action is not supported",
        "grid_resolution_failed": "Grid coordinate could not be resolved",
    }
)


ARBITRATION_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "closed_over_open_tail_preferred": (
            "a complete closed command or chain took precedence over a command with text"
        ),
        "incompatible_actionable_command_families": (
            "recognizers disagreed about the kind of command"
        ),
        "no_source_policy_for_actionable_candidates": (
            "no source-selection policy applied to the candidates"
        ),
        "incompatible_actionable_programs": (
            "recognizers produced incompatible command programs"
        ),
        "command_bias_window_vocabulary_changed": (
            "the window list changed during the utterance"
        ),
        "multiple_general_plain_payloads": (
            "more than one general free-text candidate remained"
        ),
        "no_executable_candidate": "no executable candidate was found",
        "program_identity_reused": (
            "the same program identity was reused by multiple candidates"
        ),
        "equivalent_programs_deduplicated": (
            "both recognizers selected the same command program"
        ),
        "equivalent_plans_deduplicated": (
            "both recognizers selected the same command"
        ),
        "general_plain_payload_preferred": (
            "the general recognizer supplied free text"
        ),
        "command_bias_free_text_quality_required": (
            "the command recognizer triggered a quality-required payload"
        ),
        "command_bias_directive_payload_quality_required": (
            "the command recognizer triggered a quality-required directive "
            "payload"
        ),
    }
)


ROUTING_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "closed_over_open_tail_preferred": (
            "a complete closed command chain took precedence over an open-ended text capture"
        ),
        "unmatched": "no command matched",
        "conditions_not_met": (
            "a command matched, but its configured conditions were not met"
        ),
        "inactive": "the command is inactive",
        "unsupported": "the required platform capability is unavailable",
        "context_unavailable": "the required application context is unavailable",
        "text_not_found": "the requested text was not found",
        "continuity_complete_miss": (
            "the requested text was not found in complete reliable context"
        ),
        "continuity_overlap_contradiction": (
            "text beside the caret contradicted retained dictation context"
        ),
        "window_not_found": "the requested window was not found",
        "quality_payload_required": (
            "this command requires quality recognition, which was unavailable"
        ),
        "recognition_ambiguous": (
            "recognizers disagreed in an incompatible way"
        ),
        "recognition_context_stale": (
            "recognition context changed during the utterance"
        ),
        "mic_asleep": "the microphone is asleep",
        "program_candidate_token_mismatch": (
            "candidate text and token evidence did not agree"
        ),
        "exact_single_precedence": (
            "an exact single command took precedence over a longer program"
        ),
        "program_ambiguous": "more than one command program matched",
        "program_max_steps_exceeded": (
            "the command contains too many steps"
        ),
        "program_step_ineligible": (
            "one command-program step was not eligible"
        ),
        "program_step_not_sequence_safe": (
            "one command cannot safely run in a sequence"
        ),
        "program_constrained_unknown": (
            "the command recognizer heard words outside the configured command grammar"
        ),
        "program_explicit_payload_requires_general": (
            "an explicit payload must come from the general recognizer"
        ),
        "directive_ambiguous": "a spoken directive was ambiguous",
        "directive_max_steps_exceeded": (
            "the utterance contains too many directives"
        ),
        "spell_malformed": "the Spell command was malformed",
        "program_segmentation_budget_exhausted": (
            "the command was too long or complex"
        ),
        "program_state_budget_exhausted": (
            "the command was too long or complex"
        ),
        "program_work_budget_exhausted": (
            "the command was too long or complex"
        ),
        "mixed_text_modifiers_not_neutral": (
            "Voice Muffin still records a modifier key (ctrl, shift, alt, or win) "
            "as held by an earlier voice command, so it refused to type; "
            "see the text-delivery details while the GUI restarts the session automatically"
        ),
        "mixed_text_modifier_state_unknown": (
            "Voice Muffin could not read its own modifier-key state, so it refused to type"
        ),
        "mixed_text_modifier_state_poisoned": (
            "platform input was stopped after an earlier cleanup failure; "
            "fully exit and restart Voice Muffin"
        ),
        "mixed_text_platform_execution_poisoned": (
            "platform input was stopped after an earlier failure; "
            "fully exit and restart Voice Muffin"
        ),
    }
)


CONTINUITY_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "monitor_unavailable": "input-monitor data was unavailable",
        "monitor_unavailable_after_delivery": (
            "input-monitor data became unavailable after the previous insertion"
        ),
        "monitor_terminated": "the input monitor stopped",
        "monitor_counts_unavailable": "input-monitor counters were unavailable",
        "monitor_failed": "the input monitor failed",
        "active_window_changed": "the active window changed",
        "focused_element_changed": "keyboard focus changed",
        "external_keyboard_changed": "keyboard input occurred since the previous dictation",
        "external_foreground_changed": "the foreground window changed since the previous dictation",
        "external_input_changed": "external input changed since the previous dictation",
        "external_mouse_button_changed": (
            "mouse-button input occurred since the previous dictation"
        ),
        "no_chain": "no earlier dictation has established usable continuity in this session",
        "selection_replacement": "the current selection will be replaced",
        "selection_unavailable": "selection state was unavailable",
        "preceding_voice_muffin_effect": (
            "an earlier Voice Muffin action changed the target"
        ),
        "policy_exact": "continuity fallback is disabled by policy",
        "fallback_disabled": "continuity fallback is disabled",
        "lease_changed_before_state_prepare": "continuity became invalid before state preparation",
        "lease_changed_after_state_prepare": "continuity became invalid after state preparation",
        "continuity_changed_during_delivery": "input changed during the previous insertion",
        "chain_changed_before_publication": "the retained chain changed before publication",
        "retention_suppressed": "the previous insertion could not be retained",
        "suppressed_privacy": "the configured text policy prevented retention",
        "suppressed_empty_intrinsic": "the previous insertion contained no retainable dictation",
        "execution_mode_not_live": "the previous insertion was not live",
        "backend_poisoned": "the platform backend became unusable",
        "continuity_not_retained": "no usable continuity was retained",
    }
)


# Context-status text-axis reasons (runtime/context_status.py), for the home
# card and the explanation "Context status" line.
TEXT_STATUS_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "document_complete": "the complete document was captured",
        "surrounding_contiguous": "text next to the caret was captured",
        "surrounding_document_edge": "text next to the caret was captured up to the document start",
        "text_group_not_obtained": "the text capture group was not obtained",
        "surrounding_unavailable": "no text next to the caret was available",
        "before_unreliable": "the text before the caret was unreliable",
        "selection_not_reliably_collapsed": "the selection was not reliably collapsed",
        "before_truncated": "the text before the caret was truncated",
        "status_capture_timed_out": "the status capture timed out",
        "slow_window_backoff": "text capture is skipped for this slow window",
        # Causes read from the capture's error codes when the text group is
        # missing (same vocabulary as the log card's capture note).
        "text_capture_unsupported": "the application exposes no text for this control",
        "text_capture_timed_out": "text capture timed out",
        "text_capture_blocked": "text capture was blocked by the focus-safety rule",
        "not_sampled_yet": "not sampled yet",
    }
)

# Context-status target-axis reasons (insertion/context_view.py reliability
# codes and the unavailable reasons of classify_target_reliability).
TARGET_STATUS_REASON_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "reliable": "the focused control reports it is editable",
        "known_noneditable": "the focused control reports it is read-only",
        "insufficient": "the focused control did not report whether it is editable",
        "conflicting": "the focus and window evidence disagree",
        "focus_owner_unavailable": "the focused control's window could not be resolved",
        "reliable_active_window_unavailable": "the active window could not be resolved",
        "editability_evidence_unavailable": "editability evidence was not captured",
        "status_capture_timed_out": "the status capture timed out",
        "not_sampled_yet": "not sampled yet",
    }
)

# Where a context status came from, for the home card's Source row.
STATUS_SOURCE_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "endpoint": "last utterance",
        "execution_observation": "after the last command",
        "status_sample": "background sample",
        "continuity": "continuity update",
        "generation": "activity notice",
        "foreground_change": "window changed",
    }
)


def target_status_reason_wording(reason: str) -> str:
    return TARGET_STATUS_REASON_WORDING.get(reason, reason.replace("_", " "))


def status_source_wording(source: str) -> str:
    return STATUS_SOURCE_WORDING.get(source, source.replace("_", " "))


def hint_wording(hint_id: str) -> str:
    return HINT_WORDING.get(hint_id, hint_id.replace("_", " "))


def text_status_reason_wording(reason: str) -> str:
    if reason.startswith("before_edge_"):
        edge = reason.removeprefix("before_edge_").replace("_", " ")
        return f"the text before the caret does not reach the caret ({edge} edge)"
    return TEXT_STATUS_REASON_WORDING.get(reason, reason.replace("_", " "))


def continuity_reason_wording(reason: str) -> str:
    if reason.startswith("attempt_failed:"):
        return "the previous insertion failed and its continuity was cleared"
    return CONTINUITY_REASON_WORDING.get(reason, reason.replace("_", " "))


SPELL_DETAIL_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "missing_characters": (
            "Spell was not followed by any characters"
        ),
        "unknown_item": "Spell contained an unknown character item",
        "unknown_token": "Spell contained an unknown spoken token",
        "dangling_modifier": (
            'Spell — "cap" was not followed by a character'
        ),
        "repeated_modifier": (
            'Spell — "cap" was repeated before a character'
        ),
        "ambiguous_item": "Spell contained an ambiguous character item",
        "item_bound": "Spell contained too many character items",
        "token_bound": "Spell contained too many spoken tokens",
        "output_bound": "Spell would produce too much text",
        "plan_unavailable": "Spell could not build a safe insertion plan",
    }
)


EXECUTION_STATUS_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "success": "completed",
        "precondition_failed": "a precondition failed",
        "target_disappeared": "the target window disappeared",
        "permission_denied": "permission was denied",
        "unsupported": "the operation is unsupported",
        "interrupted": "execution was interrupted",
        "error": "execution failed",
        "internal_error": "an internal execution error occurred",
        "not_started_after_failure": "not run after an earlier step failed",
    }
)


EFFECT_EVIDENCE_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "verified": "verified",
        "provider_acknowledged": "acknowledged",
        "input_delivered": "input sent (unconfirmed)",
        "indeterminate": "unconfirmed",
        "not_applicable": "",
    }
)


TEXT_TARGET_DETAIL_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "capability_unavailable": "the backend cannot move the caret to text",
        "snapshot_unavailable": "no application context snapshot was available",
        "active_window_unavailable": "a reliable active window was unavailable",
        "text_context_unavailable": "no usable text context was available for matching",
        "anchor_unavailable": (
            "document text was captured, but no usable caret-relative search context was available"
        ),
        "empty_normalized_phrase": "the requested phrase was empty after normalization",
        "slot_value_unavailable": "the command's text slot had no usable value",
        "phrase_not_found": "the phrase was not found in the searched context",
        "resolver_exception": "the text resolver raised an error",
        "resolver_result_invalid": "the text resolver returned an incompatible result",
        "custom_resolver_unreported": "the custom resolver did not report its lookup evidence",
        "payload_pending": "the final recognized phrase was not yet available",
        "quality_payload_required": "the required high-accuracy phrase was unavailable",
        "inactive": "the command was inactive",
    }
)


HINT_WORDING: Mapping[str, str] = MappingProxyType(
    {
        "docs_a11y_ok": (
            "Accessible Google Docs document text detected"
        ),
        "docs_screen_reader_off": (
            "Google Docs reports screen reader support is off; turn it on "
            "for best support"
        ),
        "docs_braille_off_or_empty": (
            "Google Docs document text is unavailable; turn on braille "
            "support for best support"
        ),
        "docs_a11y_unverified_empty": (
            "Google Docs accessibility could not be verified; the document "
            "may be empty"
        ),
        # The grid-cell hints name their application through the entry, not here.
        "gridcell_keyboard_editable": (
            "Grid-cell keyboard editing is available"
        ),
        "gridcell_fresh_entry": (
            "Text entry will replace the focused cell"
        ),
    }
)


__all__ = [
    "ARBITRATION_REASON_WORDING",
    "CONTINUITY_REASON_WORDING",
    "DICTATION_REASON_WORDING",
    "EFFECT_EVIDENCE_WORDING",
    "EXECUTION_STATUS_WORDING",
    "GRID_ERROR_WORDING",
    "HINT_WORDING",
    "RECOGNITION_STATUS_WORDING",
    "RECORD_WORDING",
    "ROUTING_REASON_WORDING",
    "SPELL_DETAIL_WORDING",
    "STATUS_SOURCE_WORDING",
    "TARGET_STATUS_REASON_WORDING",
    "TEXT_STATUS_REASON_WORDING",
    "TEXT_TARGET_DETAIL_WORDING",
]
