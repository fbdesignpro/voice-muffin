# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, TypeVar, cast

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.commands.model import (
    ActionPlan,
    CommandMatch,
    CommandSpec,
    ExecutionStatus,
    InterpretationRepair,
    ModifierName,
    MoveCaretToTextStep,
    OpMoveCaretToText,
    OpSelectText,
    OpSetWindowState,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectTextRangeStep,
    UtteranceProgram,
)
from voice_muffin.commands.reserved import enabled_reserved_spell_ids
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.builder import ContextBuilder
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    DocumentContext,
    DocumentRef,
    ElementRef,
    FocusContext,
    Rect,
    SelectionContext,
    SurroundingTextContext,
    TextRangeRef,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.state_store import StateStore
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    ActionsConfig,
    AppConfig,
    ContextConfig,
    load_config,
)
from voice_muffin.devtools.command_options import (
    COMMAND_DATA_DIR_HELP,
    effective_commands,
    load_commands_config,
)
from voice_muffin.directives.catalog import DirectiveCatalog
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.model import (
    InlineDirectiveChain,
    PayloadTextSegment,
)
from voice_muffin.lexicon.correction_candidates import build_correction_candidates
from voice_muffin.lexicon.pronunciation_prep import prepare_pronunciations
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.platform.base import (
    CaptureGroup,
    EffectEvidence,
    ExecutionResult,
    PlatformBackend,
    SemanticDisposition,
    SemanticEffectBoundary,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.recognition.model import RecognitionCandidate
from voice_muffin.runtime.privacy import transcript_metadata

_RefT = TypeVar("_RefT", WindowRef, ElementRef, DocumentRef)
_EnumT = TypeVar("_EnumT", bound=StrEnum)
_SEMANTIC_FIXTURE_STRATEGIES = frozenset({"uia", "keyboard"})
_EXECUTION_STATUSES = frozenset(
    {
        "success",
        "precondition_failed",
        "unsupported",
        "error",
        "interrupted",
        "internal_error",
        "permission_denied",
        "target_disappeared",
    }
)


@dataclass(frozen=True)
class _SemanticResultFixture:
    result: ExecutionResult
    chosen_strategy: str | None = None


def main(
    packs_dir: Path | None = typer.Option(
        None,
        "--packs",
        help="Command packs directory (overrides commands.packs_dir).",
    ),
    utterance: str | None = typer.Option(None, "--utterance", "-u", help="Resolve one utterance."),
    live: bool = typer.Option(False, "--live", help="Execute through the Windows backend."),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    app: str | None = typer.Option(
        None,
        "--app",
        help="Synthesize the active application name for context conditions.",
    ),
    window_title: str | None = typer.Option(
        None,
        "--window-title",
        help="Synthesize the active window title for context conditions.",
    ),
    context_json: Annotated[
        Path | None,
        typer.Option(
            "--context-json",
            help="Offline context snapshot fixture merged over synthetic context.",
        ),
    ] = None,
    preview_m14a_text_contracts: Annotated[
        bool,
        typer.Option(
            "--preview-m14a-text-contracts",
            help="Preview text-target plans, including staged caret forms, without execution.",
        ),
    ] = False,
    correction_record_text: Annotated[
        str | None,
        typer.Option("--correction-record-text", help="Supply a retained record for correction preview."),
    ] = None,
    command_data_dir: Annotated[
        Path | None,
        typer.Option("--command-data-dir", help=COMMAND_DATA_DIR_HELP),
    ] = None,
) -> None:
    # IPA is outside legacy Windows code pages, including redirected stdout.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    console = Console()
    if live and context_json is not None:
        console.print("error: --context-json cannot be used with --live")
        raise typer.Exit(2)
    if live and preview_m14a_text_contracts:
        console.print("error: --preview-m14a-text-contracts is dry-run only")
        raise typer.Exit(2)

    # The effective commands, as the runtime would load them (packs plus the
    # user's commands.json), with the same overrides folded into the config.
    config = load_commands_config(
        config_path, packs_dir=packs_dir, command_data_dir=command_data_dir
    )
    result = effective_commands(config)
    if result.has_errors:
        for diagnostic in result.diagnostics:
            console.print(f"{diagnostic.severity}: {diagnostic.file}: {diagnostic.message}")
        raise typer.Exit(1)
    specs = (
        _preview_m14a_specs(result.specs)
        if preview_m14a_text_contracts
        else result.specs
    )

    backend = _make_backend(
        live,
        config.context,
        config.actions,
        console,
    )
    backend_info = backend.info()
    console.print(
        "Semantic text: "
        f"strategy={config.actions.semantic_text_strategy} "
        f"keyboard_max_steps={config.actions.semantic_keyboard_max_steps}",
        markup=False,
    )
    live_context = (
        _LiveContextCapture(backend, config.context)
        if live
        else None
    )

    offline_snapshot = _synthetic_context(
        app,
        window_title,
        backend_info.capabilities,
    )
    static_capabilities = backend_info.capabilities
    semantic_result_fixture: _SemanticResultFixture | None = None
    if context_json is not None:
        try:
            fixture_base = _synthetic_context(app, window_title, CapabilityReport())
            offline_snapshot = _load_context_fixture(context_json, fixture_base)
            semantic_result_fixture = _load_semantic_result_fixture(context_json)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            console.print(f"error: {context_json}: {exc}")
            raise typer.Exit(1) from exc
        # Offline fixtures explicitly simulate their own frozen backend report.
        static_capabilities = offline_snapshot.capabilities
        if isinstance(backend, DryRunBackend):
            backend.current_foreground_stamp = offline_snapshot.windows.active_window

    pronunciation_service = PronunciationService(config.phonetics)
    record_text = correction_record_text if isinstance(correction_record_text, str) else None

    def handle(text: str) -> None:
        snapshot = (
            live_context.capture()
            if live_context is not None
            else offline_snapshot
        )
        _handle_utterance(
            console,
            specs,
            text,
            live,
            config.commands.auto_release_modifiers,
            snapshot,
            backend,
            static_capabilities,
            config.actions.target_context_chars,
            preview_m14a_text_contracts,
            semantic_result_fixture,
            directive_catalog=config.directive_catalog,
            pronunciation_service=pronunciation_service,
            correction_config=config,
            correction_record_text=record_text,
        )

    try:
        if utterance is not None:
            handle(utterance)
            return

        console.print("Enter utterances, one per line. Ctrl+Z then Enter exits on Windows.")
        for line in sys.stdin:
            text = line.strip()
            if text:
                handle(text)
    finally:
        if live_context is not None:
            live_context.close()


class _LiveContextCapture:
    def __init__(
        self,
        backend: PlatformBackend,
        context_config: ContextConfig,
    ) -> None:
        self._capture_index = 0
        generation = EnvironmentGenerationCounter()
        self._service = CaptureService(
            backend,
            generation,
            max_capture_threads=context_config.max_capture_threads,
        )
        self._builder = ContextBuilder(
            self._service,
            generation,
            StateStore(recent_actions_history=context_config.recent_actions_history),
            (CaptureGroup.WINDOWS,),
            enabled=context_config.enabled,
            capture_timeout_ms=context_config.capture_timeout_ms,
            # Window titles only: no application rule has anything to read.
            app_rules=lambda: (),
        )

    def capture(self) -> ContextSnapshot:
        self._capture_index += 1
        return self._builder.capture_for_utterance(
            f"command-repl-{self._capture_index}"
        ).snapshot

    def close(self) -> None:
        self._service.close()


def _load_context_fixture(
    path: Path,
    base: ContextSnapshot,
) -> ContextSnapshot:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            "context fixture root must be a JSON object"
        )
    return _merge_context_payload(base, cast(Mapping[str, Any], payload))


def _load_semantic_result_fixture(path: Path) -> _SemanticResultFixture | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            "context fixture root must be a JSON object"
        )
    raw = payload.get("semantic_result")
    if raw is None:
        return None
    values = _object_mapping(raw, "semantic_result")
    allowed = {
        "status",
        "details",
        "executed_ops",
        "total_ops",
        "effect_evidence",
        "semantic_disposition",
        "semantic_effect_boundary",
        "chosen_strategy",
    }
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(
            f"unknown semantic_result fields: {', '.join(unknown)}"
        )

    status = _string_value(
        values.get("status", "success"),
        "semantic_result.status",
    )
    if status not in _EXECUTION_STATUSES:
        choices = ", ".join(sorted(_EXECUTION_STATUSES))
        raise ValueError(f"semantic_result.status must be one of: {choices}")
    total_ops = _int_value(
        values.get("total_ops", 1),
        "semantic_result.total_ops",
    )
    if total_ops != 1:
        raise ValueError(
            "semantic_result.total_ops must be 1 for a one-operation semantic plan"
        )
    executed_ops = _int_value(
        values.get("executed_ops", 0),
        "semantic_result.executed_ops",
    )
    details = _bounded_output_value(
        _string_value(values.get("details", ""), "semantic_result.details"),
        2048,
    )
    effect_evidence = _enum_fixture_value(
        EffectEvidence,
        values.get("effect_evidence", EffectEvidence.NOT_APPLICABLE.value),
        "semantic_result.effect_evidence",
    )
    semantic_disposition = _optional_enum_fixture_value(
        SemanticDisposition,
        values.get("semantic_disposition"),
        "semantic_result.semantic_disposition",
    )
    semantic_effect_boundary = _optional_enum_fixture_value(
        SemanticEffectBoundary,
        values.get("semantic_effect_boundary"),
        "semantic_result.semantic_effect_boundary",
    )
    chosen_strategy = _optional_string(
        values.get("chosen_strategy"),
        "semantic_result.chosen_strategy",
    )
    if (
        chosen_strategy is not None
        and chosen_strategy not in _SEMANTIC_FIXTURE_STRATEGIES
    ):
        choices = ", ".join(sorted(_SEMANTIC_FIXTURE_STRATEGIES))
        raise ValueError(
            f"semantic_result.chosen_strategy must be one of: {choices}"
        )
    try:
        result = ExecutionResult(
            cast(ExecutionStatus, status),
            details,
            executed_ops=executed_ops,
            total_ops=total_ops,
            effect_evidence=effect_evidence,
            semantic_disposition=semantic_disposition,
            semantic_effect_boundary=semantic_effect_boundary,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid semantic_result: {exc}") from exc
    return _SemanticResultFixture(result, chosen_strategy)


def _enum_fixture_value(
    enum_type: type[_EnumT],
    raw: Any,
    location: str,
) -> _EnumT:
    value = _string_value(raw, location)
    try:
        return enum_type(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in enum_type)
        raise ValueError(f"{location} must be one of: {choices}") from exc


def _optional_enum_fixture_value(
    enum_type: type[_EnumT],
    raw: Any,
    location: str,
) -> _EnumT | None:
    if raw is None:
        return None
    return _enum_fixture_value(enum_type, raw, location)


def _merge_context_payload(
    base: ContextSnapshot,
    payload: Mapping[str, Any],
) -> ContextSnapshot:
    updates: dict[str, Any] = {}
    for name in (
        "snapshot_id",
        "utterance_id",
        "captured_at",
        "capture_duration_ms",
        "voice_muffin_state_epoch",
        "environment_generation",
    ):
        if name in payload:
            updates[name] = payload[name]

    if "capabilities" in payload:
        updates["capabilities"] = _merge_capabilities(
            base.capabilities,
            payload["capabilities"],
        )

    catalog_payload = payload.get("windows")
    if isinstance(catalog_payload, Mapping):
        catalog_values = cast(Mapping[str, Any], catalog_payload)
        raw_windows = catalog_values.get(
            "windows",
            catalog_values.get("catalog", base.windows.windows),
        )
        active_supplied = "active_window" in catalog_values
        raw_active = catalog_values.get("active_window")
    elif isinstance(catalog_payload, list | tuple):
        raw_windows = catalog_payload
        active_supplied = "active_window" in payload
        raw_active = payload.get("active_window")
    elif "catalog" in payload or "active_window" in payload:
        raw_windows = payload.get("catalog", base.windows.windows)
        active_supplied = "active_window" in payload
        raw_active = payload.get("active_window")
    else:
        raw_windows = None
        active_supplied = False
        raw_active = None

    if raw_windows is not None:
        windows = _parse_windows(raw_windows)
        active = (
            _parse_active_window(raw_active, windows)
            if active_supplied
            else base.windows.active_window
        )
        if active is not None and not any(window.ref == active for window in windows):
            active = None
        updates["windows"] = WindowCatalog(
            active_window=active,
            windows=windows,
            previous_active_windows=base.windows.previous_active_windows,
        )

    if "focus" in payload:
        updates["focus"] = _parse_focus(payload["focus"])
    if "selection" in payload:
        updates["selection"] = _parse_selection(payload["selection"])
    if "document" in payload:
        updates["document"] = _parse_document(payload["document"])
    if "surrounding_text" in payload:
        updates["surrounding_text"] = _parse_surrounding_text(
            payload["surrounding_text"]
        )

    return replace(base, **updates)


def _merge_capabilities(
    base: CapabilityReport,
    raw: Any,
) -> CapabilityReport:
    values = _object_mapping(raw, "capabilities")
    allowed = {item.name for item in fields(CapabilityReport)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown capability fields: {', '.join(unknown)}")
    updates: dict[str, bool] = {}
    for name, value in values.items():
        if not isinstance(value, bool):
            raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
                f"capabilities.{name} must be a boolean"
            )
        updates[name] = value
    return replace(base, **updates)


def _parse_windows(raw: Any) -> tuple[WindowInfo, ...]:
    if isinstance(raw, tuple) and all(isinstance(value, WindowInfo) for value in raw):
        return cast(tuple[WindowInfo, ...], raw)
    if not isinstance(raw, list | tuple):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            "windows catalog must be a JSON array"
        )
    return tuple(_parse_window_info(value, index) for index, value in enumerate(raw))


def _parse_window_info(raw: Any, index: int) -> WindowInfo:
    values = _object_mapping(raw, f"catalog[{index}]")
    raw_ref = values.get("ref")
    if raw_ref is None and ("opaque_id" in values or "id" in values):
        raw_ref = {
            "backend": values.get("backend", "fixture"),
            "opaque_id": values.get("opaque_id", values.get("id")),
        }
    if raw_ref is None:
        raise ValueError(f"catalog[{index}].ref is required")
    bounds = values.get("bounds")
    return WindowInfo(
        ref=_parse_ref(raw_ref, WindowRef, f"catalog[{index}].ref"),
        title=_string_value(values.get("title", ""), f"catalog[{index}].title"),
        app_name=_string_value(
            values.get("app_name", ""),
            f"catalog[{index}].app_name",
        ),
        app_id=_optional_string(values.get("app_id"), f"catalog[{index}].app_id"),
        process_id=_optional_int(
            values.get("process_id"),
            f"catalog[{index}].process_id",
        ),
        is_active=_bool_value(
            values.get("is_active", False),
            f"catalog[{index}].is_active",
        ),
        is_visible=_bool_value(
            values.get("is_visible", True),
            f"catalog[{index}].is_visible",
        ),
        is_minimized=_bool_value(
            values.get("is_minimized", False),
            f"catalog[{index}].is_minimized",
        ),
        z_order=_optional_int(
            values.get("z_order"),
            f"catalog[{index}].z_order",
        ),
        bounds=None if bounds is None else _parse_rect(bounds, f"catalog[{index}].bounds"),
        workspace=_optional_string(
            values.get("workspace"),
            f"catalog[{index}].workspace",
        ),
        display_id=_optional_string(
            values.get("display_id"),
            f"catalog[{index}].display_id",
        ),
        document_hint=_optional_string(
            values.get("document_hint"),
            f"catalog[{index}].document_hint",
        ),
    )


def _parse_active_window(
    raw: Any,
    windows: tuple[WindowInfo, ...],
) -> WindowRef | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        matches = tuple(
            window.ref
            for window in windows
            if raw
            in {
                window.ref.opaque_id,
                f"{window.ref.backend}:{window.ref.opaque_id}",
            }
        )
        if len(matches) == 1:
            return matches[0]
        return WindowRef("fixture", raw)
    values = _object_mapping(raw, "active_window")
    if "ref" in values:
        return _parse_ref(values["ref"], WindowRef, "active_window.ref")
    return _parse_ref(values, WindowRef, "active_window")


def _parse_focus(raw: Any) -> FocusContext | None:
    if raw is None:
        return None
    values = _object_mapping(raw, "focus")
    element = values.get("element_ref")
    return FocusContext(
        element_ref=(
            None
            if element is None
            else _parse_ref(element, ElementRef, "focus.element_ref")
        ),
        role=_optional_string(values.get("role"), "focus.role"),
        name=_optional_string(values.get("name"), "focus.name"),
        value_preview=_optional_string(
            values.get("value_preview"),
            "focus.value_preview",
        ),
        is_editable=_optional_bool(values.get("is_editable"), "focus.is_editable"),
        is_password=_optional_bool(values.get("is_password"), "focus.is_password"),
    )


def _parse_selection(raw: Any) -> SelectionContext | None:
    if raw is None:
        return None
    values = _object_mapping(raw, "selection")
    range_ref = values.get("range_ref")
    parsed_range: TextRangeRef | None = None
    if range_ref is not None:
        range_values = _object_mapping(range_ref, "selection.range_ref")
        parsed_range = TextRangeRef(
            backend=_string_value(
                range_values.get("backend"),
                "selection.range_ref.backend",
            ),
            opaque_id=_string_value(
                range_values.get("opaque_id"),
                "selection.range_ref.opaque_id",
            ),
            document_version=_optional_string(
                range_values.get("document_version"),
                "selection.range_ref.document_version",
            ),
        )
    return SelectionContext(
        text=_optional_string(values.get("text"), "selection.text"),
        text_hash=_optional_string(values.get("text_hash"), "selection.text_hash"),
        range_ref=parsed_range,
        is_collapsed=_optional_bool(
            values.get("is_collapsed"),
            "selection.is_collapsed",
        ),
        text_truncated=_bool_value(
            values.get("text_truncated", False),
            "selection.text_truncated",
        ),
    )


def _parse_document(raw: Any) -> DocumentContext | None:
    if raw is None:
        return None
    values = _object_mapping(raw, "document")
    document_ref = values.get("ref")
    return DocumentContext(
        ref=(
            None
            if document_ref is None
            else _parse_ref(document_ref, DocumentRef, "document.ref")
        ),
        uri=_optional_string(values.get("uri"), "document.uri"),
        title=_optional_string(values.get("title"), "document.title"),
        language_id=_optional_string(
            values.get("language_id"),
            "document.language_id",
        ),
        version=_optional_string(values.get("version"), "document.version"),
        full_text=_optional_string(values.get("full_text"), "document.full_text"),
        full_text_available=_bool_value(
            values.get("full_text_available", False),
            "document.full_text_available",
        ),
        full_text_truncated=_bool_value(
            values.get("full_text_truncated", False),
            "document.full_text_truncated",
        ),
    )


def _parse_surrounding_text(raw: Any) -> SurroundingTextContext | None:
    if raw is None:
        return None
    values = _object_mapping(raw, "surrounding_text")
    return SurroundingTextContext(
        before=_string_value(values.get("before", ""), "surrounding_text.before"),
        selected=_string_value(
            values.get("selected", ""),
            "surrounding_text.selected",
        ),
        after=_string_value(values.get("after", ""), "surrounding_text.after"),
        before_truncated=_bool_value(
            values.get("before_truncated", False),
            "surrounding_text.before_truncated",
        ),
        after_truncated=_bool_value(
            values.get("after_truncated", False),
            "surrounding_text.after_truncated",
        ),
        cursor_offset=_optional_int(
            values.get("cursor_offset"),
            "surrounding_text.cursor_offset",
        ),
        document_version=_optional_string(
            values.get("document_version"),
            "surrounding_text.document_version",
        ),
    )


def _parse_rect(raw: Any, location: str) -> Rect:
    values = _object_mapping(raw, location)
    return Rect(
        x=_int_value(values.get("x", 0), f"{location}.x"),
        y=_int_value(values.get("y", 0), f"{location}.y"),
        width=_int_value(values.get("width", 0), f"{location}.width"),
        height=_int_value(values.get("height", 0), f"{location}.height"),
    )


def _parse_ref(raw: Any, cls: type[_RefT], location: str) -> _RefT:
    if isinstance(raw, str):
        return cls(backend="fixture", opaque_id=raw)
    values = _object_mapping(raw, location)
    return cls(
        backend=_string_value(values.get("backend"), f"{location}.backend"),
        opaque_id=_string_value(values.get("opaque_id"), f"{location}.opaque_id"),
    )


def _object_mapping(raw: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            f"{location} must be a JSON object"
        )
    if not all(isinstance(key, str) for key in raw):
        raise ValueError(f"{location} keys must be strings")
    return cast(Mapping[str, Any], raw)


def _string_value(raw: Any, location: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            f"{location} must be a string"
        )
    return raw


def _optional_string(raw: Any, location: str) -> str | None:
    if raw is None:
        return None
    return _string_value(raw, location)


def _bool_value(raw: Any, location: str) -> bool:
    if not isinstance(raw, bool):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            f"{location} must be a boolean"
        )
    return raw


def _optional_bool(raw: Any, location: str) -> bool | None:
    if raw is None:
        return None
    return _bool_value(raw, location)


def _int_value(raw: Any, location: str) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            f"{location} must be an integer"
        )
    return raw


def _optional_int(raw: Any, location: str) -> int | None:
    if raw is None:
        return None
    return _int_value(raw, location)


def _handle_utterance(
    console: Console,
    specs: Iterable[CommandSpec],
    utterance: str,
    live: bool,
    auto_release_modifiers: tuple[str, ...],
    snapshot: ContextSnapshot | None = None,
    backend: PlatformBackend | None = None,
    capabilities: CapabilityReport | None = None,
    target_context_chars: int = 32,
    preview_only: bool = False,
    semantic_result_fixture: _SemanticResultFixture | None = None,
    directive_catalog: DirectiveCatalog | None = None,
    pronunciation_service: PronunciationService | None = None,
    correction_config: AppConfig | None = None,
    correction_store: LexiconStore | None = None,
    correction_record_text: str | None = None,
) -> None:
    retained_specs = tuple(specs)
    resolver = CommandResolver(
        retained_specs,
        cast(tuple[ModifierName, ...], auto_release_modifiers),
        capabilities,
        directive_catalog=directive_catalog,
        target_context_chars=target_context_chars,
        pronunciation_service=pronunciation_service,
        reserved_spell_ids=enabled_reserved_spell_ids(spec.id for spec in retained_specs),
    )
    resolution = resolver.resolve(
        utterance,
        "repl",
        snapshot,
        defer_document_text=live,
    )
    _print_matches(console, resolution.matches)
    if resolution.text_target_diagnostics is not None:
        from voice_muffin.runtime.events import TextTargetResolutionObserved
        from voice_muffin.runtime.text_target_diagnostics import text_target_diagnostic_fields

        fields = text_target_diagnostic_fields(TextTargetResolutionObserved(
            utterance_id="repl", diagnostics=resolution.text_target_diagnostics,
        ))
        console.print("repl text_target_resolution " + " ".join(
            f"{key}={value!r}" for key, value in fields.items()
        ), markup=False)

    live_semantic_document_text = (
        live
        and resolution.command is not None
        and any(
            isinstance(step, SelectTextRangeStep | MoveCaretToTextStep)
            for step in resolution.command.steps
        )
    )
    if live_semantic_document_text:
        console.print(
            "Rejected: semantic_live_requires_session (zero effects)",
            markup=False,
        )
        return

    if resolution.plan is None:
        if not resolution.lexical_match and snapshot is not None:
            candidate = RecognitionCandidate(
                source="general",
                text=utterance,
                tokens=tuple(utterance.split()),
                candidate_id="repl:general:typed",
                utterance_id="repl",
            )
            program_resolution = resolver.resolve_program(
                candidate,
                "repl",
                snapshot,
                exact_resolution=resolution,
            )
            if program_resolution.program is not None:
                _print_program_classification(
                    console,
                    program_resolution.program,
                    program_resolution.reason,
                    directive_catalog,
                )
                if program_resolution.program.requires_mixed_text_consumer:
                    console.print(
                        "Rejected: mixed_text_consumer_unavailable (zero effects)",
                        markup=False,
                    )
                    return
        filtered = ""
        if resolution.filtered_command_ids:
            filtered = f" (filtered: {', '.join(resolution.filtered_command_ids)})"
        details = (
            f" details={resolution.rejection_details!r}"
            if resolution.rejection_details
            else ""
        )
        console.print(
            f"Rejected: {resolution.rejection_reason or 'unmatched'}{filtered}{details}",
            markup=False,
        )
        return

    if resolution.command is not None and resolution.command.id == "text.correct_that":
        # This action always previews, including under --live; only a session owns edits.
        text = (
            snapshot.selection.text
            if snapshot is not None and snapshot.selection is not None
            and snapshot.selection.is_collapsed is False
            and not snapshot.selection.text_truncated
            else correction_record_text
        )
        if not text:
            console.print("Correction preview unavailable: supply a selection or --correction-record-text (zero effects).", markup=False)
            return
        selected_config = correction_config or load_config(DEFAULT_CONFIG_PATH)
        selected_store = correction_store or LexiconStore.from_app_config(selected_config)
        prepared = prepare_pronunciations(
            text, pronunciation_service or PronunciationService(selected_config.phonetics),
        )
        correction_preview = build_correction_candidates(
            text, snapshot=selected_store.snapshot(),
            context=LexiconScoringContext(), pronunciations=prepared,
            homophones=selected_config.homophone_catalog,
            config=selected_config.lexicon, common_words=selected_config.common_words,
            frequencies=selected_config.word_frequencies,
            stopwords=selected_config.stopwords.words,
            # The session's own sources, so this preview lists what it would.
            sound_alikes=selected_config.sound_alikes,
            casing=selected_config.casing_lexicon,
            phone_distances=selected_config.phone_distances,
        )
        console.print(f"Correction preview only: text={text!r} candidates={len(correction_preview.candidates)} (zero effects).", markup=False)
        for index, correction_candidate in enumerate(correction_preview.candidates, 1):
            console.print(
                f"{index}. kind={correction_candidate.kind} expected_visible={correction_candidate.expected_visible!r} "
                f"applied_text={correction_candidate.applied_text!r} resulting_text={correction_candidate.resulting_text!r} "
                f"score={correction_candidate.score:.6f}", markup=False,
            )
        return

    if backend is None:
        raise RuntimeError("command execution requires a retained platform backend")
    if preview_only:
        console.print("Preview only: staged semantic plan was not sent to a backend.")
        return
    if live:
        console.print("Executing in 2 seconds.")
        time.sleep(2)
        result = backend.execute(resolution.plan)
        console.print(_format_execution_result(result), markup=False)
        return

    _execute_dry_run(
        console,
        backend,
        resolution.plan,
        semantic_result_fixture,
    )


def _print_matches(console: Console, matches: tuple[CommandMatch, ...]) -> None:
    if not matches:
        console.print("No matches.")
        return

    table = Table(title="Match Ranking")
    table.add_column("#", justify="right")
    table.add_column("Command")
    table.add_column("Literal Tokens", justify="right")
    table.add_column("Repair Cost", justify="right")
    table.add_column("Priority", justify="right")
    table.add_column("Slots")
    table.add_column("Repairs")
    for index, match in enumerate(matches, start=1):
        table.add_row(
            str(index),
            match.command_id,
            str(match.literal_tokens_matched),
            str(match.repair_cost),
            str(match.priority),
            _format_slot_values(match.slot_values),
            _format_repairs(match.repairs, match.slot_values)
            if index == 1
            else "-",
        )
    console.print(table)
    selected = matches[0]
    console.print(f"Selected command: {selected.command_id}", markup=False)
    console.print(
        f"Selected repairs: repair_count={len(selected.repairs)} "
        f"repairs=[{_format_repairs(selected.repairs, selected.slot_values)}]",
        markup=False,
    )
    for value in selected.slot_values.values():
        if isinstance(value, ResolvedWindowTarget):
            console.print(
                "Resolved window: "
                f"app={_bounded_output_value(value.app_name, 96)!r} "
                f"title={_bounded_output_value(value.title, 96)!r} "
                f"score={value.score} ref={value.ref.backend}:{value.ref.opaque_id}"
            )
        elif isinstance(value, ResolvedTextTarget):
            source_length = max(value.source_text_length, value.end_offset)
            console.print(
                "Resolved text: "
                f"text={_bounded_output_value(value.text, 96)!r} "
                f"source={value.source}:{value.source_segment} "
                f"target=[{value.start_offset},{value.end_offset}) "
                f"anchor=[{value.anchor_start_offset},{value.anchor_end_offset}) "
                f"collapsed={str(value.anchor_collapsed).lower()} "
                f"edge={value.anchor_edge} direction={value.direction} "
                f"distance={value.boundary_distance} occurrence="
                f"{value.occurrence_index}/{value.total_occurrences} "
                f"context_chars=({len(value.context_before)},"
                f"{len(value.context_after)}) "
                f"context_truncated=("
                f"{str(value.start_offset > len(value.context_before)).lower()},"
                f"{str(source_length - value.end_offset > len(value.context_after)).lower()}) "
                f"gaps=({str(value.gap_before).lower()},"
                f"{str(value.gap_after).lower()}) "
                f"strategy={value.match_strategy}"
            )


def _preview_m14a_specs(specs: tuple[CommandSpec, ...]) -> tuple[CommandSpec, ...]:
    preview_ids = {
        "edit.select_text",
        "edit.cursor_before_text",
        "edit.cursor_after_text",
    }
    return tuple(
        replace(spec, active=True, inactive_reason=None)
        if spec.id in preview_ids
        else spec
        for spec in specs
    )


def _print_program_classification(
    console: Console,
    program: UtteranceProgram,
    reason: str,
    directive_catalog: DirectiveCatalog | None,
) -> None:
    commands = ", ".join(
        f"{step.index}:{step.command_id}[{step.token_span.start},{step.token_span.end}) "
        f"repair_count={len(step.repairs)} "
        f"repairs=[{_format_repairs(step.repairs, step.slot_values)}]"
        for step in program.closed_commands
    ) or "-"
    directives = ", ".join(
        f"{step.index}:{step.directive_id}[{step.token_span.start},{step.token_span.end}) "
        f"repair_count={len(step.repairs)} "
        f"repairs=[{_format_directive_repairs(step.repairs)}]"
        for step in program.directives
    ) or "-"
    payload = (
        "-"
        if program.payload is None
        else (
            f"{program.payload.owner}"
            f"[{program.payload.token_span.start},{program.payload.token_span.end}) "
            f"{_format_redacted_text_metadata(program.payload.fallback_text)} "
            f"boundary={program.payload.boundary_status}"
        )
    )
    console.print(
        f"Program: form={program.form} reason={reason} commands=[{commands}] "
        f"directives=[{directives}] payload={payload}",
        markup=False,
    )
    if (
        directive_catalog is None
        or program.payload is None
        or program.payload.owner not in {"plain", "directive_prefix"}
    ):
        return
    interpreter = DirectiveStateInterpreter(directive_catalog)
    before = DirectiveState()
    timeline = interpreter.build_timeline(
        payload_text=program.payload.fallback_text,
        leading=program.directives,
        before=before,
    )
    transition = interpreter.prepare(
        before=before,
        directives=program.directives,
        form=(
            "directive_payload"
            if program.directives
            else "plain_payload"
        ),
        has_payload=True,
        identity=program.identity,
        configuration_generation="command-repl-inline-preview",
        timeline=timeline,
    )
    segment_states = {
        segment.entry_index: segment
        for segment in transition.effective_for_segments
    }
    payload_tokens = program.payload.fallback_text.split(" ")
    inline = ", ".join(
        (
            f"{entry.entry_index}:"
            + "+".join(
                f"{step.directive_id}({step.matched_phrase!r})"
                for step in entry.steps
            )
        )
        for entry in timeline.entries
        if isinstance(entry, InlineDirectiveChain)
    ) or "-"
    segments = ", ".join(
        (
            f"{entry.entry_index}:"
            f"[{entry.token_span.start},{entry.token_span.end}) "
            f"text={' '.join(payload_tokens[entry.token_span.start:entry.token_span.end])!r} "
            f"escapes={[(index, payload_tokens[index]) for index in entry.escaped_token_indices]!r} "
            f"state={segment_states[entry.entry_index].effective_state_fingerprint}:"
            f"caps={segment_states[entry.entry_index].effective.caps}/"
            f"next_case={segment_states[entry.entry_index].effective.next_token_case or '-'}/"
            f"suppress_boundary="
            f"{segment_states[entry.entry_index].effective.suppress_next_boundary}/"
            f"next_number="
            f"{segment_states[entry.entry_index].effective.next_number_style or '-'}/"
            f"literal_next="
            f"{segment_states[entry.entry_index].effective.literal_next}"
        )
        for entry in timeline.entries
        if isinstance(entry, PayloadTextSegment)
    ) or "-"
    console.print(
        f"Inline timeline: chains=[{inline}] segments=[{segments}]",
        markup=False,
    )


def _format_repairs(
    repairs: tuple[InterpretationRepair, ...],
    slot_values: Mapping[str, object],
) -> str:
    return "; ".join(
        f"slot={repair.slot_name} "
        f"tokens={repair.token_span.start}:{repair.token_span.end} "
        f"repair={' '.join(repair.observed_tokens)}->"
        f"{' '.join(repair.canonical_tokens)} "
        f"value={_format_slot_value(
            slot_values.get(repair.slot_name)
            if repair.slot_name is not None
            else None
        )}"
        for repair in repairs
    )


def _format_directive_repairs(
    repairs: tuple[InterpretationRepair, ...],
) -> str:
    return "; ".join(
        f"directive={repair.directive_id or '-'} "
        f"kind={repair.kind} "
        f"tokens={repair.token_span.start}:{repair.token_span.end} "
        f"repair={' '.join(repair.observed_tokens)}->"
        f"{' '.join(repair.canonical_tokens)}"
        for repair in repairs
    )


def _format_slot_values(slot_values: Mapping[str, object]) -> str:
    return (
        "{"
        + ", ".join(
            f"{name!r}: {_format_slot_value(value)}"
            for name, value in slot_values.items()
        )
        + "}"
    )


def _format_slot_value(value: object) -> str:
    if isinstance(value, ResolvedTextTarget):
        source_length = max(value.source_text_length, value.end_offset)
        signature = value.signature
        lease = value.continuity_lease
        return (
            "ResolvedTextTarget("
            f"text={_bounded_output_value(value.text, 96)!r}, "
            f"source={value.source}:{value.source_segment}, "
            f"evidence={value.evidence}, overlap={value.overlap_status}, "
            f"target=[{value.start_offset},{value.end_offset}), "
            f"occurrence={value.occurrence_index}/{value.total_occurrences}, "
            f"anchor={value.anchor_edge}:{value.direction}:"
            f"{value.boundary_distance}, "
            f"context_chars={len(value.context_before)}/{len(value.context_after)}, "
            f"context_truncated="
            f"{str(value.start_offset > len(value.context_before)).lower()}/"
            f"{str(source_length - value.end_offset > len(value.context_after)).lower()}, "
            f"gaps={str(value.gap_before).lower()}/"
            f"{str(value.gap_after).lower()}, "
            "signature_complete="
            f"{None if signature is None else signature.left_complete}/"
            f"{None if signature is None else signature.right_complete}, "
            f"chain_id={None if lease is None else lease.chain_id}, "
            "source_utterance_id="
            f"{None if lease is None else lease.source_utterance_id})"
        )
    if isinstance(value, ResolvedWindowTarget):
        return (
            "ResolvedWindowTarget("
            f"app={_bounded_output_value(value.app_name, 96)!r}, "
            f"title={_bounded_output_value(value.title, 96)!r}, "
            f"score={value.score}, "
            f"ref={value.ref.backend}:{value.ref.opaque_id})"
        )
    rendered = repr(value)
    return _bounded_output_value(rendered, 160)


def _execute_dry_run(
    console: Console,
    backend: PlatformBackend,
    plan: ActionPlan,
    semantic_result_fixture: _SemanticResultFixture | None = None,
) -> None:
    if semantic_result_fixture is not None:
        if not isinstance(backend, DryRunBackend):
            raise RuntimeError("semantic result fixtures require a dry-run backend")
        semantic_key = _semantic_result_key(plan)
        if semantic_key is None:
            console.print(
                "Rejected: semantic_result_fixture_requires_one_semantic_operation "
                "(zero effects)",
                markup=False,
            )
            return
        semantic_op = plan.ops[0]
        if not isinstance(
            semantic_op,
            OpSelectText | OpMoveCaretToText | OpSetWindowState,
        ):
            raise AssertionError("semantic fixture key requires a semantic operation")
        fixture_result = semantic_result_fixture.result
        chosen_strategy = semantic_result_fixture.chosen_strategy
        if isinstance(semantic_op, OpSetWindowState):
            operation_details = (
                f"operation=set_window_state; requested_state={semantic_op.state}"
            )
            strategy_details: tuple[str | None, ...] = ()
        else:
            operation = (
                "select_text_range"
                if isinstance(semantic_op, OpSelectText)
                else "move_caret_to_text"
            )
            edge = (
                ""
                if isinstance(semantic_op, OpSelectText)
                else f"; requested_edge={semantic_op.edge}"
            )
            operation_details = f"operation={operation}{edge}"
            strategy_details = (
                (
                    "configured_strategy="
                    f"{backend.actions_config.semantic_text_strategy}"
                ),
                (
                    None
                    if chosen_strategy is None
                    else f"chosen_strategy={chosen_strategy}"
                ),
                (
                    "movement_cap="
                    f"{backend.actions_config.semantic_keyboard_max_steps}"
                ),
            )
        details = _bounded_output_value(
            "; ".join(
                field
                for field in (
                    fixture_result.details,
                    operation_details,
                    *strategy_details,
                )
                if field
            ),
            2048,
        )
        backend.set_semantic_outcome(
            semantic_key,
            fixture_result.status,
            details,
            executed_ops=fixture_result.executed_ops,
            effect_evidence=fixture_result.effect_evidence,
            semantic_disposition=fixture_result.semantic_disposition,
            semantic_effect_boundary=fixture_result.semantic_effect_boundary,
        )
    result = backend.execute(plan)
    console.print(_format_execution_result(result), markup=False)


def _semantic_result_key(plan: ActionPlan) -> object | None:
    if len(plan.ops) != 1:
        return None
    op = plan.ops[0]
    if isinstance(op, OpSelectText):
        return op.target
    if isinstance(op, OpMoveCaretToText):
        return (op.target, op.edge)
    if isinstance(op, OpSetWindowState):
        return ("set_window_state", op.state)
    return None


def _format_execution_result(result: ExecutionResult) -> str:
    total_ops = "unknown" if result.total_ops is None else str(result.total_ops)
    disposition = (
        "-"
        if result.semantic_disposition is None
        else result.semantic_disposition.value
    )
    boundary = (
        "-"
        if result.semantic_effect_boundary is None
        else result.semantic_effect_boundary.value
    )
    details = _bounded_output_value(result.details, 2048)
    return (
        f"Execution: {result.status} "
        f"effects={result.executed_ops}/{total_ops} "
        f"evidence={result.effect_evidence.value} "
        f"disposition={disposition} boundary={boundary} "
        f"details={details!r}"
    )


def _bounded_output_value(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return f"{value[: max(0, limit - 3)]}..."


def _format_redacted_text_metadata(value: str) -> str:
    metadata = transcript_metadata(value)
    classes = ",".join(metadata.character_classes) or "-"
    return f"text=<redacted> text_length={metadata.length} text_classes={classes}"


def _synthetic_context(
    app: str | None,
    window_title: str | None,
    capabilities: CapabilityReport = CapabilityReport(),
) -> ContextSnapshot:
    if app is None and window_title is None:
        return ContextSnapshot(
            snapshot_id="repl-synthetic-context",
            capabilities=capabilities,
        )

    active_ref = WindowRef(backend="repl", opaque_id="synthetic-active-window")
    active_info = WindowInfo(
        ref=active_ref,
        app_name=app or "",
        title=window_title or "",
        is_active=True,
        is_visible=True,
    )
    return ContextSnapshot(
        snapshot_id="repl-synthetic-context",
        windows=WindowCatalog(active_window=active_ref, windows=(active_info,)),
        capabilities=capabilities,
    )


def _make_backend(
    live: bool,
    context_config: ContextConfig,
    actions_config: ActionsConfig = ActionsConfig(),
    console: Console | None = None,
) -> PlatformBackend:
    return create_platform_backend(
        live=live,
        context_config=context_config,
        actions_config=actions_config,
        console=console,
    )


def _make_live_backend(
    context_config: ContextConfig,
    actions_config: ActionsConfig = ActionsConfig(),
) -> PlatformBackend:
    return _make_backend(True, context_config, actions_config)


if __name__ == "__main__":
    typer.run(main)
