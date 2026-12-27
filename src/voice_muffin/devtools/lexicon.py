# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and edit the per-user lexicon stores from the command line."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.authoring.preview import RenderPreview
from voice_muffin.authoring.records import (
    ReplacementRecord,
    learned_category,
    vocabulary_record,
)
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    LexiconScoringConfig,
    load_config,
)
from voice_muffin.lexicon.learning import CONTEXT_BUCKET_NAMES, LearnedCorrection
from voice_muffin.lexicon.matcher import (
    build_lexicon_index,
    match_segment,
    span_words,
    spelling_key,
)
from voice_muffin.lexicon.model import (
    AuthoredStoreName,
    LexiconAuthoring,
    LexiconSnapshot,
    Pronunciation,
    UserReplacementEntry,
    VocabularyEntry,
)
from voice_muffin.lexicon.scoring import (
    LEXICON_CONTEXT_SOURCES,
    ContextBuckets,
    LearnedEvidence,
    LexiconContextSource,
    LexiconScoringContext,
    ScoreComponents,
    catalog_frequency_term,
    context_buckets_for,
    context_contributions,
    context_word_llr,
    frequency_term,
    score_catalog_pair,
    score_sound_alike,
)
from voice_muffin.lexicon.sound_alikes import SoundAlikesLoadError
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.punctuation_store import PunctuationStore
from voice_muffin.transcription.replacements import (
    BuiltinReplacementChanges,
    EffectiveReplacementCatalog,
    ReplacementCapitalization,
    ReplacementEntry,
    ReplacementJoin,
)

app = typer.Typer(
    help="Validate, list, and edit the per-user lexicon stores.",
    no_args_is_help=True,
)

_CONFIG_OPTION = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path.")
_DATA_DIR_OPTION = typer.Option(
    None,
    "--data-dir",
    help="Lexicon folder (overrides [lexicon] data_dir).",
)
_STORE_OPTION = typer.Option(
    "vocabulary",
    "--store",
    help="Which store to act on: vocabulary or replacements.",
)


def _console() -> Console:
    # IPA phones are outside legacy Windows code pages, including redirected
    # stdout, so every command reconfigures before printing.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    return Console()


def _open(config_path: Path, data_dir: Path | None) -> tuple[AppConfig, LexiconStore]:
    config = load_config(config_path)
    # The live counting basis, so opening the store never resets statistics.
    store = LexiconStore.from_app_config(config, data_dir=data_dir)
    return config, store


def _report_errors(console: Console, snapshot: LexiconSnapshot) -> None:
    if not snapshot.load_errors:
        return
    table = Table(title="Load Errors")
    table.add_column("Store")
    table.add_column("Failure")
    table.add_column("Path")
    table.add_column("Message")
    for error in snapshot.load_errors:
        table.add_row(error.store, error.failure, error.path, error.message)
    console.print(table)


def _report_shadowing(
    console: Console,
    effective: EffectiveReplacementCatalog,
) -> None:
    """Name every shipped form the user layer took over; never leave it silent."""

    if not effective.shadowed:
        return
    table = Table(title="Shadowed Shipped Forms")
    table.add_column("Form")
    table.add_column("Shipped entry")
    table.add_column("User entry")
    for shadowed in effective.shadowed:
        table.add_row(
            shadowed.form,
            shadowed.shipped_entry_id,
            shadowed.user_entry_id,
        )
    console.print(table)


def _report_builtin_changes(
    console: Console, changes: BuiltinReplacementChanges, stale: BuiltinReplacementChanges
) -> None:
    """Name every built-in entry the user overrode or disabled, and every one long gone."""

    if stale.ids:
        console.print(
            f"unused changes to built-in replacements this version does not have: "
            f"{', '.join(stale.ids)} (kept in the file; `remove-stale ID` forgets one)",
            markup=False, highlight=False, soft_wrap=True,
        )
    if changes.is_empty:
        return
    table = Table(title="Changed Built-in Replacements")
    for column in ("Id", "State", "Forms", "Written"):
        table.add_column(column)
    for entry_id in sorted({value.id for value in changes.overrides} | changes.disabled):
        override = changes.override(entry_id)
        states = [
            *(["customized"] if override is not None else []),
            *(["disabled"] if entry_id in changes.disabled else []),
        ]
        table.add_row(
            entry_id,
            ", ".join(states),
            "" if override is None else "\n".join(override.forms),
            "" if override is None else override.written,
        )
    console.print(table)


def _require_store_name(value: str) -> AuthoredStoreName:
    if value not in {"vocabulary", "replacements"}:
        raise typer.BadParameter("--store must be vocabulary or replacements")
    return cast(AuthoredStoreName, value)


def _service(config: AppConfig, store: LexiconStore) -> AuthoringService:
    """The same validated operations the Vocabulary Manager uses."""

    return AuthoringService(config, store, PunctuationStore.from_config(config.transcription))


def _rejected(console: Console, exc: Exception) -> typer.Exit:
    detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
    # Exact authored text must never be read as console markup.
    console.print("[red]rejected:[/red]", end=" ")
    console.print(str(detail), markup=False, highlight=False, soft_wrap=True)
    return typer.Exit(1)


def _report_categories(
    console: Console,
    title: str,
    authoring: LexiconAuthoring,
    store: AuthoredStoreName,
) -> None:
    table = Table(title=title)
    table.add_column("Id")
    table.add_column("Label")
    table.add_column("Source")
    table.add_column("Entries", justify="right")
    for category in authoring.categories(store):
        count = authoring.entry_count(store, category.id)
        table.add_row(category.id, category.label, category.layer, str(count))
    console.print(table)


@app.command()
def validate(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Load both stores and print their identity, counts, and any load error."""

    console = _console()
    config, store = _open(config_path, data_dir)
    snapshot = store.snapshot()
    effective = snapshot.effective_replacements(config.replacement_catalog)

    summary = Table(title="Lexicon Validation")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Data directory", str(store.data_dir))
    summary.add_row("Locale", snapshot.locale)
    summary.add_row("Vocabulary file", str(store.vocabulary_path))
    summary.add_row("Replacements file", str(store.replacements_path))
    summary.add_row("Vocabulary entries", str(len(snapshot.vocabulary)))
    summary.add_row("User replacement entries", str(len(snapshot.replacements)))
    summary.add_row(
        "Shipped replacement entries",
        str(len(config.replacement_catalog.entries)),
    )
    summary.add_row("Effective matchable forms", str(effective.form_count))
    summary.add_row("Lexicon generation", snapshot.generation.value)
    summary.add_row("Vocabulary digest", snapshot.generation.vocabulary_digest)
    summary.add_row("Replacements digest", snapshot.generation.replacements_digest)
    console.print(summary)
    authoring = store.authoring()
    _report_categories(console, "Vocabulary Categories", authoring, "vocabulary")
    _report_categories(console, "Replacement Categories", authoring, "replacements")
    _report_shadowing(console, effective)
    _report_builtin_changes(console, snapshot.builtin_changes, authoring.stale_builtins)
    _report_errors(console, snapshot)

    if snapshot.has_errors:
        raise typer.Exit(1)


@app.command("list")
def list_entries(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
    phones: bool = typer.Option(
        False,
        "--phones",
        help="Print each pronunciation's cached phones and provider identity.",
    ),
    category: str | None = typer.Option(
        None, "--category", help="Only entries of this category id."
    ),
    source: str = typer.Option(
        "user",
        "--source",
        help="Replacements only: user, shipped, or effective (what matching uses).",
    ),
) -> None:
    """Print the entries of one store exactly as they are stored."""

    console = _console()
    selected = _require_store_name(store_name)
    if source not in {"user", "shipped", "effective"}:
        raise typer.BadParameter("--source must be user, shipped, or effective")
    if selected == "vocabulary" and source == "shipped":
        raise typer.BadParameter("custom vocabulary has no shipped entries")
    config, store = _open(config_path, data_dir)
    authoring = store.authoring()
    snapshot = authoring.snapshot
    _report_errors(console, snapshot)
    if category is not None and all(
        value.id != category for value in authoring.categories(selected)
    ):
        raise _rejected(console, KeyError(f"unknown category: {category!r}"))

    if selected == "vocabulary":
        _list_vocabulary(console, authoring, category, phones)
        return
    _list_replacements(console, config, authoring, category, source)


def _list_vocabulary(
    console: Console, authoring: LexiconAuthoring, category: str | None, phones: bool
) -> None:
    table = Table(title="Custom Vocabulary")
    table.add_column("Id")
    table.add_column("Category")
    table.add_column("Written")
    table.add_column("Case")
    table.add_column("Joins")
    table.add_column("Boost", justify="right")
    table.add_column("Auto")
    table.add_column("Pronunciations")
    for entry in authoring.snapshot.vocabulary:
        placed = authoring.vocabulary_layout.category_of(entry.id)
        if category is not None and placed != category:
            continue
        table.add_row(
            entry.id,
            placed,
            entry.written,
            entry.capitalization,
            f"{entry.join_left}/{entry.join_right}",
            f"{entry.boost:+.2f}",
            str(entry.auto_replace).lower(),
            "\n".join(_describe(value, phones) for value in entry.pronunciations),
        )
    console.print(table)


def _list_replacements(
    console: Console,
    config: AppConfig,
    authoring: LexiconAuthoring,
    category: str | None,
    source: str,
) -> None:
    changes = authoring.snapshot.builtin_changes
    effective = authoring.snapshot.effective_replacements(config.replacement_catalog)
    taken = {(value.shipped_entry_id, value.form) for value in effective.shadowed}
    table = Table(title=f"Hard Replacements ({source})")
    for column in ("Id", "Source", "Category", "Forms", "Written", "Case", "Joins"):
        table.add_column(column)
    # `shipped` lists the defaults as authored; `effective` what matching uses,
    # so an overridden entry shows its override and a disabled one is absent.
    layers: tuple[
        tuple[str, tuple[ReplacementEntry, ...], Callable[[str], str]], ...
    ] = (
        (
            "user",
            authoring.snapshot.replacements,
            authoring.replacement_layout.category_of,
        ),
        (
            "shipped",
            effective.shipped if source == "effective" else config.replacement_catalog.entries,
            authoring.builtin_category,
        ),
    )
    for layer, entries, category_of in layers:
        if source not in {layer, "effective"}:
            continue
        for entry in entries:
            placed = category_of(entry.id)
            # The effective view lists only what still matches; shadowing is per form.
            forms = [
                form
                for form in entry.forms
                if not (
                    source == "effective" and layer == "shipped" and (entry.id, form) in taken
                )
            ]
            if not forms or (category is not None and placed != category):
                continue
            table.add_row(
                entry.id,
                layer,
                placed,
                "\n".join(forms),
                entry.written,
                entry.capitalization,
                f"{entry.join_left}/{entry.join_right}",
            )
    console.print(table)
    _report_shadowing(console, effective)
    _report_builtin_changes(console, changes, authoring.stale_builtins)


def _describe(pronunciation: Pronunciation, phones: bool) -> str:
    label = pronunciation.spelling or "(manual)"
    text = f"{pronunciation.source}: {label}"
    if not phones:
        return text
    rendered = " ".join(pronunciation.phones) if pronunciation.phones else "(none)"
    return f"{text}\n  {rendered}\n  {pronunciation.identity or '(no identity)'}"


@app.command()
def add(
    entry_id: str = typer.Option(..., "--id", help="Stable id, e.g. v_kubernetes."),
    written: str = typer.Option(..., "--written", help="The written target."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
    sounds_like: list[str] = typer.Option(
        [],
        "--sounds-like",
        help="Vocabulary only; a respelling of how the word is heard. Repeatable.",
    ),
    form: list[str] = typer.Option(
        [],
        "--form",
        help="Replacements only; an exact spoken form. Repeatable, required.",
    ),
    capitalization: str = typer.Option(
        "normal",
        "--capitalization",
        help="normal or literal.",
    ),
    join_left: str = typer.Option("policy", "--join-left", help="policy or join."),
    join_right: str = typer.Option("policy", "--join-right", help="policy or join."),
    boost: float = typer.Option(0.0, "--boost", help="Vocabulary only; logit units."),
    auto_replace: bool = typer.Option(
        True,
        "--auto-replace/--no-auto-replace",
        help="Vocabulary only; false makes the entry offer-only.",
    ),
    pronounce_now: bool = typer.Option(
        True,
        "--pronounce/--no-pronounce",
        help="Vocabulary only; fill the phone caches after saving.",
    ),
    category: str | None = typer.Option(
        None,
        "--category",
        help="An existing category id. Omitted: a new entry goes to general, "
        "an edited one keeps its category.",
    ),
) -> None:
    """Insert or replace one entry, writing the store atomically."""

    console = _console()
    selected = _require_store_name(store_name)
    config, store = _open(config_path, data_dir)
    try:
        if selected == "vocabulary":
            if form:
                raise typer.BadParameter("--form applies to --store replacements")
            snapshot = store.save_vocabulary_entry(
                VocabularyEntry(
                    id=entry_id,
                    written=written,
                    capitalization=cast(ReplacementCapitalization, capitalization),
                    join_left=cast(ReplacementJoin, join_left),
                    join_right=cast(ReplacementJoin, join_right),
                    boost=boost,
                    auto_replace=auto_replace,
                    pronunciations=(
                        Pronunciation("auto", written),
                        *(
                            Pronunciation("sounds_like", value)
                            for value in sounds_like
                        ),
                    ),
                ),
                category=category,
            )
        else:
            if sounds_like:
                raise typer.BadParameter("--sounds-like applies to --store vocabulary")
            if not form:
                raise typer.BadParameter("--form is required for --store replacements")
            snapshot = store.save_user_replacement(
                UserReplacementEntry(
                    id=entry_id,
                    forms=tuple(form),
                    written=written,
                    capitalization=cast(ReplacementCapitalization, capitalization),
                    join_left=cast(ReplacementJoin, join_left),
                    join_right=cast(ReplacementJoin, join_right),
                ),
                category=category,
            )
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc

    if selected == "vocabulary" and pronounce_now:
        store.attach_pronunciation_service(PronunciationService(config.phonetics))
        result = store.refresh_pronunciations()
        if result.failure is not None:
            console.print(f"[yellow]pronunciation unavailable:[/yellow] {result.failure}")
        else:
            console.print(
                f"regenerated {result.regenerated} pronunciation(s) "
                f"as {result.provider_identity}"
            )
        snapshot = store.snapshot()

    # A rename also refreshes linked learned entries, written asynchronously.
    _close(console, store)
    console.print(
        f"saved {entry_id!r} to {selected}; "
        f"generation {snapshot.generation.value}"
    )


@app.command()
def remove(
    entry_id: str = typer.Argument(..., help="The stable id to remove."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Delete one entry, writing the store atomically."""

    console = _console()
    selected = _require_store_name(store_name)
    _, store = _open(config_path, data_dir)
    cascaded: tuple[str, ...] = ()
    try:
        if selected == "vocabulary":
            snapshot = store.remove_vocabulary_entry(entry_id)
            # Deleting a vocabulary entry cascades to its learned entries; the
            # store's details describe this publication until the next one.
            cascaded = store.last_change.cascaded
        else:
            snapshot = store.remove_user_replacement(entry_id)
    except KeyError as exc:
        console.print(f"[red]not found:[/red] {exc}")
        raise typer.Exit(1) from exc

    _close(console, store)
    console.print(
        f"removed {entry_id!r} from {selected}; "
        f"generation {snapshot.generation.value}"
    )
    if cascaded:
        console.print(
            f"also removed {len(cascaded)} linked learned correction(s): "
            + ", ".join(cascaded),
            markup=False,
            highlight=False,
            soft_wrap=True,
        )


@app.command("start-over")
def start_over(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Set a store that fails to load aside as a backup, and begin with an empty one."""

    console = _console()
    selected = _require_store_name(store_name)
    _, store = _open(config_path, data_dir)
    try:
        backup = store.start_over(selected)
    except (OSError, RuntimeError) as exc:
        raise _rejected(console, exc) from exc
    _close(console, store)
    console.print(
        f"started over with an empty {selected}; the old file is {backup}",
        markup=False, highlight=False, soft_wrap=True,
    )


@app.command("remove-stale")
def remove_stale(
    entry_id: str = typer.Argument(..., help="A changed built-in this version does not have."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Forget an unused change to a built-in replacement."""

    console = _console()
    _, store = _open(config_path, data_dir)
    try:
        store.remove_stale_builtin(entry_id)
    except (KeyError, OSError, RuntimeError) as exc:
        raise _rejected(console, exc) from exc
    _close(console, store)
    console.print(f"removed the unused change to {entry_id!r}")


@app.command()
def pronounce(
    text: str = typer.Argument(..., help="Text or respelling to pronounce."),
    config_path: Path = _CONFIG_OPTION,
) -> None:
    """Print the phones the live provider produces for one spelling."""

    console = _console()
    config = load_config(config_path)
    service = PronunciationService(config.phonetics)
    try:
        # One item, not one per word: a multi-word respelling is matched as a
        # single span, exactly as a stored pronunciation is.
        phones = service.pronounce((text,))[0]
    except RuntimeError as exc:
        console.print(f"[red]pronunciation unavailable:[/red] {exc}")
        raise typer.Exit(1) from exc

    table = Table(title="Pronunciation")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Spelling", text)
    table.add_row("Phones", " ".join(phones) if phones else "(none)")
    table.add_row("Phone count", str(len(phones)))
    table.add_row("Provider identity", service.provider.identity)
    console.print(table)


@app.command()
def match(
    text: str = typer.Argument(..., help="One directive segment of heard text."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    before: str = typer.Option(
        "", "--before", help="Text before the insertion point, for the context term."
    ),
    after: str = typer.Option(
        "", "--after", help="Text after the insertion point, for the context term."
    ),
    context_source: str = typer.Option(
        "captured",
        "--context-source",
        help="captured, continuity, or none.",
    ),
    utterance_before: str = typer.Option(
        "",
        "--utterance-before",
        help="Other segments of the same utterance, before this one.",
    ),
    utterance_after: str = typer.Option(
        "",
        "--utterance-after",
        help="Other segments of the same utterance, after this one.",
    ),
) -> None:
    """Score one segment against the vocabulary and print every candidate."""

    console = _console()
    if context_source not in LEXICON_CONTEXT_SOURCES:
        raise typer.BadParameter("--context-source must be captured, continuity, or none")
    config, store = _open(config_path, data_dir)
    snapshot = store.snapshot()
    _report_errors(console, snapshot)
    index = build_lexicon_index(snapshot)

    service = PronunciationService(config.phonetics)
    spoken = tuple(dict.fromkeys(word.text.casefold() for word in span_words(text)))
    phones: dict[str, tuple[str, ...]] = {}
    identity = ""
    try:
        phones = dict(zip(spoken, service.pronounce(spoken), strict=True))
        identity = service.provider.identity
    except RuntimeError as exc:
        # The matcher still finds exact spellings without phones, so a missing
        # provider degrades the table rather than emptying it.
        console.print(f"[yellow]pronunciation unavailable:[/yellow] {exc}")

    scoring_context = (
        LexiconScoringContext.bounded(
            before, after, cast(LexiconContextSource, context_source)
        )
        if context_source != "none"
        else LexiconScoringContext()
    )
    result = match_segment(
        text,
        index,
        phones,
        context=scoring_context,
        utterance_before=utterance_before,
        utterance_after=utterance_after,
        config=config.lexicon,
        common_words=config.common_words,
        phones_identity=identity,
        stopwords=config.stopwords.words,
    )

    summary = Table(title="Lexicon Match")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Text", text)
    summary.add_row("Vocabulary entries", str(len(snapshot.vocabulary)))
    summary.add_row("Match targets", str(len(index.targets)))
    summary.add_row("Common words", str(len(config.common_words)))
    summary.add_row("Context source", scoring_context.source)
    summary.add_row("Provider identity", identity or "(unavailable)")
    summary.add_row("Candidates", str(len(result.candidates)))
    summary.add_row("Applied", str(len(result.applied)))
    console.print(summary)

    if not result.candidates:
        console.print("no candidates")
        return

    # Three narrow tables rather than one wide one: fourteen columns wrap into
    # illegibility at any ordinary terminal width, and this output exists to be
    # read.
    table = Table(title="Candidates")
    table.add_column("Span")
    table.add_column("Heard")
    table.add_column("Entry")
    table.add_column("Written")
    table.add_column("p", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Disposition")
    for candidate in result.candidates:
        table.add_row(
            f"{candidate.start}:{candidate.end}",
            candidate.heard,
            candidate.entry_id,
            candidate.written + (" (no-op)" if candidate.no_op else ""),
            f"{candidate.p:.3f}",
            f"{candidate.score:.3f}",
            candidate.disposition,
        )
    console.print(table)

    parts_table = Table(title="Score Components")
    parts_table.add_column("Span")
    parts_table.add_column("Entry")
    for column in ("sim", "prior", "context", "boost", "penalty", "z", "score"):
        parts_table.add_column(column, justify="right")
    for candidate in result.candidates:
        parts = candidate.components
        parts_table.add_row(
            f"{candidate.start}:{candidate.end}",
            candidate.entry_id,
            f"{parts.similarity:+.3f}",
            f"{parts.prior:+.3f}",
            f"{parts.context:+.3f}",
            f"{parts.boost:+.3f}",
            f"-{parts.common_word_penalty:.3f}" if parts.common_word_penalty else "0.000",
            f"{parts.z:+.3f}",
            f"{parts.score:.3f}",
        )
    console.print(parts_table)

    phones_table = Table(title="Pronunciations")
    phones_table.add_column("Span")
    phones_table.add_column("Matched")
    phones_table.add_column("Heard phones")
    phones_table.add_column("Entry phones")
    for candidate in result.candidates:
        phones_table.add_row(
            f"{candidate.start}:{candidate.end}",
            f"{candidate.matched_source}: {candidate.matched_spelling or '(phones)'}",
            " ".join(candidate.heard_phones) or "(exact spelling)",
            " ".join(candidate.matched_phones) or "(none)",
        )
    console.print(phones_table)


# ---------------------------------------------------------------------------
# Categories (M133)

categories_app = typer.Typer(
    help="List, create, rename, remove, and fill categories. Organization only: "
    "none of it changes what is matched or how.",
    no_args_is_help=True,
)
app.add_typer(categories_app, name="categories")

_CATEGORY_ID_OPTION = typer.Option(..., "--id", help="Stable category id.")


@categories_app.command("list")
def categories_list(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Print every category an entry of one store may use."""

    console = _console()
    selected = _require_store_name(store_name)
    _, store = _open(config_path, data_dir)
    authoring = store.authoring()
    _report_errors(console, authoring.snapshot)
    _report_categories(console, f"{selected.title()} Categories", authoring, selected)


def _category_edit(
    config_path: Path,
    data_dir: Path | None,
    store_name: str,
    change: Callable[[LexiconStore, AuthoredStoreName], LexiconSnapshot],
    done: str,
) -> None:
    console = _console()
    selected = _require_store_name(store_name)
    _, store = _open(config_path, data_dir)
    before = store.snapshot().generation.value
    try:
        snapshot = change(store, selected)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    _close(console, store)
    # The generation is what matching reads, so its staying the same is the
    # evidence that only organization changed.
    unchanged = snapshot.generation.value == before
    console.print(
        f"{done}; generation {snapshot.generation.value} "
        f"({'unchanged' if unchanged else 'changed'})",
        markup=False, highlight=False, soft_wrap=True,
    )


@categories_app.command("create")
def categories_create(
    category_id: str = _CATEGORY_ID_OPTION,
    label: str = typer.Option(..., "--label", help="User-facing name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Create an empty category."""

    _category_edit(
        config_path, data_dir, store_name,
        lambda store, name: store.create_category(name, category_id, label),
        f"created category {category_id!r}",
    )


@categories_app.command("rename")
def categories_rename(
    category_id: str = _CATEGORY_ID_OPTION,
    label: str = typer.Option(..., "--label", help="New user-facing name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Change a category's label; its id and its entries stay."""

    _category_edit(
        config_path, data_dir, store_name,
        lambda store, name: store.rename_category(name, category_id, label),
        f"renamed category {category_id!r}",
    )


@categories_app.command("remove")
def categories_remove(
    category_id: str = _CATEGORY_ID_OPTION,
    move_to: str | None = typer.Option(
        None, "--move-to", help="Category that receives its entries; required unless empty."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Remove a category. Its entries are never deleted with it."""

    _category_edit(
        config_path, data_dir, store_name,
        lambda store, name: store.delete_category(name, category_id, move_to=move_to),
        f"removed category {category_id!r}",
    )


@categories_app.command("move")
def categories_move(
    entry_id: str = typer.Option(..., "--entry", help="Stable id of the entry to move."),
    category_id: str = typer.Option(..., "--to", help="Category id to move it to."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    store_name: str = _STORE_OPTION,
) -> None:
    """Move one entry; every other field of it stays exactly as it was."""

    _category_edit(
        config_path, data_dir, store_name,
        lambda store, name: store.move_entry(name, entry_id, category_id),
        f"moved {entry_id!r} to {category_id!r}",
    )


@app.command()
def preview(
    text: str = typer.Argument(..., help="Text as the recognizer would hear it."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Render typed text with the hard replacements; nothing is typed, saved, or learned."""

    console = _console()
    config, store = _open(config_path, data_dir)
    _report_errors(console, store.snapshot())
    print_render_preview(console, _service(config, store).preview_replacement(text))


def print_render_preview(console: Console, result: RenderPreview) -> None:
    """Exact rendered text with line breaks shown, or why nothing was rendered."""

    if result.rendered is None:
        console.print(f"not rendered: {result.failure}", markup=False, highlight=False)
        raise typer.Exit(1)
    console.print(f"rendered={result.rendered!r}", markup=False, highlight=False, soft_wrap=True)
    for value in result.replacements:
        console.print(f"  replacement {value}", markup=False, highlight=False, soft_wrap=True)


# ---------------------------------------------------------------------------
# Learned corrections (M132)

corrections_app = typer.Typer(
    help=(
        "Inspect and control learned corrections. Edits here while the app runs "
        "are overwritten by its next save: stop it first, or reload afterwards."
    ),
    no_args_is_help=True,
)
app.add_typer(corrections_app, name="corrections")


def _close(console: Console, store: LexiconStore) -> None:
    """Flush the learned store and say plainly whether the file is up to date."""

    if store.close():
        return
    status = store.corrections_status()
    console.print(
        f"[red]not saved:[/red] revision {status.revision}, saved {status.saved_revision}: "
        f"{status.last_error or 'flush timed out'}"
    )
    raise typer.Exit(1)


def _require_correction(console: Console, store: LexiconStore, key: str) -> LearnedCorrection:
    try:
        return store.correction(key)
    except KeyError as exc:
        console.print(f"[red]not found:[/red] {key}")
        raise typer.Exit(1) from exc


@corrections_app.command("list")
def corrections_list(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Print every learned entry with its counters, overrides, and phones."""

    console = _console()
    config, store = _open(config_path, data_dir)
    snapshot = store.snapshot()
    _report_errors(console, snapshot)
    status = store.corrections_status()
    console.print(
        f"corrections: {status.entries} entries, status={status.status}, "
        f"path={status.path}, basis={store.counting_basis.describe()}"
        + (" OVER CAPACITY" if status.over_capacity else "")
    )
    authoring = store.authoring()
    routes = {entry.id for entry in snapshot.learned if entry.is_route}
    matched = {entry.id for entry in snapshot.learned}
    # One key=value line per entry rather than a table: nothing is ever
    # truncated to the terminal width, so exact heard text stays visible.
    for entry in store.corrections():
        counts = entry.counts
        matching = (
            "withheld" if entry.key not in matched
            else "route" if entry.key in routes
            else "evidence"
        )
        console.print(
            f"{entry.key} kind={entry.kind} "
            f"category={learned_category(entry, authoring).id} heard={entry.heard} "
            f"replacement={entry.replacement} target={entry.vocabulary_id or '-'} "
            f"offered={counts.offered} selected={counts.selected} "
            f"rejected={counts.rejected} dismissed={counts.dismissed} "
            f"reverted={counts.reverted} auto_applied={counts.auto_applied} "
            f"boost={entry.override_boost:+.2f} disabled={entry.override_disabled} "
            f"matching={matching} phones={len(entry.heard_phones)} "
            f"last_selected={entry.last_selected or '-'}",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
    del config


@corrections_app.command("show")
def corrections_show(
    key: str = typer.Argument(..., help="The lc_... key from `corrections list`."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    context: str = typer.Option(
        "",
        "--context",
        help="Captured text before an utterance consisting of the heard spelling.",
    ),
    before: str = typer.Option(
        "", "--before", help="Utterance words placed before the heard spelling."
    ),
    after: str = typer.Option(
        "", "--after", help="Utterance words placed after the heard spelling."
    ),
) -> None:
    """Print one entry's counters, per-word LLR and support, and a score breakdown.

    `--context` is captured before-text around an utterance that is exactly the
    heard spelling; `--before/--after` place words inside the utterance. Neither
    reproduces an original near bucket unless the words are the same.
    """

    console = _console()
    config, store = _open(config_path, data_dir)
    entry = _require_correction(console, store, key)
    scoring = config.lexicon.scoring
    counts = entry.counts
    summary = Table(title="Learned Correction")
    summary.add_column("Field")
    summary.add_column("Value")
    for label, value in (
        ("Key", entry.key),
        ("Kind", entry.kind),
        ("Heard", entry.heard),
        ("Replacement", entry.replacement),
        ("Vocabulary id", entry.vocabulary_id or "-"),
        ("Category", learned_category(entry, store.authoring()).label),
        ("Phones", " ".join(entry.heard_phones) or "(none)"),
        ("Phones identity", entry.phones_identity or "(none)"),
        (
            "Counts",
            (
                f"offered={counts.offered} selected={counts.selected} "
                f"rejected={counts.rejected} dismissed={counts.dismissed} "
                f"reverted={counts.reverted} auto_applied={counts.auto_applied}"
            ),
        ),
        ("First seen", entry.first_seen),
        ("Last selected", entry.last_selected or "-"),
        (
            "Override",
            f"boost={entry.override_boost:+.2f} disabled={entry.override_disabled}",
        ),
        ("Counting basis", store.counting_basis.describe()),
    ):
        summary.add_row(label, value)
    console.print(summary)

    words = Table(title="Context Words")
    for column in ("Bucket", "Word", "selected", "rejected", "llr", "support"):
        words.add_column(column)
    for bucket in CONTEXT_BUCKET_NAMES:
        for word, (chosen, refused) in entry.table(bucket).items():
            llr = context_word_llr(
                chosen,
                refused,
                selected_events=counts.selected,
                rejected_events=counts.rejected,
                smoothing=scoring.context_smoothing,
            )
            words.add_row(
                bucket, word, str(chosen), str(refused), f"{llr:+.3f}",
                "yes" if chosen + refused >= scoring.context_min_support else "below",
            )
    console.print(words)

    utterance = " ".join(value for value in (before.strip(), entry.heard, after.strip()) if value)
    scoring_context = (
        LexiconScoringContext.bounded(context, "", "captured")
        if context
        else LexiconScoringContext()
    )
    snapshot = store.snapshot()
    projection = next((value for value in snapshot.learned if value.id == key), None)
    rows: list[tuple[str, str, ScoreComponents, str, ContextBuckets]] = []
    if projection is not None and (entry.kind == "vocabulary" or projection.is_route):
        # The real matcher, exact routes only: the same formula dictation uses.
        result = match_segment(
            utterance,
            build_lexicon_index(snapshot),
            {},
            context=scoring_context,
            config=config.lexicon,
            common_words=config.common_words,
            stopwords=config.stopwords.words,
        )
        rows.extend(
            (candidate.heard, candidate.written, candidate.components, candidate.disposition,
             candidate.context)
            for candidate in result.candidates
            if candidate.learned_id == key
        )
    elif entry.kind != "vocabulary":
        # Evidence only: a homophone or variant never chosen, scored the way
        # `correct that` scores its catalog pair.
        words_in = span_words(utterance)
        start = len(span_words(before.strip())) if before.strip() else 0
        buckets = context_buckets_for(
            segment_words=words_in,
            token_start=start,
            token_end=start + len(span_words(entry.heard)),
            context=scoring_context,
            scoring=scoring,
            stopwords=config.stopwords.words,
        )
        if entry.kind == "sound_alike":
            # Scored the way `correct that` scores a shipped sound-alike (M200),
            # when the shipped list still holds the pair.
            settings = config.lexicon.sound_alikes
            shipped = config.sound_alikes
            listed = None
            if shipped is not None:
                try:
                    listed = next((value for value in shipped.lookup(entry.heard)
                                   if spelling_key(value.target) == spelling_key(entry.replacement)), None)
                except SoundAlikesLoadError as exc:
                    console.print(f"sound-alike list unavailable: {exc}", markup=False)
            if listed is None or shipped is None:
                console.print(
                    f"the shipped sound-alike list no longer holds {entry.heard!r} -> "
                    f"{entry.replacement!r}; history only, no score", markup=False,
                )
            else:
                frequency, frequency_counts = frequency_term(
                    entry.heard, entry.replacement, config.word_frequencies, settings.frequency_weight
                )
                components = score_sound_alike(
                    similarity=listed.similarity, min_similarity=shipped.header.min_similarity,
                    weight=settings.weight, buckets=buckets, evidence=entry.evidence,
                    boost=entry.override_boost, context_weight=settings.context_weight,
                    scoring=scoring, frequency=frequency, frequency_counts=frequency_counts,
                )
                rows.append((entry.heard, entry.replacement, components, "sound_alike_offer", buckets))
        else:
            frequency, frequency_counts = catalog_frequency_term(
                entry.heard, entry.replacement, config.word_frequencies, scoring
            )
            components = score_catalog_pair(
                buckets=buckets,
                evidence=entry.evidence,
                boost=entry.override_boost,
                scoring=scoring,
                frequency=frequency,
                frequency_counts=frequency_counts,
            )
            rows.append((entry.heard, entry.replacement, components, "catalog_offer", buckets))
    console.print(f"Score for {utterance!r}", markup=False, highlight=False)
    if not rows:
        console.print("no matcher candidate for this entry in that utterance")
    for heard, written, parts, disposition, buckets_used in rows:
        console.print(
            f"heard={heard} written={written} sim={parts.similarity:+.3f} "
            f"prior={parts.prior:+.3f} frequency={parts.frequency:+.3f} "
            f"context={parts.context:+.3f} "
            f"boost={parts.boost:+.3f} penalty={parts.common_word_penalty:.3f} "
            f"support={parts.context_support} score={parts.score:.3f} "
            f"disposition={disposition}",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        console.print(
            _context_words_line(buckets_used, entry.evidence, scoring),
            markup=False,
            highlight=False,
            soft_wrap=True,
        )


def _context_words_line(
    buckets: ContextBuckets, evidence: LearnedEvidence, scoring: LexiconScoringConfig
) -> str:
    """Which present context words the term counted, and which the per-bucket limit dropped."""

    counted: dict[str, list[str]] = {}
    dropped: dict[str, list[str]] = {}
    for value in context_contributions(buckets, evidence, scoring):
        side = counted if value.counted else dropped
        side.setdefault(value.bucket, []).append(f"{value.word}({value.llr:+.3f})")

    def listed(groups: dict[str, list[str]]) -> str:
        return " ".join(f"{bucket}=" + ",".join(words) for bucket, words in groups.items()) or "-"

    return f"  context counted: {listed(counted)}; not counted: {listed(dropped)}"


@corrections_app.command("log")
def corrections_log(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    lines: int = typer.Option(10, "-n", help="How many of the newest lines to print."),
) -> None:
    """Print the newest debug-log lines; the product itself never reads this log."""

    console = _console()
    _, store = _open(config_path, data_dir)
    records: list[str] = []
    for path in (store.debug_log_rollover_path, store.debug_log_path):
        if path.is_file():
            records.extend(path.read_text(encoding="utf-8").splitlines())
    if not records:
        console.print(f"no debug log at {store.debug_log_path}")
        return
    for line in records[-max(0, lines):]:
        # Printed exactly: the log is diagnostic evidence.
        console.print(line, markup=False, highlight=False, soft_wrap=True)


def _edit(
    console: Console, store: LexiconStore, key: str, action: str, change: Callable[[], object]
) -> None:
    _require_correction(console, store, key)
    try:
        change()
    except (RuntimeError, TypeError, ValueError) as exc:
        console.print(f"[red]rejected:[/red] {exc}")
        raise typer.Exit(1) from exc
    _close(console, store)
    console.print(f"{action} {key}; generation {store.snapshot().generation.value}")


@corrections_app.command("boost")
def corrections_boost(
    key: str = typer.Argument(...),
    value: float = typer.Option(..., "--value", help="Logit units within +/-2; 0 clears the pin."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Set a learned entry's boost override."""

    console = _console()
    _, store = _open(config_path, data_dir)
    _edit(console, store, key, f"boosted by {value:+.2f}", lambda: store.set_correction_boost(key, value))


@corrections_app.command("disable")
def corrections_disable(
    key: str = typer.Argument(...),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Stop suggesting this correction; its history is kept (unlike delete)."""

    console = _console()
    _, store = _open(config_path, data_dir)
    _edit(console, store, key, "disabled", lambda: store.set_correction_disabled(key, True))


@corrections_app.command("enable")
def corrections_enable(
    key: str = typer.Argument(...),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Clear a disable override."""

    console = _console()
    _, store = _open(config_path, data_dir)
    _edit(console, store, key, "enabled", lambda: store.set_correction_disabled(key, False))


@corrections_app.command("delete")
def corrections_delete(
    key: str = typer.Argument(...),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Delete one entry: a history reset, not a ban (use disable to stop suggestions)."""

    console = _console()
    _, store = _open(config_path, data_dir)
    _edit(console, store, key, "deleted", lambda: store.delete_correction(key))


@corrections_app.command("promote")
def corrections_promote(
    key: str = typer.Argument(..., help="The lc_... key from `corrections list`."),
    entry_id: str = typer.Option(..., "--id", help="Stable id of the new hard replacement."),
    written: str | None = typer.Option(
        None, "--written", help="Written form; the correction's target when omitted."
    ),
    form: list[str] = typer.Option(
        [], "--form", help="Exact form; the heard text when omitted. Repeatable."
    ),
    category: str = typer.Option(
        "general", "--category", help="Category id for the new replacement."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Save a correction as a hard replacement, then disable the learned source."""

    console = _console()
    config, store = _open(config_path, data_dir)
    _require_correction(console, store, key)
    service = _service(config, store)
    try:
        draft = service.promotion_draft(key).entry
        record = ReplacementRecord(
            UserReplacementEntry(
                id=entry_id,
                forms=tuple(form) or draft.forms,
                written=written or draft.written,
                capitalization=draft.capitalization,
                join_left=draft.join_left,
                join_right=draft.join_right,
            ),
            category,
        )
        result = service.promote_correction(key, record)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        # Nothing was disabled: the authored save comes first.
        raise _rejected(console, exc) from exc
    if not result.disabled:
        console.print(
            f"saved {entry_id!r}, but {key} is NOT disabled: {result.error}; "
            f"run `corrections disable {key}` to finish",
            markup=False, highlight=False, soft_wrap=True,
        )
        raise typer.Exit(1)
    _close(console, store)
    console.print(f"promoted {key} to {entry_id!r}; the learned correction is disabled")


@corrections_app.command("sounds-like")
def corrections_sounds_like(
    key: str = typer.Argument(..., help="The lc_... key from `corrections list`."),
    vocabulary_id: str | None = typer.Option(
        None, "--vocabulary-id", help="Target entry; the linked one when omitted."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Add the heard spelling to a vocabulary entry; the correction is left as it is."""

    console = _console()
    config, store = _open(config_path, data_dir)
    _require_correction(console, store, key)
    try:
        saved = _service(config, store).add_sounds_like(key, vocabulary_id)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    if saved.pronunciation_failure:
        console.print(f"[yellow]pronunciation unavailable:[/yellow] {saved.pronunciation_failure}")
    _close(console, store)
    current = vocabulary_record(store.authoring(), saved.record.id)
    spellings = saved.record.entry.spellings if current is None else current.entry.spellings
    console.print(
        f"added to {saved.record.id!r}; spellings: {', '.join(spellings)}",
        markup=False, highlight=False, soft_wrap=True,
    )


@corrections_app.command("reset")
def corrections_reset(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Erase all learned history after keeping one corrections.json.bak."""

    console = _console()
    _, store = _open(config_path, data_dir)
    try:
        store.reset_corrections()
    except OSError as exc:
        console.print(f"[red]backup failed; nothing was reset:[/red] {exc}")
        raise typer.Exit(1) from exc
    _close(console, store)
    console.print(f"reset {store.corrections_path}")


if __name__ == "__main__":
    app()
