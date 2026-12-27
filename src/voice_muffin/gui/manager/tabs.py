# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The four Vocabulary Manager tabs: how each catalog lists, edits, and saves.

A tab turns immutable store data into rows and drafts, and drafts into worker
actions. It never touches a widget or a file: every action it returns runs on
the authoring worker through the service that owns the stores.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, cast

from voice_muffin.authoring.preview import MatchPreview, RenderPreview
from voice_muffin.authoring.records import (
    LEARNED_HOMOPHONES,
    LEARNED_SOUND_ALIKES,
    LEARNED_UNAVAILABLE,
    LEARNED_VARIANTS,
    BuiltinReplacementRecord,
    PunctuationDeclaration,
    ReplacementRecord,
    VocabularyRecord,
    builtin_replacement_record,
    builtin_replacement_records,
    learned_category,
    replacement_record,
    vocabulary_learned_category,
    vocabulary_record,
)
from voice_muffin.authoring.service import AuthoringService, punctuation_declaration
from voice_muffin.core.categories import GENERAL_CATEGORY_ID, Category
from voice_muffin.core.config import LexiconScoringConfig
from voice_muffin.lexicon.corrections_store import CorrectionsLoadReport, PersistenceStatus
from voice_muffin.lexicon.learning import CONTEXT_BUCKET_NAMES, LearnedCorrection
from voice_muffin.lexicon.model import (
    LexiconAuthoring,
    Pronunciation,
    UserReplacementEntry,
    VocabularyEntry,
)
from voice_muffin.lexicon.pronunciations import ensure_automatic_pronunciation
from voice_muffin.lexicon.scoring import context_word_llr
from voice_muffin.transcription.punctuation import SpokenPunctuationEntry
from voice_muffin.transcription.punctuation_store import (
    PunctuationAuthoring,
    PunctuationRecord,
)
from voice_muffin.transcription.replacements import (
    EffectiveReplacementCatalog,
    ReplacementCatalog,
)

from .core import EditorTab, WorkerAction
from .model import (
    ALL_FILTER,
    BuiltinState,
    CorrectionHistory,
    Draft,
    ListRow,
    RecordAction,
    RecordRef,
    SaveOutcome,
    builtin_actions,
    derived_category,
    user_actions,
)

TabName: TypeAlias = Literal["vocabulary", "replacements", "punctuation", "corrections"]
TAB_NAMES: tuple[TabName, ...] = ("vocabulary", "replacements", "punctuation", "corrections")
TAB_LABELS: Mapping[str, str] = {
    "vocabulary": "Custom vocabulary",
    "replacements": "Literal replacements",
    "punctuation": "Punctuation",
    "corrections": "Learned corrections",
}
TAB_DESCRIPTIONS: Mapping[str, str] = {
    "vocabulary": (
        "match similar pronunciations to a chosen spelling, with optional boost and learned support."
    ),
    "replacements": (
        "match exact final recognition words to a spelling (no learning or boost), "
        "e.g. “my email address”."
    ),
    "punctuation": (
        "match exact spoken forms to punctuation, spaces, or new lines, e.g. “question mark” → ?."
    ),
    "corrections": (
        "use past correction choices and context to improve future suggestions and corrections."
    ),
}

# The exact formatting controls: existing values under readable labels.
CAPITALIZATION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("normal", "Normal (follow casing rules)"),
    ("literal", "Exactly as written"),
)
JOIN_OPTIONS: tuple[tuple[str, str], ...] = (
    ("policy", "Automatic"),
    ("join", "Join without space"),
)
# Only punctuation owns the forced-space value; the other catalogs reject it.
PUNCTUATION_JOIN_OPTIONS: tuple[tuple[str, str], ...] = (
    ("policy", "Automatic"),
    ("preserve", "Preserve"),
    ("join", "Join without space"),
)
BOOST_STEPS: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
_OUTPUT_NAMES = {" ": "Space", "\n": "New line"}
_ACTION_MESSAGES = {
    "disable": "Disabled.", "enable": "Enabled.", "restore": "Default restored.",
}


def boost_label(value: float) -> str:
    """Name a boost; a hand-authored value between the five steps keeps its number."""

    return f"{value:+g}" if value else "0"


def output_label(output: str) -> str:
    """Show whitespace output unambiguously; anything else is shown as itself."""

    return _OUTPUT_NAMES.get(output, output)


@dataclass(frozen=True)
class ManagerData:
    """One consistent read of everything the manager shows."""

    lexicon: LexiconAuthoring
    corrections: tuple[LearnedCorrection, ...]
    corrections_status: PersistenceStatus
    shipped: ReplacementCatalog
    punctuation: PunctuationAuthoring
    scoring: LexiconScoringConfig
    vocabulary_path: str = ""
    replacements_path: str = ""
    effective: EffectiveReplacementCatalog | None = None
    corrections_report: CorrectionsLoadReport = field(
        default_factory=lambda: CorrectionsLoadReport("missing")
    )
    learning_enabled: bool = True
    learned_limit: int = 0

    @property
    def saved_punctuation_digest(self) -> str | None:
        effective = self.punctuation.effective
        return None if effective is None else effective.identity.semantic_digest


def read_manager_data(service: AuthoringService) -> ManagerData:
    lexicon, corrections, status = service.store.authoring_view()
    return ManagerData(
        lexicon=lexicon,
        corrections=corrections,
        corrections_status=status,
        shipped=service.config.replacement_catalog,
        punctuation=service.punctuation.authoring(),
        scoring=service.config.lexicon.scoring,
        vocabulary_path=str(service.store.vocabulary_path),
        replacements_path=str(service.store.replacements_path),
        effective=lexicon.snapshot.effective_replacements(service.config.replacement_catalog),
        corrections_report=service.store.corrections_report(),
        learning_enabled=service.config.lexicon.learning.enabled,
        learned_limit=service.config.lexicon.learning.max_entries,
    )


class ManagerTab(EditorTab[ManagerData]):
    """A Vocabulary Manager tab."""

    name: TabName


class _LexiconTab(ManagerTab):
    store: Literal["vocabulary", "replacements"]

    def categories(self, data: ManagerData) -> tuple[Category, ...]:
        return data.lexicon.categories(self.store)

    def category_action(
        self, kind: str, category_id: str, label: str, move_to: str | None
    ) -> WorkerAction:
        name = self.store

        def run(service: AuthoringService) -> object:
            store = service.store
            if kind == "create":
                created = category_id or service.new_category_id(name, label)
                store.create_category(name, created, label)
                return created
            if kind == "rename":
                store.rename_category(name, category_id, label)
                return category_id
            store.delete_category(name, category_id, move_to=move_to)
            return None

        return run


class VocabularyTab(_LexiconTab):
    name: TabName = "vocabulary"
    store: Literal["vocabulary", "replacements"] = "vocabulary"
    add_label = "Add word"
    save_noun = "word"
    filters = (
        (ALL_FILTER, "All entries"),
        ("auto", "Replaced automatically"),
        ("offer", "Correction only"),
        ("no_phones", "Missing phones"),
    )
    field_words = MappingProxyType({
        "written": ("written",),
        "pronunciations": ("pronunciation", "spelling", "phone"),
        "boost": ("boost",),
        "category": ("category",),
    })

    def rows(self, data: ManagerData) -> tuple[ListRow, ...]:
        layout = data.lexicon.vocabulary_layout
        result: list[ListRow] = []
        for entry in data.lexicon.snapshot.vocabulary:
            missing = any(not value.phones for value in entry.pronunciations)
            tags = {"auto" if entry.auto_replace else "offer"}
            if missing or not entry.pronunciations:
                tags.add("no_phones")
            result.append(
                ListRow(
                    self.ref("user", entry.id),
                    entry.written,
                    layout.category_of(entry.id),
                    "Custom" if entry.auto_replace else "Custom (correction only)",
                    (entry.id, *entry.spellings),
                    frozenset(tags),
                )
            )
        return tuple(result)

    def open(self, data: ManagerData, ref: RecordRef, serial: int) -> Draft | None:
        record = vocabulary_record(data.lexicon, ref.id)
        if record is None:
            return None
        fields = _vocabulary_fields(record)
        return Draft(serial, ref, fields, fields, record)

    def new(self, category: str, serial: int) -> Draft:
        fields = {
            "written": "",
            "category": category,
            "capitalization": "normal",
            "join_left": "policy",
            "join_right": "policy",
            "boost": 0.0,
            "auto_replace": True,
            "pronunciations": (),
        }
        return Draft(serial, None, fields, fields)

    def save(self, draft: Draft) -> WorkerAction:
        base = cast(VocabularyRecord | None, draft.base)
        fields = draft.fields

        def run(service: AuthoringService) -> object:
            entry_id = (
                base.id if base is not None else service.new_vocabulary_id(fields["written"])
            )
            saved = service.save_vocabulary(_vocabulary_record(entry_id, fields), base)
            warning = (
                f"Phones are not available yet: {saved.pronunciation_failure}"
                if saved.pronunciation_failure
                else ""
            )
            return SaveOutcome(self.ref("user", entry_id), warning=warning)

        return run

    def actions(self, data: ManagerData, draft: Draft) -> tuple[RecordAction, ...]:
        confirm = ""
        if draft.ref is not None:
            linked = [value for value in data.corrections if value.vocabulary_id == draft.ref.id]
            confirm = f"Delete {draft.initial['written']!r}?"
            if linked:
                # The cascade is stated before it happens, entry by entry.
                listed = "\n".join(f"  {value.heard} → {value.replacement}" for value in linked)
                confirm += (
                    f"\n\nThis also deletes {len(linked)} learned correction(s) linked to it:"
                    f"\n{listed}"
                )
        return user_actions(draft, confirm)

    def run(self, action: str, data: ManagerData, draft: Draft) -> WorkerAction:
        base = cast(VocabularyRecord, draft.base)
        if action != "delete":
            return super().run(action, data, draft)

        def run(service: AuthoringService) -> object:
            removed = service.delete_vocabulary(base)
            extra = f" {len(removed)} linked correction(s) deleted too." if removed else ""
            return SaveOutcome(None, f"Deleted {base.entry.written!r}.{extra}")

        return run

    def title(self, draft: Draft) -> str:
        return draft.fields["written"] or "New vocabulary entry"

    def test(self, draft: Draft | None, text: str) -> WorkerAction:
        fields = None if draft is None or not draft.dirty else draft.fields
        entry_id = "v_draft" if draft is None or draft.ref is None else draft.ref.id

        def run(service: AuthoringService) -> object:
            entry = None if fields is None else _vocabulary_record(entry_id, fields).entry
            return match_preview_lines(service.preview_match(text, entry))

        return run

    def regenerate(self, target: Pronunciation) -> WorkerAction:
        """Regenerate one row's phones in the draft; nothing is saved."""

        if not target.is_spelling_backed:
            raise ValueError("Manual phones are authored; they are never regenerated.")
        return lambda service: service.pronounce_row(target)


def _vocabulary_fields(record: VocabularyRecord) -> dict[str, Any]:
    entry = record.entry
    return {
        "written": entry.written,
        "category": record.category,
        "capitalization": entry.capitalization,
        "join_left": entry.join_left,
        "join_right": entry.join_right,
        "boost": entry.boost,
        "auto_replace": entry.auto_replace,
        "pronunciations": entry.pronunciations,
    }


def _vocabulary_record(entry_id: str, fields: Mapping[str, Any]) -> VocabularyRecord:
    """Build the entry a draft describes; invalid fields raise with their reason."""

    entry = VocabularyEntry(
        id=entry_id,
        written=fields["written"],
        capitalization=fields["capitalization"],
        join_left=fields["join_left"],
        join_right=fields["join_right"],
        boost=fields["boost"],
        auto_replace=fields["auto_replace"],
        pronunciations=fields["pronunciations"],
    )
    return VocabularyRecord(ensure_automatic_pronunciation(entry), fields["category"])


def _shown_pronunciations(fields: Mapping[str, Any]) -> tuple[Pronunciation, ...]:
    """The table's rows: the automatic one follows the written form as it is typed."""

    written = fields["written"].strip()
    rows: tuple[Pronunciation, ...] = fields["pronunciations"]
    auto = next((value for value in rows if value.source == "auto"), None)
    if auto is not None and auto.spelling == written:
        return rows
    others = tuple(value for value in rows if value.source != "auto")
    if not written:
        return others
    try:
        return (Pronunciation("auto", written), *others)
    except ValueError:
        # Not a valid spelling yet; Save names the problem.
        return others


shown_pronunciations = _shown_pronunciations


class ReplacementsTab(_LexiconTab):
    name: TabName = "replacements"
    store: Literal["vocabulary", "replacements"] = "replacements"
    add_label = "Add literal"
    save_noun = "literal"
    filters = (
        (ALL_FILTER, "All literals"),
        ("user", "My literals"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
        ("overlap", "Overlapping forms"),
    )
    field_words = MappingProxyType({
        "written": ("written",),
        "forms": ("form",),
        "category": ("category",),
    })

    def rows(self, data: ManagerData) -> tuple[ListRow, ...]:
        shadowed = () if data.effective is None else data.effective.shadowed
        by_shipped: dict[str, int] = {}
        owners: set[str] = set()
        for value in shadowed:
            by_shipped[value.shipped_entry_id] = by_shipped.get(value.shipped_entry_id, 0) + 1
            owners.add(value.user_entry_id)
        result: list[ListRow] = []
        for record in builtin_replacement_records(data.lexicon, data.shipped):
            entry, taken = record.current.entry, by_shipped.get(record.id, 0)
            state = BuiltinState(record.customized, record.disabled)
            result.append(
                ListRow(
                    self.ref("shipped", entry.id),
                    entry.written,
                    record.current.category,
                    state.label(
                        "Built-in", f"{taken} of {len(entry.forms)} overridden" if taken else ""
                    ),
                    (entry.id, *entry.forms),
                    state.tags | {"overlap"} if taken else state.tags,
                )
            )
        result.extend(
            ListRow(
                self.ref("user", entry.id),
                entry.written,
                data.lexicon.replacement_layout.category_of(entry.id),
                "Custom (overrides built-in)" if entry.id in owners else "Custom",
                (entry.id, *entry.forms),
                frozenset({"user"} | ({"overlap"} if entry.id in owners else set())),
            )
            for entry in data.lexicon.snapshot.replacements
        )
        return tuple(result)

    def open(self, data: ManagerData, ref: RecordRef, serial: int) -> Draft | None:
        if ref.layer == "shipped":
            record = builtin_replacement_record(data.lexicon, data.shipped, ref.id)
            if record is None:
                return None
            fields = _replacement_fields(record.current)
            return Draft(serial, ref, fields, fields, record.current)
        user = replacement_record(data.lexicon, ref.id)
        if user is None:
            return None
        fields = _replacement_fields(user)
        return Draft(serial, ref, fields, fields, user)

    def new(self, category: str, serial: int) -> Draft:
        fields = {
            "forms": (),
            "written": "",
            "category": category,
            "capitalization": "normal",
            "join_left": "policy",
            "join_right": "policy",
        }
        return Draft(serial, None, fields, fields)

    def prefilled(self, record: ReplacementRecord, serial: int) -> Draft:
        fields = _replacement_fields(record)
        return Draft(serial, None, fields, fields, prefilled=True)

    def save(self, draft: Draft) -> WorkerAction:
        base = cast(ReplacementRecord | None, draft.base)
        fields, ref = draft.fields, draft.ref

        def run(service: AuthoringService) -> object:
            if base is not None and _is_builtin(ref):
                service.save_builtin_replacement(_replacement_record(base.id, fields), base)
                return SaveOutcome(ref)
            entry_id = (
                base.id if base is not None else service.new_replacement_id(fields["written"])
            )
            service.save_replacement(_replacement_record(entry_id, fields), base)
            return SaveOutcome(self.ref("user", entry_id))

        return run

    def promote(self, draft: Draft, key: str) -> WorkerAction:
        """Save a reviewed promotion, then disable the learned source."""

        fields = draft.fields

        def run(service: AuthoringService) -> object:
            entry_id = service.new_replacement_id(fields["written"])
            result = service.promote_correction(key, _replacement_record(entry_id, fields))
            return _promotion_outcome(self.ref("user", entry_id), key, result.disabled, result.error)

        return run

    def retry_disable(self, ref: RecordRef, key: str) -> WorkerAction:
        def run(service: AuthoringService) -> object:
            record = replacement_record(service.store.authoring(), ref.id)
            if record is None:
                raise KeyError(f"unknown user replacement: {ref.id!r}")
            result = service.disable_promoted(key, record)
            return _promotion_outcome(ref, key, result.disabled, result.error)

        return run

    def actions(self, data: ManagerData, draft: Draft) -> tuple[RecordAction, ...]:
        builtin = self._builtin(data, draft)
        if builtin is not None:
            return builtin_actions(
                builtin.default.entry.written,
                BuiltinState(builtin.customized, builtin.disabled),
            )
        restored = self._shadowed_by(data, draft)
        confirm = f"Delete {draft.initial['written']!r}?" + (
            "\n\nThese built-in forms become active again: " + ", ".join(restored)
            if restored
            else ""
        )
        return user_actions(draft, confirm)

    def run(self, action: str, data: ManagerData, draft: Draft) -> WorkerAction:
        base, ref = cast(ReplacementRecord, draft.base), draft.ref
        if ref is not None and _is_builtin(ref) and action in {"disable", "enable", "restore"}:

            def change(service: AuthoringService) -> object:
                if action == "restore":
                    service.store.restore_builtin_replacement(ref.id)
                else:
                    service.store.set_builtin_replacement_disabled(ref.id, action == "disable")
                return SaveOutcome(ref, _ACTION_MESSAGES[action])

            return change
        if action != "delete":
            return super().run(action, data, draft)

        def run(service: AuthoringService) -> object:
            service.delete_replacement(base)
            return SaveOutcome(None, f"Deleted {base.entry.written!r}.")

        return run

    def _builtin(self, data: ManagerData, draft: Draft) -> BuiltinReplacementRecord | None:
        if draft.ref is None or not _is_builtin(draft.ref):
            return None
        return builtin_replacement_record(data.lexicon, data.shipped, draft.ref.id)

    def _shadowed_by(self, data: ManagerData, draft: Draft) -> tuple[str, ...]:
        if draft.ref is None or draft.ref.layer != "user" or data.effective is None:
            return ()
        return tuple(
            value.form for value in data.effective.shadowed if value.user_entry_id == draft.ref.id
        )

    def title(self, draft: Draft) -> str:
        return draft.fields["written"] or "New literal replacement"

    def notes(self, data: ManagerData, draft: Draft) -> tuple[str, ...]:
        builtin = self._builtin(data, draft)
        if builtin is not None:
            return self._builtin_notes(data, builtin)
        # What a form would override is the built-in layer as it is now: a form
        # the user removed from a built-in entry, or disabled, is not in the way.
        # Shown while typing, so the effect of a form is known before Save.
        current = data.shipped.entries if data.effective is None else data.effective.shipped
        written = {entry.id: entry.written for entry in current}
        owners = {
            tokens: (form, entry.id)
            for entry in current
            for form, tokens in zip(entry.forms, entry.normalized_forms, strict=True)
        }
        affected = [
            owners[key]
            for form in draft.fields["forms"]
            if (key := tuple(token.casefold() for token in form.split())) in owners
        ]
        if not affected:
            return ()
        lines = [
            f"Overrides {form!r} of the built-in {written[owner]!r}." for form, owner in affected
        ]
        for owner in dict.fromkeys(owner for _, owner in affected):
            taken_forms = {form for form, name in affected if name == owner}
            left = [
                form
                for entry in current
                if entry.id == owner
                for form in entry.forms
                if form not in taken_forms
            ]
            if left:
                lines.append(
                    f"The built-in {written[owner]!r} keeps: "
                    + ", ".join(repr(form) for form in left) + "."
                )
        return tuple(lines)

    def _builtin_notes(
        self, data: ManagerData, builtin: BuiltinReplacementRecord
    ) -> tuple[str, ...]:
        lines: list[str] = []
        if builtin.disabled:
            lines.append("Disabled: none of its forms are replaced. Enable it to use it again.")
        default, current = builtin.default.entry, builtin.current.entry
        if current != default:
            lines.append(f"Built-in default: {', '.join(default.forms)} → {default.written}")
        taken = [
            value
            for value in (() if data.effective is None else data.effective.shadowed)
            if value.shipped_entry_id == builtin.id
        ]
        for value in taken:
            own = data.lexicon.replacement(value.user_entry_id)
            name = value.user_entry_id if own is None else own.written
            lines.append(f"{value.form!r} is overridden by my literal {name!r}.")
        if taken:
            forms = {value.form for value in taken}
            active = [repr(form) for form in current.forms if form not in forms]
            lines.append("Still active: " + (", ".join(active) or "none."))
        return tuple(lines)

    def test(self, draft: Draft | None, text: str) -> WorkerAction:
        fields = None if draft is None or not draft.dirty else draft.fields
        entry_id = "ur_draft" if draft is None or draft.ref is None else draft.ref.id
        builtin = draft is not None and _is_builtin(draft.ref)

        def run(service: AuthoringService) -> object:
            entry = None if fields is None else _replacement_record(entry_id, fields).entry
            return render_preview_lines(
                service.preview_replacement(text, entry, builtin=builtin)
            )

        return run


def _is_builtin(ref: RecordRef | None) -> bool:
    return ref is not None and ref.layer == "shipped"


def _promotion_outcome(ref: RecordRef, key: str, disabled: bool, error: str) -> SaveOutcome:
    if disabled:
        return SaveOutcome(ref, "Promoted: saved the replacement and disabled the correction.")
    return SaveOutcome(
        ref,
        "Saved the replacement.",
        warning=f"The learned correction is NOT disabled: {error}",
        retry_disable=key,
    )


def _replacement_fields(record: ReplacementRecord) -> dict[str, Any]:
    entry = record.entry
    return {
        "forms": entry.forms,
        "written": entry.written,
        "category": record.category,
        "capitalization": entry.capitalization,
        "join_left": entry.join_left,
        "join_right": entry.join_right,
    }


def _replacement_record(entry_id: str, fields: Mapping[str, Any]) -> ReplacementRecord:
    return ReplacementRecord(
        UserReplacementEntry(
            id=entry_id,
            forms=tuple(fields["forms"]),
            written=fields["written"],
            capitalization=fields["capitalization"],
            join_left=fields["join_left"],
            join_right=fields["join_right"],
        ),
        fields["category"],
    )


class PunctuationTab(ManagerTab):
    name: TabName = "punctuation"
    add_label = "Add punctuation"
    save_noun = "punctuation"
    filters = (
        (ALL_FILTER, "All entries"),
        ("user", "My entries"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
    )
    field_words = MappingProxyType({
        "spoken": ("spoken form",),
        "output": ("output",),
        "category": ("category",),
    })

    def categories(self, data: ManagerData) -> tuple[Category, ...]:
        return data.punctuation.categories

    def rows(self, data: ManagerData) -> tuple[ListRow, ...]:
        return tuple(
            ListRow(
                self.ref("user" if value.status == "user" else "base", value.id),
                f"{value.id.replace('_', ' ')}  {output_label(value.entry.output)}",
                value.category,
                "Custom"
                if value.status == "user"
                else _punctuation_state(value).label("Built-in"),
                (value.id, output_label(value.entry.output), *value.entry.spoken_patterns),
                frozenset({"user"})
                if value.status == "user"
                else _punctuation_state(value).tags,
            )
            for value in data.punctuation.records
        )

    def open(self, data: ManagerData, ref: RecordRef, serial: int) -> Draft | None:
        record = data.punctuation.record(ref.id)
        if record is None:
            return None
        declaration = punctuation_declaration(record)
        fields = _punctuation_fields(declaration)
        return Draft(serial, ref, fields, fields, declaration)

    def new(self, category: str, serial: int) -> Draft:
        fields = {
            "spoken": (),
            "output": "",
            "category": category,
            "join_left": "policy",
            "join_right": "policy",
        }
        return Draft(serial, None, fields, fields)

    def save(self, draft: Draft) -> WorkerAction:
        base = cast(PunctuationDeclaration | None, draft.base)
        fields, ref = draft.fields, draft.ref

        def run(service: AuthoringService) -> object:
            spoken = fields["spoken"]
            entry_id = (
                base.id
                if base is not None
                else service.new_punctuation_id(spoken[0] if spoken else "entry")
            )
            service.save_punctuation(_punctuation_declaration(entry_id, fields), base)
            return SaveOutcome(ref or self.ref("user", entry_id))

        return run

    def actions(self, data: ManagerData, draft: Draft) -> tuple[RecordAction, ...]:
        record = None if draft.ref is None else data.punctuation.record(draft.ref.id)
        if draft.ref is None or record is None or record.status == "user":
            return user_actions(draft, f"Delete {self.title(draft)!r}?")
        return builtin_actions(self.title(draft), _punctuation_state(record))

    def run(self, action: str, data: ManagerData, draft: Draft) -> WorkerAction:
        ref = draft.ref
        if ref is None or action not in {"delete", "disable", "enable", "restore"}:
            return super().run(action, data, draft)

        def run(service: AuthoringService) -> object:
            if action == "delete":
                service.delete_punctuation(cast(PunctuationDeclaration, draft.base))
                return SaveOutcome(None, f"Deleted {ref.id!r}.")
            if action == "disable":
                service.punctuation.suppress(ref.id)
            elif action == "enable":
                service.punctuation.enable(ref.id)
            else:
                service.punctuation.restore(ref.id)
            return SaveOutcome(ref, _ACTION_MESSAGES[action])

        return run

    def title(self, draft: Draft) -> str:
        if draft.ref is None:
            return "New punctuation"
        return draft.ref.id.replace("_", " ")

    def notes(self, data: ManagerData, draft: Draft) -> tuple[str, ...]:
        output = draft.fields["output"]
        lines: list[str] = []
        if output == "\n":
            lines.append(
                "New line is delivered as the Enter key, so it does whatever Enter does in "
                "the target: it sends in a chat and runs a command in a terminal. The next "
                "word is not capitalized."
            )
        if output == ".":
            lines.append(
                "Period and Dot both type “.”. Period joins only to the word before it; "
                "Dot joins to both sides, for names such as example.com."
            )
        record = None if draft.ref is None else data.punctuation.record(draft.ref.id)
        if record is not None and record.status == "suppressed":
            lines.append("Disabled: its spoken forms are typed as words. Enable it to use it again.")
        if (
            record is not None
            and record.override is not None
            and record.base is not None
            and record.override != record.base
        ):
            base = record.base
            lines.append(
                f"Built-in default: {', '.join(base.spoken_patterns)} → "
                f"{output_label(base.output)} ({base.join_left}/{base.join_right})"
            )
        return tuple(lines)

    def test(self, draft: Draft | None, text: str) -> WorkerAction:
        fields = None if draft is None or not draft.dirty else draft.fields
        ref = None if draft is None else draft.ref

        def run(service: AuthoringService) -> object:
            declaration = None
            if fields is not None:
                entry_id = "draft_entry" if ref is None else ref.id
                declaration = _punctuation_declaration(entry_id, fields)
            return render_preview_lines(service.preview_punctuation(text, declaration))

        return run

    def category_action(
        self, kind: str, category_id: str, label: str, move_to: str | None
    ) -> WorkerAction:
        def run(service: AuthoringService) -> object:
            store = service.punctuation
            if kind == "create":
                created = category_id or service.new_punctuation_category_id(label)
                store.create_category(created, label)
                return created
            if kind == "rename":
                store.rename_category(category_id, label)
                return category_id
            store.delete_category(category_id, move_to=move_to)
            return None

        return run


def _punctuation_state(record: PunctuationRecord) -> BuiltinState:
    # A disabled entry may be customized too; the record's one status names only
    # the first, and Restore default must still be offered.
    return BuiltinState(record.override is not None, record.status == "suppressed")


def _punctuation_fields(declaration: PunctuationDeclaration) -> dict[str, Any]:
    entry = declaration.entry
    return {
        "spoken": entry.spoken_patterns,
        "output": entry.output,
        "category": declaration.category,
        "join_left": entry.join_left,
        "join_right": entry.join_right,
    }


def _punctuation_declaration(
    entry_id: str, fields: Mapping[str, Any]
) -> PunctuationDeclaration:
    return PunctuationDeclaration(
        SpokenPunctuationEntry(
            id=entry_id,
            spoken_patterns=tuple(fields["spoken"]),
            output=fields["output"],
            join_left=fields["join_left"],
            join_right=fields["join_right"],
        ),
        fields["category"],
    )


class CorrectionsTab(ManagerTab):
    name: TabName = "corrections"
    can_add = False
    has_categories = False
    can_test = False
    save_noun = "correction"
    filters = (
        (ALL_FILTER, "All corrections"),
        ("active", "Enabled"),
        ("disabled", "Disabled"),
        ("boosted", "Boosted"),
        ("unavailable", "Word missing"),
    )
    field_words = MappingProxyType({"boost": ("boost",), "disabled": ("disabled",)})

    def categories(self, data: ManagerData) -> tuple[Category, ...]:
        """The derived groups in use: standalone kinds, then linked vocabulary categories."""

        used = {learned_category(value, data.lexicon).id for value in data.corrections}
        # Each standalone kind is named here, or its group would be missing
        # from the category list.
        groups = [LEARNED_HOMOPHONES, LEARNED_VARIANTS, LEARNED_SOUND_ALIKES]
        groups.extend(
            vocabulary_learned_category(data.lexicon.vocabulary_layout, value.id)
            for value in data.lexicon.categories("vocabulary")
        )
        groups.append(LEARNED_UNAVAILABLE)
        # Ids carry a prefix a stored category id cannot have, so a vocabulary
        # category can never be mistaken for a standalone group.
        return tuple(
            derived_category(value.id, value.label) for value in groups if value.id in used
        )

    def rows(self, data: ManagerData) -> tuple[ListRow, ...]:
        result: list[ListRow] = []
        for value in data.corrections:
            group = learned_category(value, data.lexicon)
            tags = {"disabled" if value.override_disabled else "active"}
            if value.override_boost:
                tags.add("boosted")
            if group is LEARNED_UNAVAILABLE:
                tags.add("unavailable")
            result.append(
                ListRow(
                    self.ref("learned", value.key),
                    f"{value.heard} → {_learned_target(value, data.lexicon)}",
                    derived_category(group.id, group.label).id,
                    "Learned (disabled)" if value.override_disabled else "Learned",
                    (value.key, value.heard, value.replacement, value.vocabulary_id or ""),
                    frozenset(tags),
                )
            )
        return tuple(result)

    def open(self, data: ManagerData, ref: RecordRef, serial: int) -> Draft | None:
        entry = next((value for value in data.corrections if value.key == ref.id), None)
        if entry is None:
            return None
        fields = {"boost": entry.override_boost, "disabled": entry.override_disabled}
        return Draft(serial, ref, fields, fields, entry)

    def save(self, draft: Draft) -> WorkerAction:
        entry = cast(LearnedCorrection, draft.base)
        ref = draft.ref
        # Only what the user changed is written; counts and context keep moving.
        boost = draft.fields["boost"] if draft.fields["boost"] != draft.initial["boost"] else None
        disabled = (
            draft.fields["disabled"]
            if draft.fields["disabled"] != draft.initial["disabled"]
            else None
        )

        def run(service: AuthoringService) -> object:
            result = service.set_correction_controls(entry.key, boost=boost, disabled=disabled)
            if not result.persisted:
                return SaveOutcome(
                    ref,
                    "Changed in memory.",
                    warning=(
                        f"{result.status.path} is not saved yet: "
                        f"{result.status.last_error or 'the save is still pending'}"
                    ),
                )
            return SaveOutcome(ref)

        return run

    def actions(self, data: ManagerData, draft: Draft) -> tuple[RecordAction, ...]:
        entry = cast(LearnedCorrection, draft.base)
        return (
            RecordAction("promote", "Promote to literal replacement"),
            RecordAction("sounds_like", "Add as sounds like"),
            RecordAction(
                "reset_history",
                "Reset history",
                confirm=(
                    f"Delete the learned history of {entry.heard!r} → {entry.replacement!r}?\n\n"
                    "It can be learned again. To stop suggesting it but keep its history, "
                    "use Disabled instead."
                ),
            ),
        )

    def run(self, action: str, data: ManagerData, draft: Draft) -> WorkerAction:
        entry = cast(LearnedCorrection, draft.base)
        if action == "promote":
            return lambda service: service.promotion_draft(entry.key)
        if action != "reset_history":
            return super().run(action, data, draft)

        def run(service: AuthoringService) -> object:
            result = service.delete_correction(entry.key)
            warning = "" if result.persisted else (
                f"{result.status.path} is not saved yet: "
                f"{result.status.last_error or 'the save is still pending'}"
            )
            return SaveOutcome(None, "History reset.", warning=warning)

        return run

    def title(self, draft: Draft) -> str:
        entry = cast(LearnedCorrection, draft.base)
        return f"{entry.heard} → {entry.replacement}"

    def subtitle(self, data: ManagerData, draft: Draft) -> str:
        entry = cast(LearnedCorrection, draft.base)
        return learned_category(entry, data.lexicon).label

    def notes(self, data: ManagerData, draft: Draft) -> tuple[str, ...]:
        entry = cast(LearnedCorrection, draft.base)
        lines: list[str] = []
        linked = (
            None
            if entry.vocabulary_id is None
            else data.lexicon.snapshot.vocabulary_entry(entry.vocabulary_id)
        )
        if linked is not None:
            lines.append(
                f"Linked to vocabulary {linked.written!r} ({linked.id}): "
                f"{linked.capitalization}, {linked.join_left}/{linked.join_right}. "
                "Its formatting is edited there."
            )
        elif entry.vocabulary_id is not None:
            lines.append(
                f"Its vocabulary entry {entry.vocabulary_id} is unavailable, so it is withheld."
            )
        return tuple(lines)

    def history(self, data: ManagerData, draft: Draft) -> CorrectionHistory:
        base = cast(LearnedCorrection, draft.base)
        # Keep a dirty draft's original controls intact, but show the latest read-only history.
        entry = next((value for value in data.corrections if value.key == base.key), base)
        counts, scoring = entry.counts, data.scoring
        return CorrectionHistory(
            dialog_counts=(
                ("Offered", counts.offered), ("Selected", counts.selected),
                ("Rejected", counts.rejected), ("Dismissed", counts.dismissed),
                ("Reverted", counts.reverted),
            ),
            applied_automatically=counts.auto_applied,
            context=_correction_context(entry, scoring),
            context_help=(
                "Positive strength favors this correction; negative strength opposes it. "
                f"Scoring needs at least {scoring.context_min_support} combined selected "
                "and rejected observations. Yes means eligible if the correction is considered "
                f"and the word is present; only the strongest {scoring.context_top_words} "
                f"supporting and {scoring.context_top_words} opposing words per enabled bucket count.\n"
                "Near: nearby words in the utterance. Sentence: the rest of the utterance "
                "and same sentence. Far: earlier captured sentences."
            ),
        )


def _correction_context(
    entry: LearnedCorrection, scoring: LexiconScoringConfig,
) -> tuple[tuple[str, ...], ...]:
    """Rank by signed strength and explain eligibility, not actual contribution."""

    scored: list[tuple[float, tuple[str, ...]]] = []
    weights = {
        "near": scoring.context_weight_near,
        "sentence": scoring.context_weight_sentence,
        "far": scoring.context_weight_far,
    }
    for bucket in CONTEXT_BUCKET_NAMES:
        for word, (chosen, refused) in entry.table(bucket).items():
            llr = context_word_llr(
                chosen,
                refused,
                selected_events=entry.counts.selected,
                rejected_events=entry.counts.rejected,
                smoothing=scoring.context_smoothing,
            )
            # The current context and per-bucket cap determine which eligible words count.
            if chosen + refused < scoring.context_min_support:
                support = f"No — needs {scoring.context_min_support} events"
            elif not scoring.context_clip:
                support = "No — context disabled"
            elif not weights[bucket]:
                support = "No — bucket disabled"
            elif llr == 0:
                support = "No — neutral strength"
            else:
                support = "Yes — enough data"
            scored.append(
                (llr, (word, bucket, str(chosen), str(refused), f"{llr:+.2f}", support))
            )
    scored.sort(key=lambda value: (-value[0], value[1]))
    return tuple(row for _, row in scored)


def _learned_target(value: LearnedCorrection, lexicon: LexiconAuthoring) -> str:
    linked = (
        None if value.vocabulary_id is None else lexicon.snapshot.vocabulary_entry(value.vocabulary_id)
    )
    return value.replacement if linked is None else linked.written


def match_preview_lines(preview: MatchPreview) -> tuple[str, ...]:
    """One matcher run, as the rows the Test field shows."""

    lines: list[str] = []
    if preview.phones_unavailable:
        lines.append(
            f"Phones unavailable: {preview.phones_unavailable}. Exact spellings still match."
        )
    if not preview.rows:
        lines.append("No match.")
    for row in preview.rows:
        marker = "▶ " if row.is_draft else "  "
        lines.append(
            f"{marker}[{row.start}:{row.end}] {row.heard!r} → {row.written!r}"
            f"{' (already written that way)' if row.no_op else ''}: {row.disposition}"
        )
        lines.append(
            f"    similarity {row.similarity:.3f} · score {row.score:.3f} "
            f"(apply at {preview.apply_threshold:.2f}, offer at {preview.offer_threshold:.2f}) "
            f"· {row.matched} · {row.entry_id}"
        )
        lines.append(
            f"    heard {' '.join(row.heard_phones) or '(exact spelling)'} · "
            f"entry {' '.join(row.entry_phones) or '(none)'}"
        )
    if not preview.auto_replace:
        lines.append("Automatic replacement is turned off in the configuration.")
    return tuple(lines)


def render_preview_lines(preview: RenderPreview) -> tuple[str, ...]:
    if preview.rendered is None:
        return (f"Not rendered: {preview.failure}",)
    visible = preview.rendered.replace("\n", "⏎\n")
    return (
        f"Types: {visible}",
        "As the first words of an empty document.",
        *(f"  {value}" for value in preview.replacements),
    )


def build_tabs() -> dict[str, ManagerTab]:
    return {
        "vocabulary": VocabularyTab(),
        "replacements": ReplacementsTab(),
        "punctuation": PunctuationTab(),
        "corrections": CorrectionsTab(),
    }


DEFAULT_CATEGORY = GENERAL_CATEGORY_ID

__all__ = [
    "BOOST_STEPS",
    "CAPITALIZATION_OPTIONS",
    "DEFAULT_CATEGORY",
    "JOIN_OPTIONS",
    "PUNCTUATION_JOIN_OPTIONS",
    "TAB_DESCRIPTIONS",
    "TAB_LABELS",
    "TAB_NAMES",
    "CorrectionsTab",
    "ManagerData",
    "ManagerTab",
    "PunctuationTab",
    "ReplacementsTab",
    "SaveOutcome",
    "TabName",
    "VocabularyTab",
    "WorkerAction",
    "boost_label",
    "build_tabs",
    "match_preview_lines",
    "output_label",
    "read_manager_data",
    "render_preview_lines",
    "shown_pronunciations",
]
