# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Literal, cast, get_args

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from voice_muffin.commands.chords import canonical_key_name, parse_chord, parse_key_sequence
from voice_muffin.commands.conditions import registered_condition_keys
from voice_muffin.commands.model import (
    MAX_MOUSE_WHEEL_NOTCHES,
    ActionStep,
    ActivateWindowStep,
    Chord,
    CommandComposition,
    CommandSpec,
    ConditionKey,
    ContextCondition,
    CorrectLastDictationStep,
    DeleteLastDictationStep,
    EmitTokenKind,
    EmitTokenStep,
    GridModeRequest,
    IdentifierCase,
    IdentifierStyle,
    InsertCharactersStep,
    InsertDictationStep,
    InsertIdentifierStep,
    KeysStep,
    KeyStep,
    LastDictationTransform,
    ListensWhen,
    MicState,
    ModifierName,
    ModifierStep,
    MouseAction,
    MouseButton,
    MouseStep,
    MouseWheelDirection,
    MouseWheelPointerTarget,
    MouseWheelStep,
    MoveCaretToTextStep,
    PauseStep,
    RememberApplicationStep,
    ReservedStep,
    ReservedVerb,
    RiskLevel,
    SelectLastDictationStep,
    SelectTextRangeStep,
    SequencePolicy,
    SetGridModeStep,
    SetMicStateStep,
    SetShowModeStep,
    SetWindowStateStep,
    SlotSpec,
    SlotType,
    SnippetStep,
    TextStep,
    TransformLastDictationStep,
    WindowStateAction,
)
from voice_muffin.commands.pattern import (
    CompiledPattern,
    PatternValidationError,
    compile_pattern,
    leading_words,
    slot_occurs_in_every_alternative,
)
from voice_muffin.commands.reserved import (
    RESERVED_SPELL_COMMAND_IDS,
    RESERVED_SPELL_PREFIXES,
    enabled_reserved_spell_ids,
)
from voice_muffin.context.model import ShowMode
from voice_muffin.core.categories import Category, load_strict_yaml
from voice_muffin.directives.catalog import (
    DirectiveCatalog,
    DirectiveCatalogIdentity,
    load_default_directive_catalog,
)
from voice_muffin.directives.matcher import directive_command_collisions

DiagnosticSeverity = Literal["error", "warning"]

DEFAULT_COMMAND_PACKS_PATH = Path("config/commands")
DEFAULT_TEXT_COMMAND_PACK_PATH = DEFAULT_COMMAND_PACKS_PATH / "core.text.yaml"
_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_EXACT_PLACEHOLDER_RE = re.compile(r"^\{([^{}]+)\}$")
_MANIFEST_FILENAME = "port_manifest.yaml"

_ACTIVE_VERBS = frozenset(
    {
        "key",
        "keys",
        "text",
        "snippet",
        "pause",
        "mouse",
        "wheel",
        "modifier",
        "insert_dictation",
        "insert_characters",
        "insert_identifier",
        "emit_token",
        "set_mic_state",
        "set_show_mode",
        "set_grid_mode",
        "activate_window",
        "remember_application",
        "set_window_state",
        "select_text_range",
        "move_caret_to_text",
        "select_last_dictation",
        "correct_last_dictation",
        "transform_last_dictation",
        "delete_last_dictation",
    }
)
_RESERVED_VERBS: frozenset[str] = frozenset()
_KNOWN_ACTION_VERBS = _ACTIVE_VERBS | _RESERVED_VERBS

_RESERVED_VERB_REASONS: Mapping[str, str] = {}
_CONTEXTUAL_SLOT_TYPES = frozenset({"open_window", "document_text"})


@dataclass(frozen=True)
class PackDiagnostic:
    file: Path
    command_id: str | None
    severity: DiagnosticSeverity
    message: str
    # Where inside the declaration, for an editor to highlight: `spoken[0]`,
    # `slots.n.max`, `do[1]`, `variants[0].when`; None for the whole entry.
    field: str | None = None
    # A stable kind (`pattern`, `duplicate_pattern`, ...) independent of wording.
    code: str = ""
    # Every declared id involved, both sides of a duplicate included.
    ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.ids and self.command_id is not None:
            object.__setattr__(self, "ids", (self.command_id,))


DeclarationKind = Literal["command", "formatter"]


@dataclass(frozen=True)
class CommandDeclaration:
    """One authored command or formatter before compilation, as its schema object.

    Compilation always works from these, whether they came from a built-in pack
    or from the user's document, so both obey exactly the same rules.
    """

    id: str
    kind: DeclarationKind
    definition: CommandSchema | FormatterSchema
    source: Path
    category: str
    # The pack's defaults merged under the command's own slots; formatters and
    # user documents have none.
    slot_defaults: Mapping[str, SlotSchema] = field(default_factory=dict)


@dataclass(frozen=True)
class PackFile:
    """One pack read from disk: its category and declarations, or why it failed."""

    path: Path
    category: Category | None
    declarations: tuple[CommandDeclaration, ...]
    diagnostics: tuple[PackDiagnostic, ...]


@dataclass(frozen=True)
class PackTree:
    """Every pack under one directory, in path order, with tree-wide diagnostics."""

    root: Path
    files: tuple[PackFile, ...]
    diagnostics: tuple[PackDiagnostic, ...]

    @property
    def declarations(self) -> tuple[CommandDeclaration, ...]:
        return tuple(value for pack in self.files for value in pack.declarations)

    @property
    def categories(self) -> tuple[Category, ...]:
        return tuple(pack.category for pack in self.files if pack.category is not None)


@dataclass(frozen=True)
class CompiledDeclarations:
    """Specs of every declaration that compiled, beside every diagnostic.

    Unlike `PackLoadResult`, failing declarations only drop their own specs, so
    an editor sees all problems at once instead of the first file's.
    """

    specs: tuple[CommandSpec, ...]
    diagnostics: tuple[PackDiagnostic, ...]
    # The declared id behind each spec, variants included.
    declared_ids: Mapping[str, str] = field(default_factory=dict)

    @property
    def has_errors(self) -> bool:
        return _has_errors(self.diagnostics)


@dataclass(frozen=True)
class PackLoadResult:
    specs: tuple[CommandSpec, ...]
    diagnostics: tuple[PackDiagnostic, ...]
    directive_catalog_identity: DirectiveCatalogIdentity | None = None

    @property
    def has_errors(self) -> bool:
        return any(diagnostic.severity == "error" for diagnostic in self.diagnostics)


@dataclass(frozen=True)
class _LoadedSpec:
    file: Path
    spec: CommandSpec
    declared_id: str


class _PackValidationError(ValueError):
    pass


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SlotSchema(_StrictModel):
    type: Literal[
        "integer",
        "choice",
        "dictation",
        "key_chord",
        "open_window",
        "document_text",
        "character_sequence",
    ]
    min: int | None = None
    max: int | None = None
    max_items: int | None = None
    default: Any | None = None
    choices: dict[str, Any] | None = None
    homophone_repair: StrictBool | None = None
    allowed_keys: list[StrictStr] | None = None
    allowed_modifiers: list[ModifierName] | None = None
    require_modifier: StrictBool | None = None

    @model_validator(mode="after")
    def _validate_slot_shape(self) -> SlotSchema:
        if self.type == "choice":
            if not self.choices:
                raise ValueError("choice slots require a non-empty choices mapping")
        elif self.choices is not None:
            raise ValueError("choices are only valid for choice slots")

        if self.type != "integer" and self.homophone_repair is not None:
            raise ValueError("homophone_repair is only valid for integer slots")
        self._validate_key_chord_constraints()
        if self.type == "character_sequence":
            if (
                self.max_items is None
                or isinstance(self.max_items, bool)
                or not 1 <= self.max_items <= 64
            ):
                raise ValueError("character_sequence slots require max_items between 1 and 64")
            if any(value is not None for value in (self.min, self.max, self.default)):
                raise ValueError("character_sequence slots do not accept min, max, or default")
        elif self.max_items is not None:
            raise ValueError("max_items is only valid for character_sequence slots")

        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("slot min cannot be greater than max")
        if isinstance(self.default, int):
            if self.min is not None and self.default < self.min:
                raise ValueError("slot default cannot be less than min")
            if self.max is not None and self.default > self.max:
                raise ValueError("slot default cannot be greater than max")
        return self

    def _validate_key_chord_constraints(self) -> None:
        declared = sorted(
            name
            for name, value in (
                ("allowed_keys", self.allowed_keys),
                ("allowed_modifiers", self.allowed_modifiers),
                ("require_modifier", self.require_modifier),
            )
            if value is not None
        )
        if self.type != "key_chord":
            if declared:
                raise ValueError(
                    f"{', '.join(declared)} is only valid for key_chord slots"
                )
            return

        if self.allowed_modifiers is not None:
            if not self.allowed_modifiers:
                raise ValueError("allowed_modifiers must not be empty")
            self.allowed_modifiers = list(dict.fromkeys(self.allowed_modifiers))
        if self.allowed_keys is None:
            return
        if not self.allowed_keys:
            raise ValueError("allowed_keys must not be empty")
        canonical = [canonical_key_name(key) for key in self.allowed_keys]
        modifier_keys = sorted(set(canonical) & set(get_args(ModifierName)))
        if modifier_keys:
            raise ValueError(
                "allowed_keys cannot name modifiers "
                f"({', '.join(modifier_keys)}); use allowed_modifiers instead"
            )
        self.allowed_keys = list(dict.fromkeys(canonical))


class StyleSchema(_StrictModel):
    case: IdentifierCase
    join: str | None = None
    prefix: str = ""
    suffix: str = ""


class KeyPayloadSchema(_StrictModel):
    chord: str
    repeat: int | str | None = None
    interval_ms: int = 0


class PausePayloadSchema(_StrictModel):
    ms: int


class MousePayloadSchema(_StrictModel):
    action: MouseAction = "click"
    button: MouseButton
    # Spelled `count` because the `mouse:` mapping already scopes it; it maps to
    # click_count downstream so both click ops name the field the same way.
    count: StrictInt = 1


class MouseWheelPayloadSchema(_StrictModel):
    direction: MouseWheelDirection
    notches: StrictInt | StrictStr = 1
    pointer_target: MouseWheelPointerTarget = "current"


class ModifierPayloadSchema(_StrictModel):
    hold: ModifierName | None = None
    release: ModifierName | None = None

    @model_validator(mode="after")
    def _validate_one_modifier_action(self) -> ModifierPayloadSchema:
        if (self.hold is None) == (self.release is None):
            raise ValueError("modifier must set exactly one of hold or release")
        return self


class InsertIdentifierPayloadSchema(_StrictModel):
    slot: str
    style: StyleSchema


class InsertCharactersPayloadSchema(_StrictModel):
    slot: StrictStr
    apply_persistent_caps: StrictBool
    all_caps: StrictBool = False


class EmitTokenPayloadSchema(_StrictModel):
    kind: EmitTokenKind
    value: str


class MoveCaretPayloadSchema(_StrictModel):
    target: StrictStr
    edge: Literal["before", "after"]


class EmptyActionPayloadSchema(_StrictModel):
    pass


class TransformLastDictationPayloadSchema(_StrictModel):
    transform: LastDictationTransform


class ActionSchema(_StrictModel):
    key: KeyPayloadSchema | str | None = None
    keys: str | None = None
    text: str | None = None
    snippet: str | None = None
    pause: PausePayloadSchema | None = None
    mouse: MousePayloadSchema | None = None
    wheel: MouseWheelPayloadSchema | None = None
    modifier: ModifierPayloadSchema | None = None
    insert_dictation: str | None = None
    insert_characters: InsertCharactersPayloadSchema | None = None
    insert_identifier: InsertIdentifierPayloadSchema | None = None
    emit_token: EmitTokenPayloadSchema | None = None
    set_mic_state: MicState | None = None
    set_show_mode: ShowMode | None = None
    set_grid_mode: GridModeRequest | None = None
    transform_last_dictation: TransformLastDictationPayloadSchema | None = None
    select_last_dictation: EmptyActionPayloadSchema | None = None
    correct_last_dictation: EmptyActionPayloadSchema | None = None
    select_text_range: StrictStr | None = None
    move_caret_to_text: MoveCaretPayloadSchema | None = None
    activate_window: StrictStr | None = None
    remember_application: EmptyActionPayloadSchema | None = None
    set_window_state: WindowStateAction | None = None
    delete_last_dictation: EmptyActionPayloadSchema | None = None


class VariantSchema(_StrictModel):
    conditions: dict[str, StrictStr] | None = Field(default=None, alias="when")
    actions: list[dict[str, Any]] = Field(alias="do", min_length=1)


class CommandSchema(_StrictModel):
    spoken: list[str] = Field(min_length=1)
    slots: dict[str, SlotSchema] = Field(default_factory=dict)
    conditions: dict[str, StrictStr] | None = Field(default=None, alias="when")
    actions: list[dict[str, Any]] | None = Field(default=None, alias="do", min_length=1)
    variants: list[VariantSchema] | None = Field(default=None, min_length=1)
    priority: int = 0
    risk: RiskLevel = "low"
    auto_release: bool = True
    listens_when: str = "awake"
    window_precondition: StrictBool = True
    sequence_policy: Literal["alone_only", "single_only", "sequence_safe"] = "single_only"
    requires_followup_observation: StrictBool = False

    @model_validator(mode="after")
    def _validate_action_shape(self) -> CommandSchema:
        if {"actions", "variants"} <= self.model_fields_set:
            raise ValueError("commands must define exactly one of do or variants")
        if (self.actions is None) == (self.variants is None):
            raise ValueError("commands must define exactly one of do or variants")

        if self.variants is None:
            return self

        unconditional = [
            index for index, variant in enumerate(self.variants) if not variant.conditions
        ]
        if len(unconditional) > 1:
            raise ValueError("variants may contain at most one unconditional variant")
        if unconditional and unconditional[0] != len(self.variants) - 1:
            raise ValueError("variants cannot follow an unconditional fallback")
        return self


class FormatterSchema(_StrictModel):
    spoken: list[str] = Field(min_length=1)
    style: StyleSchema
    priority: int = 0
    risk: RiskLevel = "low"
    auto_release: bool = True
    listens_when: str = "awake"
    window_precondition: StrictBool = True


class PackCategorySchema(_StrictModel):
    id: StrictStr
    label: StrictStr

    @model_validator(mode="after")
    def _validate_category(self) -> PackCategorySchema:
        # The shared rules: a stable id, a trimmed single-line label, never General.
        Category(self.id, self.label, "shipped")
        return self

    def category(self) -> Category:
        return Category(self.id, self.label, "shipped")


class PackSchema(_StrictModel):
    schema_version: StrictInt
    # Each pack is one built-in category of the Commands manager; display only.
    category: PackCategorySchema
    slot_defaults: dict[str, SlotSchema] = Field(default_factory=dict)
    commands: dict[str, CommandSchema] = Field(default_factory=dict)
    formatters: dict[str, FormatterSchema] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _validate_version(cls, version: int) -> int:
        if version != 1:
            raise ValueError("only pack schema version 1 is supported")
        return version


def load_pack_file(
    path: str | Path,
    *,
    directive_catalog: DirectiveCatalog | None = None,
) -> PackLoadResult:
    catalog = directive_catalog or load_default_directive_catalog()
    pack = read_pack_file(Path(path))
    compiled = compile_declarations(pack.declarations, catalog)
    return _load_result((*pack.diagnostics, *compiled.diagnostics), compiled, catalog)


def load_command_packs(
    packs_dir: str | Path,
    *,
    directive_catalog: DirectiveCatalog | None = None,
) -> PackLoadResult:
    catalog = directive_catalog or load_default_directive_catalog()
    tree = read_pack_tree(packs_dir)
    compiled = compile_declarations(tree.declarations, catalog)
    return _load_result((*tree.diagnostics, *compiled.diagnostics), compiled, catalog)


def _load_result(
    diagnostics: tuple[PackDiagnostic, ...],
    compiled: CompiledDeclarations,
    catalog: DirectiveCatalog,
) -> PackLoadResult:
    # The runtime contract stays all or nothing: one error and no spec loads.
    return PackLoadResult(
        specs=() if _has_errors(diagnostics) else compiled.specs,
        diagnostics=diagnostics,
        directive_catalog_identity=catalog.identity,
    )


def resolve_packs_dir(packs_dir: str | Path) -> Path:
    """The directory packs are read from; the default also finds installed data."""

    root = Path(packs_dir)
    if not root.exists() and root == DEFAULT_COMMAND_PACKS_PATH:
        try:
            return locate_default_command_packs()
        except FileNotFoundError:
            pass
    return root


def read_pack_tree(packs_dir: str | Path) -> PackTree:
    """Read every pack under a directory, without compiling anything."""

    root = resolve_packs_dir(packs_dir)
    if not root.exists():
        return PackTree(
            root,
            (),
            (PackDiagnostic(root, None, "error", f"Packs directory not found: {root}", code="io"),),
        )
    if not root.is_dir():
        return PackTree(
            root,
            (),
            (
                PackDiagnostic(
                    root, None, "error", f"Packs path is not a directory: {root}", code="io"
                ),
            ),
        )
    sources: dict[Path, bytes | OSError] = {}
    for path in pack_file_paths(root):
        try:
            sources[path] = path.read_bytes()
        except OSError as exc:
            sources[path] = exc
    return read_pack_sources(root, sources)


def read_pack_sources(root: Path, sources: Mapping[Path, bytes | OSError]) -> PackTree:
    """Build a pack tree from bytes already read, so an identity can hash the same bytes."""

    files: list[PackFile] = []
    diagnostics: list[PackDiagnostic] = []
    category_owners: dict[str, Path] = {}
    for path, content in sources.items():
        if isinstance(content, OSError):
            pack = PackFile(
                path, None, (), (PackDiagnostic(path, None, "error", str(content), code="io"),)
            )
        else:
            pack = read_pack_text(path, content)
        files.append(pack)
        diagnostics.extend(pack.diagnostics)
        if pack.category is not None:
            diagnostics.extend(_category_diagnostics(path, pack.category, category_owners))
    return PackTree(root, tuple(files), tuple(diagnostics))


def pack_file_paths(root: Path) -> tuple[Path, ...]:
    """The pack files of a tree in load order; the port manifest is not a pack."""

    return tuple(
        path for path in sorted(root.rglob("*.yaml")) if path.name != _MANIFEST_FILENAME
    )


def read_pack_file(path: Path) -> PackFile:
    """Parse one pack strictly into declarations; nothing is compiled here."""

    try:
        content = path.read_bytes()
    except OSError as exc:
        return PackFile(path, None, (), (PackDiagnostic(path, None, "error", str(exc), code="io"),))
    return read_pack_text(path, content)


def read_pack_text(path: Path, content: bytes) -> PackFile:
    """Parse one pack's bytes; `path` names it in diagnostics and declarations."""

    try:
        # Strict: a repeated key (such as a command id declared twice) is an
        # error, where plain safe_load would silently keep the last one.
        raw = load_strict_yaml(content.decode("utf-8"))
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        return PackFile(
            path,
            None,
            (),
            (PackDiagnostic(path, None, "error", f"Invalid YAML: {exc}", code="yaml"),),
        )
    try:
        pack = PackSchema.model_validate(raw)
    except ValidationError as exc:
        return PackFile(path, None, (), tuple(_diagnostics_from_validation_error(path, exc)))
    category = pack.category.category()
    declarations = (
        *(
            CommandDeclaration(
                command_id, "command", command, path, category.id, pack.slot_defaults
            )
            for command_id, command in pack.commands.items()
        ),
        *(
            CommandDeclaration(formatter_id, "formatter", formatter, path, category.id)
            for formatter_id, formatter in pack.formatters.items()
        ),
    )
    return PackFile(path, category, declarations, ())


def definition_from_data(
    kind: DeclarationKind,
    data: Mapping[str, object],
    *,
    source: Path,
    declared_id: str,
) -> tuple[CommandSchema | FormatterSchema | None, tuple[PackDiagnostic, ...]]:
    """Validate one definition dict (as a user document stores it) against its schema."""

    schema: type[CommandSchema | FormatterSchema] = (
        CommandSchema if kind == "command" else FormatterSchema
    )
    try:
        return schema.model_validate(data), ()
    except ValidationError as exc:
        section = "commands" if kind == "command" else "formatters"
        return None, tuple(
            PackDiagnostic(
                source,
                declared_id,
                "error",
                f"{_field_from_loc((section, declared_id, *loc)) or declared_id}: {msg}",
                field=_field_from_loc((section, declared_id, *loc)),
                code="schema",
            )
            for loc, msg in (
                (tuple(error.get("loc", ())), str(error.get("msg", "Validation error")))
                for error in exc.errors()
            )
        )


def compile_declarations(
    declarations: tuple[CommandDeclaration, ...] | list[CommandDeclaration],
    directive_catalog: DirectiveCatalog,
) -> CompiledDeclarations:
    """Compile declarations in order, then check them against each other.

    A failing declaration drops only its own specs, and the duplicate and
    directive checks always run on the rest, so fixing one error never uncovers
    another that was hidden behind it. When two declarations collide the later
    one is named, so in a user layer appended last the error lands on the
    user's entry.
    """

    diagnostics: list[PackDiagnostic] = []
    loaded_specs: list[_LoadedSpec] = []
    for declaration in declarations:
        if declaration.kind == "command":
            converted = _convert_command(
                declaration.source,
                declaration.id,
                cast(CommandSchema, declaration.definition),
                declaration.slot_defaults,
            )
        else:
            converted = _convert_formatter(
                declaration.source,
                declaration.id,
                cast(FormatterSchema, declaration.definition),
            )
        diagnostics.extend(converted.diagnostics)
        loaded_specs.extend(converted.specs)
    diagnostics.extend(_global_duplicate_diagnostics(loaded_specs))
    diagnostics.extend(_directive_collision_diagnostics(loaded_specs, directive_catalog))
    diagnostics.extend(_reserved_prefix_diagnostics(loaded_specs))
    return CompiledDeclarations(
        specs=tuple(item.spec for item in loaded_specs),
        diagnostics=tuple(diagnostics),
        declared_ids={item.spec.id: item.declared_id for item in loaded_specs},
    )


def locate_default_command_packs() -> Path:
    if DEFAULT_COMMAND_PACKS_PATH.is_dir():
        return DEFAULT_COMMAND_PACKS_PATH
    source_path = (
        Path(__file__).resolve().parents[3]
        / DEFAULT_COMMAND_PACKS_PATH
    )
    if source_path.is_dir():
        return source_path
    installed = _locate_installed_command_packs()
    if installed is not None:
        return installed
    raise FileNotFoundError(
        "Default command packs not found in source or installed data: "
        f"{DEFAULT_COMMAND_PACKS_PATH}"
    )


def _locate_installed_command_packs() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(
        str(
            installed_distribution.locate_file(
                DEFAULT_TEXT_COMMAND_PACK_PATH.as_posix()
            )
        )
    )
    if direct.is_file():
        return direct.parent
    expected_parts = DEFAULT_TEXT_COMMAND_PACK_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected_parts) :] != expected_parts:
            continue
        candidate = Path(
            str(installed_distribution.locate_file(installed_file))
        )
        if candidate.is_file():
            return candidate.parent
    return None


@dataclass(frozen=True)
class _InternalLoadResult:
    specs: tuple[_LoadedSpec, ...]
    diagnostics: tuple[PackDiagnostic, ...]


def _category_diagnostics(
    path: Path, category: Category, owners: dict[str, Path]
) -> list[PackDiagnostic]:
    """One pack per category: ids and labels are unique across the pack tree."""

    diagnostics: list[PackDiagnostic] = []
    for key, what, value in (
        (f"id:{category.id}", "id", category.id),
        (f"label:{category.label.casefold()}", "label", category.label),
    ):
        owner = owners.get(key)
        if owner is not None:
            diagnostics.append(
                PackDiagnostic(
                    path,
                    None,
                    "error",
                    f"Category {what} {value!r} is already declared in {owner}",
                    code="category",
                )
            )
        else:
            owners[key] = path
    return diagnostics


def _diagnostics_from_validation_error(path: Path, exc: ValidationError) -> list[PackDiagnostic]:
    diagnostics: list[PackDiagnostic] = []
    for error in exc.errors():
        loc = error.get("loc", ())
        command_id = _command_id_from_loc(loc)
        location = ".".join(str(part) for part in loc)
        message = str(error.get("msg", "Validation error"))
        if location:
            message = f"{location}: {message}"
        diagnostics.append(
            PackDiagnostic(
                path,
                command_id,
                "error",
                message,
                field=_field_from_loc(loc) if command_id is not None else None,
                code="schema",
            )
        )
    return diagnostics


def _command_id_from_loc(loc: object) -> str | None:
    if not isinstance(loc, tuple) or len(loc) < 2:
        return None
    section, key = loc[0], loc[1]
    if section in {"commands", "formatters"} and isinstance(key, str):
        return key
    return None


def _field_from_loc(loc: tuple[object, ...]) -> str | None:
    """`('commands', id, 'do', 0, 'key')` becomes `do[0].key`."""

    text = ""
    for part in loc[2:]:
        text += f"[{part}]" if isinstance(part, int) else f".{part}" if text else str(part)
    return text or None


def _global_duplicate_diagnostics(loaded_specs: list[_LoadedSpec]) -> list[PackDiagnostic]:
    diagnostics: list[PackDiagnostic] = []
    seen_ids: dict[str, _LoadedSpec] = {}
    seen_patterns: dict[str, _LoadedSpec] = {}

    for loaded in loaded_specs:
        previous_id = seen_ids.get(loaded.spec.id)
        if previous_id is not None:
            diagnostics.append(
                PackDiagnostic(
                    loaded.file,
                    loaded.declared_id,
                    "error",
                    f"Duplicate command id {loaded.spec.id!r}; already declared in "
                    f"{previous_id.declared_id!r} in {previous_id.file}",
                    code="duplicate_id",
                    ids=_both(loaded.declared_id, previous_id.declared_id),
                )
            )
        else:
            seen_ids[loaded.spec.id] = loaded

        for index, pattern in enumerate(loaded.spec.spoken_patterns):
            previous_pattern = seen_patterns.get(pattern)
            if previous_pattern is not None:
                if (
                    loaded.spec.variant_group is not None
                    and loaded.spec.variant_group == previous_pattern.spec.variant_group
                ):
                    continue
                diagnostics.append(
                    PackDiagnostic(
                        loaded.file,
                        loaded.declared_id,
                        "error",
                        f"Spoken pattern {pattern!r} duplicates {previous_pattern.spec.id} "
                        f"in {previous_pattern.file}",
                        field=f"spoken[{index}]",
                        code="duplicate_pattern",
                        ids=_both(loaded.declared_id, previous_pattern.declared_id),
                    )
                )
            else:
                seen_patterns[pattern] = loaded

    return diagnostics


def _both(first: str, second: str) -> tuple[str, ...]:
    return (first,) if first == second else (first, second)


def _reserved_prefix_diagnostics(loaded_specs: list[_LoadedSpec]) -> list[PackDiagnostic]:
    """No command may start with words an enabled spelling command reserves.

    The resolver refuses such an utterance as malformed spelling before any
    other command can match, so the command would never run.
    """

    enabled = enabled_reserved_spell_ids(item.spec.id for item in loaded_specs)
    owned = tuple(
        (prefix, owner) for prefix, owner in RESERVED_SPELL_PREFIXES if owner in enabled
    )
    diagnostics: list[PackDiagnostic] = []
    reported: set[tuple[str, int]] = set()
    for loaded in loaded_specs:
        if not owned or loaded.declared_id in RESERVED_SPELL_COMMAND_IDS:
            continue
        for index, pattern in enumerate(loaded.spec.spoken_patterns):
            if (loaded.declared_id, index) in reported:
                continue  # One report per pattern, not one per variant.
            try:
                readings = leading_words(pattern, loaded.spec.slots)
            except PatternValidationError:
                continue
            hit = next(
                (
                    (prefix, owner)
                    for words in readings
                    for prefix, owner in owned
                    if words[: len(prefix)] == prefix
                ),
                None,
            )
            if hit is None:
                continue
            reported.add((loaded.declared_id, index))
            diagnostics.append(
                PackDiagnostic(
                    loaded.file,
                    loaded.declared_id,
                    "error",
                    f"Spoken pattern {pattern!r} starts with {' '.join(hit[0])!r}, "
                    f"which is reserved for spelling ({hit[1]})",
                    field=f"spoken[{index}]",
                    code="reserved_prefix",
                    ids=_both(loaded.declared_id, hit[1]),
                )
            )
    return diagnostics


def _directive_collision_diagnostics(
    loaded_specs: list[_LoadedSpec],
    directive_catalog: DirectiveCatalog,
) -> list[PackDiagnostic]:
    by_id = {loaded.spec.id: loaded for loaded in loaded_specs}
    diagnostics: list[PackDiagnostic] = []
    for directive_id, command_id, phrase in directive_command_collisions(
        directive_catalog.recognition_specs,
        (loaded.spec for loaded in loaded_specs),
        homophones=directive_catalog.homophones,
    ):
        loaded = by_id[command_id]
        diagnostics.append(
            PackDiagnostic(
                loaded.file,
                loaded.declared_id,
                "error",
                f"Spoken form {phrase!r} for command {command_id!r} collides with "
                f"directive {directive_id!r}",
                field="spoken",
                code="directive_collision",
            )
        )
    return diagnostics


def _convert_command(
    path: Path,
    command_id: str,
    command: CommandSchema,
    slot_defaults: Mapping[str, SlotSchema],
) -> _InternalLoadResult:
    diagnostics: list[PackDiagnostic] = []
    slot_schemas = dict(slot_defaults)
    slot_schemas.update(command.slots)
    slots = _slot_specs(slot_schemas)
    listens_when = _validate_listens_when(
        path,
        command_id,
        command.listens_when,
        diagnostics,
    )
    common_conditions = _convert_conditions(
        path,
        command_id,
        command.conditions,
        diagnostics,
        location="when",
    )

    compiled_patterns: list[CompiledPattern] = []
    for pattern_index, pattern in enumerate(command.spoken):
        try:
            compiled_patterns.append(compile_pattern(pattern, slots))
        except PatternValidationError as exc:
            diagnostics.append(
                PackDiagnostic(
                    path, command_id, "error", str(exc),
                    field=f"spoken[{pattern_index}]", code="pattern",
                )
            )

    # (spec id, variant order, conditions, actions, where the actions live)
    declarations: list[
        tuple[str, int, tuple[ContextCondition, ...], list[dict[str, Any]], str]
    ]
    if command.variants is None:
        assert command.actions is not None
        declarations = [(command_id, 0, common_conditions, command.actions, "do")]
    else:
        declarations = []
        for index, variant in enumerate(command.variants):
            variant_conditions = _convert_conditions(
                path,
                command_id,
                variant.conditions,
                diagnostics,
                location=f"variants[{index}].when",
            )
            declarations.append(
                (
                    _variant_id(command_id, index),
                    index,
                    (*common_conditions, *variant_conditions),
                    variant.actions,
                    f"variants[{index}].do",
                )
            )

    loaded_specs: list[_LoadedSpec] = []
    for spec_id, variant_order, conditions, actions, actions_field in declarations:
        inactive_reasons: list[str] = []
        steps: list[ActionStep] = []
        for action_index, raw_action in enumerate(actions, start=1):
            try:
                step, inactive_reason = _convert_action(
                    spec_id,
                    action_index,
                    raw_action,
                    slots,
                )
            except _PackValidationError as exc:
                diagnostics.append(
                    PackDiagnostic(
                        path, command_id, "error", str(exc),
                        # Messages count steps from 1; the field indexes from 0.
                        field=f"{actions_field}[{action_index - 1}]", code="action",
                    )
                )
                continue
            steps.append(step)
            if inactive_reason is not None:
                inactive_reasons.append(inactive_reason)

        try:
            _validate_semantic_command(
                spec_id,
                command,
                slots,
                tuple(steps),
                tuple(compiled_patterns),
            )
        except _PackValidationError as exc:
            diagnostics.append(
                PackDiagnostic(
                    path, command_id, "error", str(exc), field=actions_field, code="semantic"
                )
            )

        try:
            _validate_sequence_composition(
                spec_id,
                cast(SequencePolicy, command.sequence_policy),
                command.requires_followup_observation,
                command.risk,
                listens_when,
                slots,
                tuple(steps),
                active=not inactive_reasons,
            )
        except _PackValidationError as exc:
            diagnostics.append(
                PackDiagnostic(
                    path, command_id, "error", str(exc),
                    field="sequence_policy", code="composition",
                )
            )

        diagnostics.extend(_inactive_diagnostics(path, spec_id, command_id, inactive_reasons))
        loaded_specs.append(
            _LoadedSpec(
                path,
                CommandSpec(
                    id=spec_id,
                    spoken_patterns=tuple(command.spoken),
                    slots=slots,
                    steps=tuple(steps),
                    priority=command.priority,
                    risk=command.risk,
                    auto_release=command.auto_release,
                    listens_when=listens_when,
                    window_precondition=command.window_precondition,
                    active=not inactive_reasons,
                    inactive_reason=_combined_inactive_reason(inactive_reasons),
                    conditions=conditions,
                    variant_group=command_id if command.variants is not None else None,
                    variant_order=variant_order,
                    composition=CommandComposition(
                        sequence_policy=cast(SequencePolicy, command.sequence_policy),
                        requires_followup_observation=(command.requires_followup_observation),
                    ),
                ),
                command_id,
            )
        )

    if _has_errors(diagnostics):
        return _InternalLoadResult(specs=(), diagnostics=tuple(diagnostics))
    return _InternalLoadResult(specs=tuple(loaded_specs), diagnostics=tuple(diagnostics))


def _convert_formatter(
    path: Path,
    formatter_id: str,
    formatter: FormatterSchema,
) -> _InternalLoadResult:
    diagnostics: list[PackDiagnostic] = []
    slots = {"dictation": SlotSpec(name="dictation", type="dictation")}
    listens_when = _validate_listens_when(
        path,
        formatter_id,
        formatter.listens_when,
        diagnostics,
    )

    for pattern_index, pattern in enumerate(formatter.spoken):
        if "<dictation>" not in pattern:
            diagnostics.append(
                PackDiagnostic(
                    path,
                    formatter_id,
                    "error",
                    "Formatter patterns must reference trailing <dictation>",
                    field=f"spoken[{pattern_index}]",
                    code="pattern",
                )
            )
            continue
        try:
            compile_pattern(pattern, slots)
        except PatternValidationError as exc:
            diagnostics.append(
                PackDiagnostic(
                    path, formatter_id, "error", str(exc),
                    field=f"spoken[{pattern_index}]", code="pattern",
                )
            )

    if _has_errors(diagnostics):
        return _InternalLoadResult(specs=(), diagnostics=tuple(diagnostics))

    spec = CommandSpec(
        id=formatter_id,
        spoken_patterns=tuple(formatter.spoken),
        slots=slots,
        steps=(InsertIdentifierStep(slot="dictation", style=_identifier_style(formatter.style)),),
        priority=formatter.priority,
        risk=formatter.risk,
        auto_release=formatter.auto_release,
        listens_when=listens_when,
        window_precondition=formatter.window_precondition,
    )
    return _InternalLoadResult(
        specs=(_LoadedSpec(path, spec, formatter_id),),
        diagnostics=tuple(diagnostics),
    )


def _variant_id(command_id: str, index: int) -> str:
    if index == 0:
        return command_id
    return f"{command_id}#variant-{index + 1}"


def _convert_conditions(
    path: Path,
    command_id: str,
    values: Mapping[str, str] | None,
    diagnostics: list[PackDiagnostic],
    *,
    location: str,
) -> tuple[ContextCondition, ...]:
    if not values:
        return ()

    registered = registered_condition_keys()
    conditions: list[ContextCondition] = []
    for key, value in values.items():
        if key not in registered:
            diagnostics.append(
                PackDiagnostic(
                    path,
                    command_id,
                    "error",
                    f"{location}: unknown condition key {key!r}",
                    field=location,
                    code="condition",
                )
            )
            continue
        conditions.append(ContextCondition(cast(ConditionKey, key), value))
    return tuple(conditions)


def _validate_listens_when(
    path: Path,
    command_id: str,
    value: str,
    diagnostics: list[PackDiagnostic],
) -> ListensWhen:
    if value in {"awake", "asleep", "always"}:
        return cast(ListensWhen, value)
    diagnostics.append(
        PackDiagnostic(
            path,
            command_id,
            "error",
            f"listens_when must be one of awake, asleep, always; got {value!r}",
            field="listens_when",
            code="listens_when",
        )
    )
    return "awake"


def _slot_specs(slot_schemas: Mapping[str, SlotSchema]) -> dict[str, SlotSpec]:
    return {
        name: SlotSpec(
            name=name,
            type=cast(SlotType, schema.type),
            min=schema.min,
            max=schema.max,
            default=schema.default,
            choices=schema.choices or {},
            homophone_repair=(
                schema.homophone_repair is not False if schema.type == "integer" else False
            ),
            max_items=schema.max_items,
            allowed_keys=(
                None if schema.allowed_keys is None else frozenset(schema.allowed_keys)
            ),
            allowed_modifiers=(
                None if schema.allowed_modifiers is None else frozenset(schema.allowed_modifiers)
            ),
            require_modifier=schema.require_modifier is True,
        )
        for name, schema in slot_schemas.items()
    }


def _convert_action(
    command_id: str,
    index: int,
    raw_action: dict[str, Any],
    slots: Mapping[str, SlotSpec],
) -> tuple[ActionStep, str | None]:
    if len(raw_action) != 1:
        raise _PackValidationError(
            f"Action step {index} in {command_id!r} must contain exactly one verb"
        )

    verb = next(iter(raw_action))
    if verb not in _KNOWN_ACTION_VERBS:
        raise _PackValidationError(f"Action step {index} in {command_id!r}: unknown verb {verb!r}")

    try:
        action = ActionSchema.model_validate(raw_action)
    except ValidationError as exc:
        raise _PackValidationError(
            f"Action step {index} in {command_id!r}: {_format_validation_errors(exc)}"
        ) from exc

    if verb == "key":
        payload = _require_payload(action.key, verb, index, command_id)
        if isinstance(payload, str):
            payload = KeyPayloadSchema(chord=payload)
        return _convert_key_step(payload, slots), None
    if verb == "keys":
        payload = _require_payload(action.keys, verb, index, command_id)
        _validate_keys_sequence(payload, slots)
        return KeysStep(sequence=payload), None
    if verb == "text":
        payload = _require_payload(action.text, verb, index, command_id)
        _validate_interpolation(payload, slots)
        return TextStep(text=payload), None
    if verb == "snippet":
        payload = _require_payload(action.snippet, verb, index, command_id)
        _validate_snippet_template(payload)
        return SnippetStep(template=payload), None
    if verb == "pause":
        payload = _require_payload(action.pause, verb, index, command_id)
        return PauseStep(ms=payload.ms), None
    if verb == "mouse":
        payload = _require_payload(action.mouse, verb, index, command_id)
        if payload.action != "click":
            raise _PackValidationError(f"Unsupported mouse action: {payload.action!r}")
        # Reject at load time so a bad pack cannot reach the executor.
        if payload.count not in {1, 2}:
            raise _PackValidationError(f"Unsupported mouse click count: {payload.count!r}")
        return MouseStep(
            action=payload.action, button=payload.button, click_count=payload.count
        ), None
    if verb == "wheel":
        payload = _require_payload(action.wheel, verb, index, command_id)
        _validate_wheel_notches(payload.notches, slots)
        return MouseWheelStep(
            direction=payload.direction,
            notches_expr=payload.notches,
            pointer_target=payload.pointer_target,
        ), None
    if verb == "modifier":
        payload = _require_payload(action.modifier, verb, index, command_id)
        return ModifierStep(hold=payload.hold, release=payload.release), None
    if verb == "insert_dictation":
        payload = _require_payload(action.insert_dictation, verb, index, command_id)
        _validate_slot_reference(payload, slots, expected_type="dictation")
        return InsertDictationStep(slot=payload), None
    if verb == "insert_characters":
        payload = _require_payload(
            action.insert_characters,
            verb,
            index,
            command_id,
        )
        _validate_slot_reference(
            payload.slot,
            slots,
            expected_type="character_sequence",
        )
        return InsertCharactersStep(
            slot=payload.slot,
            apply_persistent_caps=payload.apply_persistent_caps,
            all_caps=payload.all_caps,
        ), None
    if verb == "insert_identifier":
        payload = _require_payload(action.insert_identifier, verb, index, command_id)
        _validate_slot_reference(payload.slot, slots, expected_type="dictation")
        return InsertIdentifierStep(
            slot=payload.slot,
            style=_identifier_style(payload.style),
        ), None
    if verb == "emit_token":
        payload = _require_payload(action.emit_token, verb, index, command_id)
        return EmitTokenStep(kind=payload.kind, value=payload.value), None
    if verb == "set_mic_state":
        return SetMicStateStep(
            state=_require_payload(action.set_mic_state, verb, index, command_id)
        ), None
    if verb == "set_show_mode":
        return SetShowModeStep(
            mode=_require_payload(action.set_show_mode, verb, index, command_id)
        ), None
    if verb == "set_grid_mode":
        return SetGridModeStep(
            mode=_require_payload(action.set_grid_mode, verb, index, command_id)
        ), None
    if verb == "remember_application":
        return RememberApplicationStep(), None
    if verb == "activate_window":
        payload = _require_payload(action.activate_window, verb, index, command_id)
        _validate_slot_reference(payload, slots, expected_type="open_window")
        return ActivateWindowStep(slot=payload), None
    if verb == "set_window_state":
        payload = _require_payload(action.set_window_state, verb, index, command_id)
        return SetWindowStateStep(state=payload), None
    if verb == "select_text_range":
        payload = _require_payload(action.select_text_range, verb, index, command_id)
        _validate_slot_reference(payload, slots, expected_type="document_text")
        return SelectTextRangeStep(slot=payload), None
    if verb == "move_caret_to_text":
        payload = _require_payload(action.move_caret_to_text, verb, index, command_id)
        _validate_slot_reference(payload.target, slots, expected_type="document_text")
        return (
            MoveCaretToTextStep(slot=payload.target, edge=payload.edge),
            None,
        )
    if verb == "select_last_dictation":
        _require_payload(
            action.select_last_dictation,
            verb,
            index,
            command_id,
        )
        return SelectLastDictationStep(), None
    if verb == "correct_last_dictation":
        _require_payload(action.correct_last_dictation, verb, index, command_id)
        return CorrectLastDictationStep(), None
    if verb == "transform_last_dictation":
        payload = _require_payload(
            action.transform_last_dictation,
            verb,
            index,
            command_id,
        )
        return TransformLastDictationStep(payload.transform), None
    if verb == "delete_last_dictation":
        _require_payload(
            action.delete_last_dictation,
            verb,
            index,
            command_id,
        )
        return DeleteLastDictationStep(), None

    reserved_verb = cast(ReservedVerb, verb)
    return (
        ReservedStep(verb=reserved_verb, args=_reserved_args(raw_action[verb])),
        _RESERVED_VERB_REASONS[verb],
    )


def _convert_key_step(
    payload: KeyPayloadSchema,
    slots: Mapping[str, SlotSpec],
) -> KeyStep:
    chord: Chord | str
    placeholder = _exact_placeholder(payload.chord)
    if placeholder is not None:
        _validate_slot_reference(placeholder, slots, expected_type="key_chord")
        chord = payload.chord
    else:
        try:
            segment = parse_chord(payload.chord)
        except ValueError as exc:
            raise _PackValidationError(f"Malformed chord {payload.chord!r}: {exc}") from exc
        if (
            segment.direction != "tap"
            or segment.repeat is not None
            or segment.interval_ms is not None
        ):
            raise _PackValidationError(
                "key.chord must not include repeat, direction, or interval; "
                "use repeat and interval_ms fields"
            )
        chord = segment.chord

    _validate_repeat(payload.repeat, slots)
    return KeyStep(chord=chord, repeat_expr=payload.repeat, interval_ms=payload.interval_ms)


def _validate_keys_sequence(sequence: str, slots: Mapping[str, SlotSpec]) -> None:
    try:
        segments = parse_key_sequence(sequence)
    except ValueError as exc:
        raise _PackValidationError(f"Invalid key sequence {sequence!r}: {exc}") from exc
    for segment in segments:
        _validate_repeat(segment.repeat, slots)


def _validate_repeat(value: int | str | None, slots: Mapping[str, SlotSpec]) -> None:
    if value is None or isinstance(value, int):
        return
    if value.isdecimal():
        return

    placeholder = _exact_placeholder(value)
    if placeholder is None:
        raise _PackValidationError(
            f"Repeat value {value!r} must be an integer or integer slot placeholder"
        )
    _validate_slot_reference(placeholder, slots, expected_type="integer")


def _validate_wheel_notches(value: int | str, slots: Mapping[str, SlotSpec]) -> None:
    """Validate literals now; integer-slot counts are bounded again during planning."""
    _validate_repeat(value, slots)
    if isinstance(value, str) and not value.isdecimal():
        return
    if not 1 <= int(value) <= MAX_MOUSE_WHEEL_NOTCHES:
        raise _PackValidationError(
            f"wheel.notches must be between 1 and {MAX_MOUSE_WHEEL_NOTCHES}"
        )


def _validate_interpolation(text: str, slots: Mapping[str, SlotSpec]) -> None:
    for name in _PLACEHOLDER_RE.findall(text):
        _validate_slot_reference(name, slots)
        slot = slots[name]
        if slot.type in _CONTEXTUAL_SLOT_TYPES:
            raise _PackValidationError(
                f"Contextual slot {name!r} of type {slot.type!r} may only be consumed "
                "by its matching semantic action"
            )


def _validate_snippet_template(template: str) -> None:
    cursor_markers = template.count("$0")
    if cursor_markers > 1:
        raise _PackValidationError("Snippet template may contain at most one $0 cursor marker")
    if cursor_markers == 1 and ("\n" in template or "\r" in template):
        raise _PackValidationError("$0 cursor marker is only valid in single-line snippets")


def _validate_slot_reference(
    name: str,
    slots: Mapping[str, SlotSpec],
    expected_type: str | None = None,
) -> None:
    slot = slots.get(name)
    if slot is None:
        raise _PackValidationError(f"Interpolation references undeclared slot {name!r}")
    if expected_type is not None and slot.type != expected_type:
        raise _PackValidationError(
            f"Slot {name!r} must be type {expected_type!r}, got {slot.type!r}"
        )


def _validate_semantic_command(
    command_id: str,
    command: CommandSchema,
    slots: Mapping[str, SlotSpec],
    steps: tuple[ActionStep, ...],
    patterns: tuple[CompiledPattern, ...],
) -> None:
    if (any(isinstance(step, RememberApplicationStep) for step in steps)
            and (len(steps) != 1 or command.sequence_policy != "single_only"
                 or command.window_precondition or command.auto_release)):
        raise _PackValidationError("remember_application requires one single_only action, "
                                   "window_precondition: false and auto_release: false")
    show_steps = tuple(step for step in steps if isinstance(step, SetShowModeStep | SetGridModeStep))
    if show_steps:
        mode_verb = "set_grid_mode" if isinstance(show_steps[0], SetGridModeStep) else "set_show_mode"
        if len(show_steps) != 1 or len(steps) != 1:
            raise _PackValidationError(
                f"Command {command_id!r}: {mode_verb} must be the only step"
            )
        if command.window_precondition:
            raise _PackValidationError(
                f"Command {command_id!r}: {mode_verb} commands must set "
                "window_precondition: false"
            )
        if command.sequence_policy not in {"alone_only", "single_only"}:
            raise _PackValidationError(
                f"Command {command_id!r}: {mode_verb} is single_only or alone_only"
            )
        if slots:
            raise _PackValidationError(
                f"Command {command_id!r}: {mode_verb} takes no slots"
            )

    last_dictation_steps = tuple(
        step
        for step in steps
        if isinstance(
            step,
            (
                SelectLastDictationStep,
                CorrectLastDictationStep,
                TransformLastDictationStep,
                DeleteLastDictationStep,
            ),
        )
    )
    if last_dictation_steps:
        last_dictation_step = last_dictation_steps[0]
        last_dictation_action = (
            "select_last_dictation"
            if isinstance(last_dictation_step, SelectLastDictationStep)
            else "correct_last_dictation"
            if isinstance(last_dictation_step, CorrectLastDictationStep)
            else "transform_last_dictation"
            if isinstance(last_dictation_step, TransformLastDictationStep)
            else "delete_last_dictation"
        )
        if len(last_dictation_steps) != 1 or len(steps) != 1:
            raise _PackValidationError(
                f"Command {command_id!r}: {last_dictation_action} must be the only step"
            )
        if command.auto_release or "auto_release" not in command.model_fields_set:
            raise _PackValidationError(
                f"Command {command_id!r}: {last_dictation_action} commands must "
                "explicitly set auto_release: false"
            )
        if not command.window_precondition:
            raise _PackValidationError(
                f"Command {command_id!r}: {last_dictation_action} requires "
                "window_precondition: true"
            )
        if command.sequence_policy not in {"alone_only", "single_only"}:
            raise _PackValidationError(
                f"Command {command_id!r}: {last_dictation_action} is single_only or alone_only"
            )
        if slots:
            raise _PackValidationError(
                f"Command {command_id!r}: {last_dictation_action} takes no slots"
            )

    character_steps = tuple(step for step in steps if isinstance(step, InsertCharactersStep))
    if character_steps:
        if len(character_steps) != 1 or len(steps) != 1:
            raise _PackValidationError(
                f"Command {command_id!r}: insert_characters must be the only step"
            )
        character_step = character_steps[0]
        character_slots = tuple(
            slot for slot in slots.values() if slot.type == "character_sequence"
        )
        if len(slots) != 1 or len(character_slots) != 1:
            raise _PackValidationError(
                f"Command {command_id!r}: insert_characters requires exactly one "
                "character_sequence slot"
            )
        if command.auto_release or "auto_release" not in command.model_fields_set:
            raise _PackValidationError(
                f"Command {command_id!r}: insert_characters commands must explicitly "
                "set auto_release: false"
            )
        if not command.window_precondition:
            raise _PackValidationError(
                f"Command {command_id!r}: insert_characters requires window_precondition: true"
            )
        if command.sequence_policy not in {"alone_only", "single_only"}:
            raise _PackValidationError(
                f"Command {command_id!r}: insert_characters is single_only or alone_only"
            )
        for pattern in patterns:
            if not slot_occurs_in_every_alternative(
                pattern,
                character_step.slot,
            ):
                raise _PackValidationError(
                    f"Command {command_id!r}: character slot "
                    f"<{character_step.slot}> must occur in every spoken alternative"
                )

    semantic_steps = tuple(
        step
        for step in steps
        if isinstance(
            step,
            ActivateWindowStep
            | SetWindowStateStep
            | SelectTextRangeStep
            | MoveCaretToTextStep,
        )
    )
    if semantic_steps:
        if len(semantic_steps) != 1 or len(steps) != 1:
            raise _PackValidationError(
                f"Command {command_id!r}: a semantic action must be the command's only step"
            )
        if command.auto_release:
            raise _PackValidationError(
                f"Command {command_id!r}: semantic commands must set auto_release: false"
            )

        semantic_step = semantic_steps[0]
        if isinstance(semantic_step, ActivateWindowStep):
            if command.window_precondition:
                raise _PackValidationError(
                    f"Command {command_id!r}: activate_window commands must set "
                    "window_precondition: false"
                )
        elif isinstance(semantic_step, SetWindowStateStep):
            if not command.window_precondition:
                raise _PackValidationError(
                    f"Command {command_id!r}: set_window_state commands must retain "
                    "window_precondition: true"
                )
            if command.sequence_policy not in {"alone_only", "single_only"}:
                raise _PackValidationError(
                    f"Command {command_id!r}: set_window_state is single_only or alone_only"
                )
            if slots:
                raise _PackValidationError(
                    f"Command {command_id!r}: set_window_state takes no slots"
                )
        elif isinstance(semantic_step, SelectTextRangeStep) and not (command.window_precondition):
            raise _PackValidationError(
                f"Command {command_id!r}: select_text_range commands must retain "
                "window_precondition: true"
            )
        elif isinstance(semantic_step, MoveCaretToTextStep) and not (command.window_precondition):
            raise _PackValidationError(
                f"Command {command_id!r}: move_caret_to_text commands must retain "
                "window_precondition: true"
            )

        if not isinstance(semantic_step, SetWindowStateStep):
            for pattern in patterns:
                if not slot_occurs_in_every_alternative(pattern, semantic_step.slot):
                    raise _PackValidationError(
                        f"Command {command_id!r}: semantic target slot "
                        f"<{semantic_step.slot}> must occur in every concrete spoken alternative"
                    )

    semantic_consumers = {
        step.slot: "open_window" for step in semantic_steps if isinstance(step, ActivateWindowStep)
    }
    semantic_consumers.update(
        {
            step.slot: "document_text"
            for step in semantic_steps
            if isinstance(step, SelectTextRangeStep | MoveCaretToTextStep)
        }
    )
    referenced_slots = {name for pattern in patterns for name in pattern.slot_names}
    for name, slot in slots.items():
        if slot.type not in _CONTEXTUAL_SLOT_TYPES or name not in referenced_slots:
            continue
        if semantic_consumers.get(name) != slot.type:
            required = (
                "activate_window"
                if slot.type == "open_window"
                else "select_text_range or move_caret_to_text"
            )
            raise _PackValidationError(
                f"Command {command_id!r}: contextual slot {name!r} of type "
                f"{slot.type!r} must be consumed by {required}"
            )


def _validate_sequence_composition(
    command_id: str,
    sequence_policy: SequencePolicy,
    requires_followup_observation: bool,
    risk: RiskLevel,
    listens_when: ListensWhen,
    slots: Mapping[str, SlotSpec],
    steps: tuple[ActionStep, ...],
    *,
    active: bool,
) -> None:
    if sequence_policy in {"alone_only", "single_only"}:
        return

    prefix = f"Command {command_id!r}: sequence_safe"
    open_tail_types = sorted(
        {slot.type for slot in slots.values()} & {"dictation", "document_text"}
    )
    if open_tail_types:
        raise _PackValidationError(
            f"{prefix} commands cannot declare open-tail slot type(s): {', '.join(open_tail_types)}"
        )
    if risk == "high":
        raise _PackValidationError(f"{prefix} commands cannot be high risk")
    if not active:
        raise _PackValidationError(f"{prefix} commands must be active")
    if requires_followup_observation:
        raise _PackValidationError(f"{prefix} commands cannot require a follow-up observation")
    if listens_when != "awake":
        raise _PackValidationError(
            f"{prefix} commands cannot use a terminal microphone interaction contract"
        )

    if any(isinstance(step, ReservedStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot use a reserved prior-text verb")
    if any(isinstance(step, SelectTextRangeStep | MoveCaretToTextStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot target semantic text ranges")
    if any(isinstance(step, SetMicStateStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot change microphone state")
    if any(isinstance(step, SetGridModeStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot change Grid mode")
    if any(isinstance(step, SetShowModeStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot change Show mode")
    if any(isinstance(step, ActivateWindowStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot activate a window")
    if any(isinstance(step, SetWindowStateStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot change window state")
    if any(isinstance(step, ModifierStep | KeysStep) for step in steps):
        raise _PackValidationError(f"{prefix} commands cannot hold or release persistent modifiers")
    if not steps or any(not isinstance(step, KeyStep) for step in steps):
        raise _PackValidationError(
            f"{prefix} contains an action whose sequence behavior is not classified"
        )


def _exact_placeholder(text: str) -> str | None:
    match = _EXACT_PLACEHOLDER_RE.match(text)
    if match is None:
        return None
    return match.group(1)


def _identifier_style(schema: StyleSchema) -> IdentifierStyle:
    join = schema.join
    if join is None:
        join = "" if schema.case in {"camel", "pascal"} else " "
    return IdentifierStyle(
        case=cast(IdentifierCase, schema.case),
        join=join,
        prefix=schema.prefix,
        suffix=schema.suffix,
    )


def _inactive_diagnostics(
    path: Path,
    command_id: str,
    declared_id: str,
    inactive_reasons: list[str],
) -> list[PackDiagnostic]:
    return [
        PackDiagnostic(
            path, command_id, "warning", reason, code="inactive", ids=(declared_id,)
        )
        for reason in sorted(set(inactive_reasons))
    ]


def _combined_inactive_reason(inactive_reasons: list[str]) -> str | None:
    if not inactive_reasons:
        return None
    return "; ".join(sorted(set(inactive_reasons)))


def _reserved_args(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {"value": value}


def _require_payload(
    value: Any | None,
    verb: str,
    index: int,
    command_id: str,
) -> Any:
    if value is None:
        raise _PackValidationError(
            f"Action step {index} in {command_id!r}: verb {verb!r} requires a payload"
        )
    return value


def _format_validation_errors(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "Validation error"))
        if loc:
            parts.append(f"{loc}: {message}")
        else:
            parts.append(message)
    return "; ".join(parts)


def _has_errors(diagnostics: list[PackDiagnostic] | tuple[PackDiagnostic, ...]) -> bool:
    return any(diagnostic.severity == "error" for diagnostic in diagnostics)
