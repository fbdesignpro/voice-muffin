# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Personal permission, local model selection and per-operation transfer approval."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from muffin_whisper.protocol import MAX_PCM

from .config import SettingsLoad
from .model_catalog import BASE, GPU_RUNTIME, SMALL, Asset
from .model_download import Plan
from .model_paths import ModelResolution

WHISPER_LICENSE = "https://github.com/openai/whisper/blob/main/LICENSE"


def models(scope: str, small: Asset = SMALL) -> tuple[Asset, ...]:
    """The Whisper models a consent for this scope covers."""
    return (BASE, small) if scope == "automatic" else (small if scope == "whisper-small" else BASE,)


def consent(scope: str, runtime: Asset = GPU_RUNTIME, small: Asset = SMALL) -> str:
    # Host or wording changes affect the next transfer, not permission to run local files.
    components = [(a.disclosure.publisher, a.disclosure.terms_revision)
                  for a in runtime.archives if a.disclosure]
    record = [scope, runtime.identity, components,
              [(a.identity, a.publisher, a.terms_revision) for a in models(scope, small)]]
    return hashlib.sha256(json.dumps(record, separators=(",", ":")).encode()).hexdigest()


def accepted(settings: SettingsLoad, scope: str) -> bool:
    """The current terms were accepted, even if acceleration has since been turned off."""
    keys = {item.key for item in settings.overrides}
    return (settings.state == "applied" and "acceleration.accepted_offer" in keys
            and settings.acceleration.accepted_offer == consent(scope))


def permitted(settings: SettingsLoad, scope: str) -> bool:
    keys = {item.key for item in settings.overrides}
    return (accepted(settings, scope) and settings.acceleration.enabled
            and "acceleration.enabled" in keys)


def selection(settings: SettingsLoad, resolution: ModelResolution | None, root: Path) -> str:
    config = settings.config
    if not settings.write_allowed:
        raise ValueError(f"Personal settings {settings.state}: {settings.error or 'restart with user settings'}")
    if not config.recognition.quality.enabled or config.models.selected_definition.provider_id != "whisper":
        raise ValueError("Enable Whisper quality recognition to use acceleration.")
    if not resolution or not resolution.path:
        raise ValueError(resolution.failure_detail() if resolution else "No local Whisper model")
    endpoint = config.endpointing
    if 32 * (endpoint.max_utterance_ms + endpoint.pre_roll_ms + config.audio.block_ms) > MAX_PCM:
        raise ValueError("Configured utterance and pre-roll exceed decoder PCM limit")
    if config.whisper.device == "cuda":
        if config.whisper.compute_type != "float16":
            raise ValueError("Forced CUDA requires whisper.compute_type = float16 for this decoder.")
        return config.models.quality_model
    for item in settings.overrides:
        if item.key in {"models.quality_model", "whisper.device", "whisper.compute_type"}:
            raise ValueError(f"Remove {item.key} from personal settings for automatic acceleration.")
    if (settings.base_path.resolve() != (root / "config/default.toml").resolve()
            or config.models.quality_model != BASE.id or config.models.whisper_base_path != BASE.destination
            or resolution.path.resolve() != (root / BASE.destination).resolve()):
        raise ValueError(f"Using {settings.base_path} and {resolution.path}. Restore bundled Base and defaults.")
    return "automatic"


@dataclass(frozen=True)
class Offer:
    scope: str
    plans: tuple[Plan, ...]
    # False when the current terms were accepted before: the offer is only a transfer approval.
    terms: bool = True

    @property
    def blocked(self) -> bool:
        required: dict[str, int] = {}
        for plan in self.plans:
            required[plan.volume] = required.get(plan.volume, 0) + plan.required_bytes
        return any(p.result in ("path_too_long", "insufficient_space")
                   or required[p.volume] > p.available_bytes for p in self.plans)

    def covers(self, plan: Plan) -> bool:
        return not self.blocked and any(
            asdict(p.asset) == asdict(plan.asset) and p.destination == plan.destination
            and plan.remaining_bytes <= p.remaining_bytes
            and (plan.local.result != "corrupt" or p.local.result == "corrupt")
            and {s.file.name for s in plan.local.inputs if s.result != "verified"}
            <= {s.file.name for s in p.local.inputs if s.result != "verified"}
            for p in self.plans)

    def describe(self) -> str:
        total = sum(p.remaining_bytes for p in self.plans)
        lines = [f"Download up to {total:,} bytes. Commands and dictation pause during each model switch.",
                 "Partial downloads may restart if the server cannot resume them.",
                 f"Selection {self.scope}",
                 "Terms need acceptance" if self.terms else "Terms already accepted"]
        volumes: dict[str, int] = {}
        for plan in self.plans:
            volumes[plan.volume] = volumes.get(plan.volume, 0) + plan.required_bytes
        for volume, required in volumes.items():
            available = min(p.available_bytes for p in self.plans if p.volume == volume)
            lines.append(f"{volume} needs {required:,} bytes free. Available {available:,} bytes.")
        for plan in self.plans:
            asset = plan.asset
            local = plan.local
            lines.extend(("", f"{asset.publisher}  {asset.revision}",
                          f"{plan.remaining_bytes:,} bytes remaining, {plan.resumable_bytes:,} resumable",
                          f"{local.result}  {plan.explanation}"))
            if plan.destination:
                lines.append(f"Destination {plan.destination}")
            if local.result == "corrupt":
                lines.append("Repair the damaged managed files with a verified replacement.")
            if local.managed:
                lines.append(str(local.managed.path))
            if local.flat:
                lines.append(str(local.flat.path or local.flat.configured))
                if local.pin_error:
                    lines.append(local.pin_error)
            if plan.offending_path:
                lines.append(str(plan.offending_path))
            for archive in asset.archives:
                info = archive.disclosure
                if info:
                    lines.extend((info.publisher + " " + archive.version, info.page, info.terms,
                                  info.terms_url, info.attribution, info.summary))
            if not asset.archives:
                lines.extend((asset.attribution, asset.upstream, f"MIT {WHISPER_LICENSE}",
                              "Primary Hugging Face, fallback GitHub fbdesignpro/voice-muffin-models"))
            for item in local.inputs:
                if item.result == "verified":
                    lines.append(f"Reusing {item.file.name}")
            lines.extend(source.url for file in asset.inputs for source in file.sources)
        if self.blocked:
            lines.append("Check available space and paths before retrying.")
        return "\n".join(lines)
