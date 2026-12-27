# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from voice_muffin.core.model_catalog import BASE, SMALL
from voice_muffin.core.model_integrity import check_tree, plain
from voice_muffin.recognition.whisper_tokens import (
    load_faster_whisper,
    preflight_whisper_model,
)

KNOWN_WHISPER_MODELS = (
    "base.en",
    "small.en",
    "distil-small.en",
)
WHISPER_MODELS_ROOT = Path("models") / "whisper"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download one reviewed faster-whisper model into models/whisper."
    )
    parser.add_argument(
        "model_name",
        help="Model name: " + ", ".join(KNOWN_WHISPER_MODELS),
    )
    return parser.parse_args(argv)


def model_destination(
    model_name: str,
    *,
    models_root: Path = WHISPER_MODELS_ROOT,
) -> Path:
    if model_name not in KNOWN_WHISPER_MODELS:
        raise ValueError(
            f"Unknown Whisper model {model_name!r}; choose one of: "
            + ", ".join(KNOWN_WHISPER_MODELS)
        )
    root = plain(models_root).resolve()
    plain(root / model_name)
    destination = (root / model_name).resolve()
    # The fixed allowlist should already make traversal impossible; retain this
    # boundary check so future model-name additions cannot widen the write root.
    if destination.parent != root:
        raise ValueError("Whisper model destination must stay under models/whisper")
    return destination


def fetch_model(
    model_name: str,
    *,
    models_root: Path = WHISPER_MODELS_ROOT,
) -> Path:
    """Fetch or resume one allowlisted model and require its complete manifest."""

    destination = model_destination(model_name, models_root=models_root)
    asset = {"base.en": BASE, "small.en": SMALL}.get(model_name)
    if asset and destination.exists() and any(destination.iterdir()):
        try:
            check_tree(destination, asset.files, source=True)
        except (ValueError, OSError) as exc:
            raise ValueError(f"Conflicting model at {destination}, move it aside: {exc}") from exc
        return preflight_whisper_model(destination)
    if destination.exists():
        try:
            return preflight_whisper_model(destination)
        except FileNotFoundError:
            # A partial interrupted download is safe to resume in the same
            # fixed destination; the post-download preflight remains decisive.
            pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    faster_whisper = load_faster_whisper()
    download_model = getattr(faster_whisper, "download_model", None)
    if not callable(download_model):
        raise TypeError("installed faster-whisper does not expose download_model")
    if asset:
        download_model(asset.upstream.removeprefix("https://huggingface.co/"),
                       revision=asset.revision, output_dir=str(destination))
        preflight_whisper_model(destination)
        check_tree(destination, asset.files, source=True)
    else:
        download_model(model_name, output_dir=str(destination))
    return preflight_whisper_model(destination)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        destination = fetch_model(args.model_name)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"Whisper model ready: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
