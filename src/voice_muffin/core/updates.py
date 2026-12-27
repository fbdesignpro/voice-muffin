# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Application updates, independent of the model downloader and recognition sessions."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from voice_muffin.release_identity import PACK_ID, UPDATE_URL, is_pack_version


@dataclass(frozen=True)
class UpdateOffer:
    version: str
    full_bytes: int
    notes: str
    delta_bytes: int = 0
    pending: bool = False


class UpdateService(Protocol):
    source: str
    current: str

    def check(self) -> UpdateOffer | None: ...
    def download(self, offer: UpdateOffer, progress: Callable[[int], None]) -> UpdateOffer: ...
    def restart(self, offer: UpdateOffer) -> None: ...


@dataclass(frozen=True)
class Unavailable:
    reason: str


class VelopackUpdates:
    """Retain the SDK's exact check result until the user approves that download."""

    def __init__(self, manager: Any, source: str, restart_args: Sequence[str]) -> None:
        if manager.get_app_id() != PACK_ID:
            raise ValueError("Unexpected Velopack application identity")
        self.current: str = manager.get_current_version()
        self.source = source
        self._manager = manager
        self._args = list(restart_args)
        self._info: Any = None
        self._offer: UpdateOffer | None = None

    def _describe(self, asset: Any, *, pending: bool = False) -> UpdateOffer:
        if (asset.PackageId != PACK_ID or asset.Type != "Full"
                or not is_pack_version(asset.Version) or asset.Version == self.current):
            raise ValueError(f"Unexpected update package: {asset.FileName}")
        return UpdateOffer(asset.Version, asset.Size, asset.NotesMarkdown, pending=pending)

    def check(self) -> UpdateOffer | None:
        # A completed download is usable offline and must not be superseded by a check.
        pending = self._manager.get_update_pending_restart()
        if pending is not None:
            self._offer = self._describe(pending, pending=True)
            return self._offer
        info = self._manager.check_for_updates()
        offer = None
        if info is not None:
            if info.IsDowngrade:
                raise ValueError("Refusing Velopack downgrade")
            offer = replace(self._describe(info.TargetFullRelease),
                            delta_bytes=sum(d.Size for d in info.DeltasToTarget))
        self._info, self._offer = info, offer
        return offer

    def download(self, offer: UpdateOffer, progress: Callable[[int], None]) -> UpdateOffer:
        if offer != self._offer or offer.pending or self._info is None:
            raise ValueError("The update offer changed. Check again.")
        self._manager.download_updates(self._info, progress)
        # Progress can hit 100 before Velopack finishes reconstructing the full package.
        self._pending(offer)
        self._offer = replace(offer, pending=True)
        return self._offer

    def _pending(self, offer: UpdateOffer) -> Any:
        asset = self._manager.get_update_pending_restart()
        if asset is None or self._describe(asset).version != offer.version:
            raise ValueError(f"Expected a downloaded update for {offer.version}. Check again.")
        return asset

    def restart(self, offer: UpdateOffer) -> None:
        if offer != self._offer or not offer.pending:
            raise ValueError("The requested update is not ready")
        # Let Tk and the installed instance election unwind normally before replacement.
        self._manager.wait_exit_then_apply_updates(
            self._pending(offer), restart=True, restart_args=self._args,
        )


def application_updates(
    folder: Path | None, restart_args: Sequence[str],
) -> UpdateService | Unavailable:
    """Use the layout already validated by the frozen entry point. Never probe source runs."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return Unavailable("Updates require the Windows installer or portable ZIP.")
    from voice_muffin.platform.windows.install_layout import active_layout

    if active_layout is None or active_layout.kind not in {"installed", "portable"}:
        return Unavailable("This folder is not a Velopack installation.")
    try:
        sdk = importlib.import_module("velopack")
        if folder is not None:
            # The rehearsal switch is a local folder only. Never accept another web feed.
            if not folder.is_absolute() or folder.drive.startswith("\\\\"):
                raise ValueError("The update source must be an absolute local folder.")
            path = folder.resolve(strict=True)
            if path.drive.startswith("\\\\") or not path.is_dir():
                raise ValueError(f"Invalid local update folder: {path}")
            source = str(path)
            manager = sdk.UpdateManager(source)
        else:
            source = UPDATE_URL
            manager = sdk.UpdateManager(sdk.GithubSource(source))
        return VelopackUpdates(manager, source, restart_args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return Unavailable(f"{type(exc).__name__}: {exc}")
