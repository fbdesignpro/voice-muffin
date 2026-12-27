# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import os
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    WHISPER_COMPUTE_TYPES,
    WHISPER_CUDA_ONLY_COMPUTE_TYPES,
    WhisperConfig,
)
from voice_muffin.devtools import whisper_benchmark, whisper_cuda_check
from voice_muffin.recognition import cuda_runtime


def _fake_site_packages(root: Path, components: tuple[str, ...]) -> Path:
    for component in components:
        (root / "nvidia" / component / cuda_runtime._LIBRARY_SUBDIR).mkdir(parents=True)
    return root


def test_cuda_only_compute_types_are_valid_only_with_cuda_device() -> None:
    assert WHISPER_CUDA_ONLY_COMPUTE_TYPES <= WHISPER_COMPUTE_TYPES
    for compute_type in sorted(WHISPER_CUDA_ONLY_COMPUTE_TYPES):
        with pytest.raises(ValueError, match="whisper.compute_type .* requires whisper.device"):
            WhisperConfig(device="cpu", compute_type=compute_type)
        assert WhisperConfig(device="cuda", compute_type=compute_type).device == "cuda"
    # CPU modes stay usable on CUDA so a single config can flip only the device.
    assert WhisperConfig(device="cuda", compute_type="int8").compute_type == "int8"


def test_runtime_directories_resolve_first_matching_site_packages(tmp_path: Path) -> None:
    first = _fake_site_packages(tmp_path / "first", ("cublas",))
    second = _fake_site_packages(tmp_path / "second", ("cublas", "cudnn"))

    found = cuda_runtime.nvidia_runtime_directories((first, second))

    assert found["cublas"].parent.parent.parent == first
    assert found["cudnn"].parent.parent.parent == second
    assert "cuda_nvrtc" not in found


def test_prepare_reports_missing_required_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "keep")
    site_packages = _fake_site_packages(tmp_path, ("cudnn", "cuda_nvrtc"))

    status = cuda_runtime.prepare_cuda_runtime((site_packages,))

    assert status.missing_components == ("cublas",)
    assert not status.complete
    assert [name for name, _path in status.component_dirs] == ["cudnn", "cuda_nvrtc"]


def test_prepare_with_nothing_installed_leaves_path_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "keep")

    status = cuda_runtime.prepare_cuda_runtime((tmp_path,))

    assert status.component_dirs == ()
    assert status.missing_components == ("cublas",)
    assert status.registered_on_path is False
    assert os.environ["PATH"] == "keep"


def test_prepare_prepends_windows_path_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cuda_runtime.sys, "platform", "win32")
    monkeypatch.setenv("PATH", "keep")
    site_packages = _fake_site_packages(tmp_path, ("cublas", "cudnn"))
    expected = [
        str(site_packages / "nvidia" / name / cuda_runtime._LIBRARY_SUBDIR)
        for name in ("cublas", "cudnn")
    ]

    first = cuda_runtime.prepare_cuda_runtime((site_packages,))
    second = cuda_runtime.prepare_cuda_runtime((site_packages,))

    assert first.complete and first.registered_on_path
    assert second.registered_on_path
    # The NVIDIA folders must precede any system CUDA install already on PATH,
    # and a repeated call must not grow PATH.
    assert os.environ["PATH"].split(os.pathsep) == [*expected, "keep"]


def test_prepare_on_linux_reports_but_does_not_register(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cuda_runtime.sys, "platform", "linux")
    monkeypatch.setenv("PATH", "keep")
    site_packages = _fake_site_packages(tmp_path, ("cublas", "cudnn"))

    status = cuda_runtime.prepare_cuda_runtime((site_packages,))

    assert status.complete
    assert status.registered_on_path is False
    assert os.environ["PATH"] == "keep"


def test_benchmark_device_flag_defaults_to_cpu_and_accepts_cuda() -> None:
    base = ["--audio-dir", "recordings", "--model-dir", "models/whisper/base.en"]
    assert whisper_benchmark._parse_args(base).device == "cpu"
    assert whisper_benchmark._parse_args([*base, "--device", "cuda"]).device == "cuda"
    with pytest.raises(SystemExit):
        whisper_benchmark._parse_args([*base, "--device", "metal"])


def test_benchmark_refuses_cuda_only_compute_types_on_cpu(tmp_path: Path) -> None:
    args = whisper_benchmark._parse_args(
        ["--audio-dir", str(tmp_path), "--model-dir", str(tmp_path), "--compute-type", "float16"]
    )
    with pytest.raises(ValueError, match="requires --device cuda"):
        whisper_benchmark.run_benchmark(args)


def test_cuda_check_report_without_ctranslate2(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_import(name: str) -> object:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr(whisper_cuda_check.importlib, "import_module", missing_import)
    status = cuda_runtime.CudaRuntimeStatus((), ("cublas", "cudnn"), False)

    report = whisper_cuda_check.collect_report(status)

    assert report["missing_components"] == ["cublas", "cudnn"]
    assert report["cuda_device_count"] is None
    assert "ctranslate2 import failed" in report["error"]


def test_cuda_check_main_fails_clearly_without_cuda(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeCTranslate2:
        @staticmethod
        def get_cuda_device_count() -> int:
            return 0

    monkeypatch.setattr(
        whisper_cuda_check.importlib, "import_module", lambda name: FakeCTranslate2()
    )
    monkeypatch.setattr(
        whisper_cuda_check,
        "prepare_cuda_runtime",
        lambda: cuda_runtime.CudaRuntimeStatus((), (), True),
    )

    assert whisper_cuda_check.main([]) == 2
    assert "cuda_device_count: 0" in capsys.readouterr().out


def test_probe_names_why_cuda_is_unavailable_and_accepts_a_complete_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    complete = _fake_site_packages(tmp_path / "complete", cuda_runtime.REQUIRED_NVIDIA_COMPONENTS)
    bare = tmp_path / "bare"
    bare.mkdir()

    def not_installed() -> int:
        raise ImportError("No module named 'ctranslate2'")

    def broken_driver() -> int:
        raise RuntimeError("driver crashed")

    cases = (
        (not_installed, complete, "not installed"),
        (broken_driver, complete, "driver crashed"),
        (lambda: 0, complete, "No NVIDIA GPU"),
        (lambda: 1, bare, "runtime wheels"),
    )
    for device_count, root, reason in cases:
        monkeypatch.setattr(cuda_runtime, "_cuda_device_count", device_count)
        result = cuda_runtime.probe_cuda_acceleration((root,))
        assert not result.available
        assert reason in result.detail

    monkeypatch.setattr(cuda_runtime, "_cuda_device_count", lambda: 1)
    assert cuda_runtime.probe_cuda_acceleration((complete,)).available
