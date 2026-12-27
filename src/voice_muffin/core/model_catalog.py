# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pinned launch payloads. Only a private frozen snapshot changes SMALL_FIXTURE."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import PureWindowsPath
from types import MappingProxyType
from urllib.parse import urlsplit

SMALL_FIXTURE = False
MIRROR = "https://github.com/fbdesignpro/voice-muffin-models/releases/download/whisper-small-en-v1"
SMALL_DEFAULT = "models/whisper/small.en"
PORTS = (18411, 18412)


@dataclass(frozen=True, slots=True)
class Source:
    service: str
    url: str


@dataclass(frozen=True, slots=True)
class File:
    name: str
    size: int
    sha256: str
    sources: tuple[Source, ...] = ()

    def pin(self) -> tuple[str, int, str]:
        return self.name, self.size, self.sha256


@dataclass(frozen=True, slots=True)
class Member:
    path: str
    installed: File


@dataclass(frozen=True, slots=True)
class Disclosure:
    publisher: str
    page: str
    terms: str
    terms_url: str
    terms_revision: str
    attribution: str
    summary: str


@dataclass(frozen=True, slots=True)
class Archive:
    version: str
    file: File
    members: tuple[Member, ...]
    tags: tuple[str, str, str] | None = None
    disclosure: Disclosure | None = None


@dataclass(frozen=True, slots=True)
class Asset:
    id: str
    kind: str
    publisher: str
    upstream: str
    revision: str
    license: str
    attribution: str
    delivery: str
    destination: str
    files: tuple[File, ...]
    archives: tuple[Archive, ...] = ()
    terms_revision: str = "MIT-1"

    @property
    def inputs(self) -> tuple[File, ...]:
        if self.delivery == "pypi":
            return tuple(a.file for a in self.archives)
        return self.files

    def identity_record(self) -> str:
        # Delivery hosts can change without invalidating already verified content.
        data = (self.id, self.revision, self.destination, [f.pin() for f in self.files],
                [(a.version, a.file.pin(), a.tags,
                  [(m.path, m.installed.pin()) for m in a.members]) for a in self.archives])
        return json.dumps(data, separators=(",", ":"))

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.identity_record().encode()).hexdigest()


def safe_name(name: str) -> None:
    # Use Windows rules even for a release audited on Linux.
    for part in name.split("/"):
        if (not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                or re.search(r'[<>:"\\|?*\x00-\x1f]', part)):
            raise ValueError(f"unsafe path: {name!r}")


def unique_paths(names: list[str]) -> None:
    seen: set[str] = set()
    for name in names:
        safe_name(name)
        key = name.casefold()
        if any(k == key or k.startswith(key + "/") or key.startswith(k + "/") for k in seen):
            raise ValueError(f"path collision: {name}")
        seen.add(key)


def _validate_file(file: File) -> None:
    safe_name(file.name)
    if (type(file.size) is not int or file.size <= 0
            or not re.fullmatch("[a-f0-9]{64}", file.sha256)):
        raise ValueError(f"invalid pin: {file.name}")


def small_sources(asset: Asset, name: str, fixture: bool) -> tuple[Source, ...]:
    urls = (f"{asset.upstream}/resolve/{asset.revision}/{name}", f"{MIRROR}/{name}")
    if fixture:
        urls = (f"http://127.0.0.1:{PORTS[0]}/{name}", f"http://127.0.0.1:{PORTS[1]}/{name}")
    return Source("huggingface", urls[0]), Source("github", urls[1])


def validate_catalog(assets: tuple[Asset, ...], *, fixture: bool = False) -> None:
    unique_paths([a.id for a in assets])
    unique_paths([a.destination for a in assets])
    for asset in assets:
        unique_paths([f.name for f in asset.files])
        unique_paths([a.file.name for a in asset.archives])
        if (not asset.files or urlsplit(asset.upstream).scheme != "https"
                or not urlsplit(asset.upstream).hostname or "@" in urlsplit(asset.upstream).netloc):
            raise ValueError(f"invalid asset: {asset.id}")
        for file in asset.files:
            _validate_file(file)
            expected = small_sources(asset, file.name, fixture) if asset.delivery == "download" else ()
            if file.sources != expected:
                raise ValueError(f"invalid source order or URL: {file.name}")
        if asset.delivery == "download":
            if (asset.id != "whisper-small" or asset.archives
                    or asset.upstream != "https://huggingface.co/Systran/faster-whisper-small.en"
                    or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", f.name) for f in asset.files)
                    or not re.fullmatch("[a-f0-9]{40}", asset.revision)
                    or asset.destination != "models/.managed/small"):
                raise ValueError("invalid Small policy")
        elif asset.delivery == "pypi":
            if (asset.identity != GPU_RUNTIME.identity or asset.kind != "runtime"
                    or asset.publisher != GPU_RUNTIME.publisher or asset.license != GPU_RUNTIME.license
                    or asset.upstream != GPU_RUNTIME.upstream or len(asset.archives) != 2
                    or asset.attribution != " ".join(a.disclosure.attribution
                                                     for a in asset.archives if a.disclosure)
                    or urlsplit(asset.upstream).netloc != "pypi.org"
                    or asset.destination != "runtimes/.managed/gpu"):
                raise ValueError("expected paired runtime wheels")
            for wheel, expected_wheel in zip(asset.archives, GPU_RUNTIME.archives, strict=True):
                info = wheel.disclosure
                if (not info or not expected_wheel.disclosure
                        or info.publisher != expected_wheel.disclosure.publisher
                        or info.page != expected_wheel.disclosure.page
                        or wheel.file.sources != expected_wheel.file.sources
                        or not info.terms_url.startswith("https://")
                        or not all(t.strip() for t in (info.terms, info.terms_revision,
                                                       info.attribution, info.summary))):
                    raise ValueError("missing or invalid wheel disclosure")
        elif (asset.delivery != "bundled" or asset.id not in ("vosk-small", "whisper-base")
              or len(asset.archives) != int(asset.id == "vosk-small")):
            raise ValueError("invalid bundle policy")
        if (asset.id == "whisper-base" and (
                asset.upstream != "https://huggingface.co/Systran/faster-whisper-base.en"
                or not re.fullmatch("[a-f0-9]{40}", asset.revision))):
            raise ValueError("invalid Base revision or source")
        if asset.archives and tuple(m.installed for a in asset.archives for m in a.members) != asset.files:
            raise ValueError("archive inventory differs")
        for archive in asset.archives:
            _validate_file(archive.file)
            unique_paths([m.path for m in archive.members])
            name = archive.file.name
            if not archive.members or "/" in name or not archive.version:
                raise ValueError("invalid archive")
            if asset.delivery == "bundled":
                if (archive.tags or archive.file.sources
                        or asset.upstream != f"https://alphacephei.com/vosk/models/{name}"
                        or any(m.path != f"{name.removesuffix('.zip')}/{m.installed.name}"
                               for m in archive.members)
                        or archive.version != asset.revision):
                    raise ValueError("invalid audit archive")
                continue
            tags = archive.tags
            sources = archive.file.sources
            if (not tags or len(tags) != 3 or not all(tags) or len(sources) != 1
                    or sources[0].service != "pypi"
                    or not name.endswith(f"-{archive.version}-{'-'.join(tags)}.whl")):
                raise ValueError("invalid wheel tags or source")
            url = urlsplit(sources[0].url)
            if (url.scheme != "https" or url.netloc != "files.pythonhosted.org"
                    or url.query or url.fragment or not url.path.endswith("/" + name)):
                raise ValueError("wheel source must be pinned to PyPI")


_VOSK_FILES = (
    File("am/final.mdl", 15962575, "75370a0137f9daf8f469dedd7daa4513ae7a621f03240c6e512e2b50b656a7b6"),
    File("conf/mfcc.conf", 131, "1e2228006d01d805ad1c267fee9f79709ca87ac51bd82b0e3f5c69ba543f0fc4"),
    File("conf/model.conf", 290, "8f14cb1eeb07c762c371db648c6be688d347236155ca0f64fb13b6567a8ce81f"),
    File("graph/disambig_tid.int", 102, "9ad87cc166d0998f08f758f47a6223a120dfffcbee805c4849c3aa5e6bb3c0fc"),
    File("graph/Gr.fst", 24013795, "023c8b7e30704a9e37765c635c252e608a02f361235bf94abdcf2a5225d85b20"),
    File("graph/HCLr.fst", 22416994, "5caafba3081e1646545ac6bff0dd7a318e53dcbdc86f237909ce1d2ac1293d34"),
    File("graph/phones/word_boundary.int", 1761, "da199d9c991e0e84681ddbb34627b915b26302d50a8fdaa23c51e2bc3a50b5c3"),
    File("ivector/final.dubm", 168048, "8c5d7dd69d2122313baaf19f61f35dd3fa18b70c62ac0687e311e1c46e6daca7"),
    File("ivector/final.ie", 8288887, "3f37faf90c375b9e4740b569398b5829ed9cc07d19be6d441f72c3b71d7efcc6"),
    File("ivector/final.mat", 44975, "ddd83586dc5f928cda8738b922c85ffe38fc789cb5f9151a712ca12f37265382"),
    File("ivector/global_cmvn.stats", 1080, "33be09afcc80059847a275c3d043b51f1ab954c7c2438ddbbf4745e8ba144ff9"),
    File("ivector/online_cmvn.conf", 95, "a2f3571754b64297cb7efb2e7ca3df61995c5a45fcbb97188f90613552bb2dfe"),
    File("ivector/splice.conf", 35, "9f0c5f7c82d18eaf25d8bce470efa9f7741f88411fe428774bc0a9bb69a24756"),
    File("README", 199, "c0cf286e4f7783306c5f6469b37db69228fb16803b03cae661edb2d7bba64ebb"),
)
_ROOT = "vosk-model-small-en-us-0.15"
VOSK = Asset(
    "vosk-small", "immediate", "Alpha Cephei", f"https://alphacephei.com/vosk/models/{_ROOT}.zip",
    "0.15", "Apache-2.0", "Alpha Cephei Vosk English", "bundled", f"models/vosk/{_ROOT}",
    _VOSK_FILES, (Archive("0.15", File(f"{_ROOT}.zip", 41205931,
        "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"),
        tuple(Member(f"{_ROOT}/{f.name}", f) for f in _VOSK_FILES)),),
)
_SHARED = (
    File("tokenizer.json", 2128466, "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
    File("vocabulary.txt", 422309, "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
)
_CREDIT = "OpenAI Whisper, Copyright (c) 2022 OpenAI. Converted by Systran."
BASE = Asset(
    "whisper-base", "quality", "Systran", "https://huggingface.co/Systran/faster-whisper-base.en",
    "3d3d5dee26484f91867d81cb899cfcf72b96be6c", "MIT", _CREDIT, "bundled",
    "models/whisper/base.en", (
        File("model.bin", 145216508, "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"),
        *_SHARED,
        File("config.json", 2227, "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb"),
    ),
)
_SMALL = Asset(
    "whisper-small", "quality", "Systran", "https://huggingface.co/Systran/faster-whisper-small.en",
    "d1d751a5f8271d482d14ca55d9e2deeebbae577f", "MIT", _CREDIT, "download",
    "models/.managed/small", (
        File("model.bin", 483545366, "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
        *_SHARED,
        File("config.json", 2657, "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"),
    ),
)
SMALL = replace(_SMALL, files=tuple(
    replace(f, sources=small_sources(_SMALL, f.name, SMALL_FIXTURE)) for f in _SMALL.files
))
BUNDLED = (VOSK, BASE)

_CT2_FILES = (
    File("ctranslate2/__init__.py", 1618,
         "c8537afefbb7d78f1d0f4865627cba1c88962d91be9d6179fa36e0c1f463b157"),
    File("ctranslate2/_ext.cp312-win_amd64.pyd", 715776,
         "54f7b558c231e5d8fe60bddcb65b33dcc340d8c7db5aa36ad4094ca54772d91d"),
    File("ctranslate2/ctranslate2.dll", 59294720,
         "a26134c47079896fc046317a3aea22a64df6b63b8c51272748cd2cc406d8d668"),
    File("ctranslate2/extensions.py", 21940,
         "90336dd07f4abdf3427373eb446cdf923f4592f9daf388b63b963eadabfa5245"),
    File("ctranslate2/libiomp5md.dll", 1614192,
         "982233366b0afcda1e0f55a0b134097e35b779613f54ddb69e685e6cd06b755f"),
    File("ctranslate2/logging.py", 1221,
         "3fd7af1ddc6e331fe21efc098c401212afa3e74eb61fae0f979f9f263c44b879"),
    File("ctranslate2/version.py", 53,
         "e21c3092ffcd6d6daa23f9d61576bc9ca2616969a2bfe2627aca8b13fea0b75c"),
    File("ctranslate2/converters/__init__.py", 507,
         "b9f6237177f6b0ae1f89701453ab482725a636e2e32857ff287dc658b5dee25b"),
    File("ctranslate2/converters/converter.py", 3601,
         "4246fc3462cb9a0a8c4fa1d9905abad73c1bc72ab736559c6b12d9e80a7e60e4"),
    File("ctranslate2/converters/eole_ct2.py", 12623,
         "b115ef3daae4f55fb8ba65e93313ee25541e90c2ecb72359ef1363c8016d86f8"),
    File("ctranslate2/converters/fairseq.py", 13457,
         "a2cb46678011565c20abd3f1ab21ea6c9bca40f72dec32a59df50cd491ebcdcd"),
    File("ctranslate2/converters/marian.py", 11274,
         "d7fecfdc46c80cf39dc896ed6ff2e9f8b0813c16fd03c13d3a1ce8c85c136fae"),
    File("ctranslate2/converters/openai_gpt2.py", 3304,
         "d6b5ca3366544591d646fe17675df97cf9155a9338ad31beabb551ece0fa77e0"),
    File("ctranslate2/converters/opennmt_py.py", 13852,
         "e85302c7da8612dd90125f6f2569f246be252698aee93862e702aaa61cf4ced2"),
    File("ctranslate2/converters/opennmt_tf.py", 16222,
         "b81469db0cf9c6b89241c03f7344b47a463bc2ce91a515ffd0429e31174cefeb"),
    File("ctranslate2/converters/opus_mt.py", 1254,
         "e4a6cf693881861a2b3f33294ee8087c827c4a072a1df2546c9ad628137e0e3b"),
    File("ctranslate2/converters/transformers.py", 166438,
         "9c14e83359657e5d17d529f2ea38eecc00824ebed01e79b0cd78403dd49fc5a6"),
    File("ctranslate2/converters/utils.py", 3817,
         "c3b346dfd971fbd74e74be7b3aa2954dd0bffe8a64b8ff110028354cb9542703"),
    File("ctranslate2/models/__init__.py", 497,
         "e77a7df2e7a6b6ebd53f3f312bbfcb6ce841894249bbe73e35d98e1c981d5eeb"),
    File("ctranslate2/specs/__init__.py", 653,
         "f4669bb52c9ccf39d8aa2a944ba5ef50b8bca50dffdd1351a205e86c63f41bcd"),
    File("ctranslate2/specs/attention_spec.py", 3791,
         "9cd4852cdde6680e79c9d3fe6480318aa545537ded3c088720a3838575fac5b7"),
    File("ctranslate2/specs/common_spec.py", 1608,
         "7eb7930e140ccb93d8a1f06b8a3e3f14382b2a890c600a5648f2290126489497"),
    File("ctranslate2/specs/model_spec.py", 25736,
         "6ad0806330c4233c89d5309ac8519956eb47a9259ad70c3ebdb6743a2209aa1f"),
    File("ctranslate2/specs/transformer_spec.py", 34894,
         "2e6b2188da435db2e0a65b48009fc6eab9af679c3d1b89cae7f98044f1b7d7cc"),
    File("ctranslate2/specs/wav2vec2_spec.py", 2106,
         "3484ecb8eb9fd85e5b535f9a5e2b7cf9612d595f5f1f612aec0efce7b532621a"),
    File("ctranslate2/specs/wav2vec2bert_spec.py", 3529,
         "520b6c2560bd98c809edb9f84ffc60d6e5cad2ba80e3ef6d4f628c19580f2a7c"),
    File("ctranslate2/specs/whisper_spec.py", 2447,
         "fef9b5b1ce723a8c0e2788b2bdcc4c5eb82df9470b26b653f0eb4fb1c5177104"),
)
_CT2_NAME = "ctranslate2-4.8.1-cp312-cp312-win_amd64.whl"
_CT2 = Archive(
    "4.8.1", File(_CT2_NAME, 19220789,
        "49f96e861b57301f0b76a082109bde2cac8204a6b4fedc870883008271e82251",
        (Source("pypi", "https://files.pythonhosted.org/packages/"
            "c0/82/0a5f7f2b03b4e10aacb3146715724e1b96bb993cc7d199be28c9825aa120/"
            + _CT2_NAME),)),
    tuple(Member(f.name, f) for f in _CT2_FILES),
    ('cp312', 'cp312', 'win_amd64'),
    Disclosure(
        "OpenNMT", "https://pypi.org/project/ctranslate2/4.8.1/",
        "MIT (CTranslate2), third-party terms including Intel OpenMP",
        "https://github.com/OpenNMT/CTranslate2/blob/v4.8.1/LICENSE",
        "4.8.1-1", "CTranslate2 by OpenNMT, includes Intel OpenMP.",
        "Initial offer for the Windows CUDA inference engine.",
    ),
)

_CUBLAS_FILES = (
    File("nvidia/cublas/bin/cublas64_12.dll", 102518272,
         "52ce5ba0ec5327d39be6021f0f9362d2ed4d64d7206f9b5afc06398d827b8e82"),
    File("nvidia/cublas/bin/cublasLt64_12.dll", 668673536,
         "71705a7cf0923f4ab034d0d2620bbfc989ff669ac3d79f868b7a7c597ca559c5"),
)
_CUBLAS_NAME = "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl"
_CUBLAS = Archive(
    "12.9.2.10", File(_CUBLAS_NAME, 553162896,
        "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
        (Source("pypi", "https://files.pythonhosted.org/packages/"
            "20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
            + _CUBLAS_NAME),)),
    tuple(Member(f.name, f) for f in _CUBLAS_FILES),
    ('py3', 'none', 'win_amd64'),
    Disclosure(
        "NVIDIA", "https://pypi.org/project/nvidia-cublas-cu12/12.9.2.10/",
        "NVIDIA CUDA Toolkit EULA and supplement (proprietary)",
        "https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html",
        "12.9.2.10-1", "NVIDIA cuBLAS, copyright NVIDIA Corporation.",
        "Initial offer for the NVIDIA matrix libraries.",
    ),
)

_WHEELS = (_CT2, _CUBLAS)
GPU_RUNTIME = Asset(
    "gpu-runtime", "runtime", "OpenNMT and NVIDIA", "https://pypi.org/",
    "ctranslate2-4.8.1+cublas-12.9.2.10", "See individual wheel terms",
    " ".join(a.disclosure.attribution for a in _WHEELS if a.disclosure),
    "pypi", "runtimes/.managed/gpu", _CT2_FILES + _CUBLAS_FILES, _WHEELS,
)
CATALOG = MappingProxyType({a.id: a for a in (*BUNDLED, SMALL, GPU_RUNTIME)})
validate_catalog(tuple(CATALOG.values()), fixture=SMALL_FIXTURE)
