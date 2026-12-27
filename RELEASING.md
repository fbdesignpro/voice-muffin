# Building Windows releases

## Build and validate locally

Follow [Build from source](BUILDING.md) first, including phonetics and native compilation.
Use the repository Python 3.12.9 venv, the Windows native-hook build
toolchain, .NET 8 or later, the prepared `build/phonetics/espeak-ng` stage,
and both downloaded trees at:

```text
models/vosk/vosk-model-small-en-us-0.15/
models/whisper/base.en/
```

Install the pinned release tools once, with source Voice Muffin closed only
for the editable dependency installation. The build itself can run alongside
the source GUI because it compiles the native extension in a private snapshot.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,whisper,release]"
dotnet tool install vpk --version 1.2.161 --tool-path .\build\release\tools
.\.venv\Scripts\python.exe -m voice_muffin.devtools.prepare_release_sources
.\.venv\Scripts\python.exe -m voice_muffin.devtools.build_ctranslate2_cpu
```

Configure [local signing](docs/windows-signing.md) before building an official
candidate. Run `.\build-release.ps1` to build. With a configured profile this
uses real signing operations even for development builds. To skip signing for
a development or fixture build use `.\build-release.ps1 -Unsigned`.

The packaged GUI uses the CPU-only CTranslate2 built from pinned sources.
A separate decoder uses the stock GPU runtime only after opt-in.
The installer and portable ZIP omit both optional wheels and Small.
`build_ctranslate2_cpu` needs the Visual Studio x64 C++ build tools, CMake and
Ninja. It writes the wheel to `build/release/ctranslate2-cpu/`. The release
build refuses any wheel that differs from the `ctranslate2_cpu_wheel` pin in
`packaging/windows/third-party-sources.json`. The developer venv keeps the
PyPI wheel.

The build checks the digest-pinned third-party source cache and takes its
unrenamed MSVC runtime and OpenMP DLLs from the installed Visual Studio x64
Redistributable component (see `.vsconfig`), never from unrelated program
directories. The Windows 10/11 system supplies UCRT and system debugging
DLLs. The packaged GUI uses the non-ASIO PortAudio backend and feeds PCM
arrays to faster-whisper. PyAV/FFmpeg and the optional Whisper ONNX VAD are
excluded. The development environment retains the upstream media-file decoder.
Repeat component and license review before changing the release-specific
dependency pins.

Hand-edit `__version__` in `src/voice_muffin/__init__.py`, commit the
matching notes in `packaging/windows/release-notes/X.Y.Z.md`, and use a
clean `vX.Y.Z` tag for an uploadable stable build. Missing/mismatched tags and
any dirty worktree (including untracked files) produce
`X.Y.Z-dev.<UTC stamp>` instead, offline and not uploadable. Builds do not
modify the version literal.

The release ships only the reviewed command packs. The builder verifies
the staged sources and model/DLL hashes, runs the actual
frozen verifier before and after packaging, and writes the exact receipt
path only when all checks pass. In `dist/release/<pack_version>/` look for:

- `fbdesignpro.VoiceMuffin-win-Setup.exe`
- `fbdesignpro.VoiceMuffin-win-Portable.zip`
- `fbdesignpro.VoiceMuffin-<pack_version>-full.nupkg` and a delta when there is a published base
- `releases.win.json`, `assets.win.json`, and `release-build.json`

A stable build requires local signing settings and verifies the previous
published full package before packing. It will not replace an existing
completed directory. Follow [Windows signing](docs/windows-signing.md) to
set up the publisher and verify the installer, portable ZIP and update package.
Keep `.signing/` private. A clean matching tag requires a signed build unless
it is a fixture.
Signing failures stop the build. The release summary shows **SIGNED** or
**UNSIGNED**. The signing and release tools run on the maintainer's computer.

## Verify and upload a draft

The default destination and baked update address are
`https://github.com/fbdesignpro/voice-muffin`. To use another repository, give
the same `--repo-url https://github.com/OWNER/REPO` to both commands. Push
the exact matching tag first and supply `GITHUB_TOKEN` in the environment.

```powershell
$Receipt = Read-Host 'Exact release-build.json path printed by the builder'
.\.venv\Scripts\python.exe -m voice_muffin.devtools.publish_release --receipt $Receipt
```

Before contacting GitHub, the publisher requires a signed candidate receipt,
checks the local tag and artifact digests, and verifies the actual timestamped
signatures against the configured publisher. It checks the remote tag commit
and prior release, creates a draft only, and reads the actual draft back.
It does not publish or overwrite an existing release. Open the reported
draft URL and check the notes and files. When they are right, publish the
draft on GitHub. Installed copies then offer the new version as an update.

## Publishing the manual

The user manual and the Windows release have independent workflows. Pushes to
main and pull requests touching the manual build it without publishing.

1. [Preview the manual](BUILDING.md#preview-the-manual). Check search and
   navigation, and confirm `build/manual/` contains only the public manual.
2. When ready to publish publicly, select **Settings → Pages → Build and
   deployment → Source → GitHub Actions** in the destination repository.
   Confirm its GitHub plan supports Pages. Restrict the `github-pages`
   environment to `main`. Even a site built from a private repository can
   be public.
3. In **Actions → User manual → Run workflow**, choose `main` and check
   **Publish the manual to GitHub Pages**. Leave it unchecked for a build
   without deployment.
4. Open the URL reported by the deploy job. For this repository the expected
   address is `https://fbdesignpro.github.io/voice-muffin/`. Check a search
   for “correct that”, a nested page and the mobile menu.
5. Only after the site works, change the manual links in the README to
   the verified Pages URL. Map `manual/index.md` to the site root and
   `manual/start.md` to `start/`, preserving any section fragments.
   Keep the source and release guides on GitHub. Check both Windows assets
   on GitHub Releases before announcing the download.
