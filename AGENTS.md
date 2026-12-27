# AGENTS.md

## About Voice Muffin

Voice Muffin is an open source application for controlling a computer and
dictating by voice. It runs on Windows today. Keep platform-specific code
behind the existing backends so that other systems stay possible.

- Project name: Voice Muffin
- Repository and distribution name: `voice-muffin`
- Python import name: `voice_muffin`

One audio source feeds a fast local command recognizer and a slower
recognizer for longer dictation. The [architecture overview](docs/architecture-overview.md)
explains the parts. [Build from source](BUILDING.md) covers the setup.

## Core design decision: password signals are observe-only

Password detection (`focus.is_password` and any per-provider password
classification) is recorded in snapshots, events and evidence, and shown in
diagnostics. No code path may use it to block context capture, redact or hide
text, refuse execution or suppress records. `is_password=True` and
`is_password=None` (unknown) must behave exactly like `False`. Editability
checks such as `known_noneditable` are separate and still apply.

## Local diagnostics show exact text

Developer tools and local diagnostic output show the recognized, rendered and
read-back text as it is, so that a mismatch can be diagnosed. The
[privacy page](manual/privacy.md) tells users what logs can contain.

## Checks

Use the repository's Python 3.12 virtual environment. Run these after a
code change:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy --platform win32 src
.\.venv\Scripts\python.exe -m mypy --platform linux src
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_tests
```

Keep the formatting of surrounding code. Do not run a bulk formatter such as
`ruff format` or Black.
