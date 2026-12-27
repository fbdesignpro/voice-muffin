# Build Voice Muffin from source

For the Windows downloads, see [Install on Windows](README.md#install-on-windows).
These instructions run the app from a checkout. Building a distributable
installer is a separate step described in [Building Windows releases](RELEASING.md).

## Windows development environment

Use Git, a microphone and 64-bit Python 3.12 with the Windows Python launcher.
Release builds use Python 3.12.9. Setup downloads dependencies and models.
Run PowerShell commands from the repository root after cloning.

```powershell
git clone https://github.com/fbdesignpro/voice-muffin.git
Set-Location voice-muffin
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,whisper]"
```

### Compile the Windows extension

The optional native hook extension tracks changes to text context.
The Python context providers still work without it. Windows release builds
require the extension.

Install Visual Studio 2022 or later or its Build Tools. Import
[.vsconfig](.vsconfig) in Visual Studio Installer for the x64/x86 MSVC
tools, redistributables and Windows SDK. An editable install attempts
compilation automatically. To rebuild after installing the tools or changing
the C files, close the source GUI, then run the following commands.

```powershell
.\.venv\Scripts\python.exe setup.py build_ext --inplace --force
.\.venv\Scripts\python.exe -c "from voice_muffin.platform.windows import _hooks_native as hooks; print(hooks.__file__)"
```

The last command must print a path ending in `.pyd`. Check it even if the
build exited successfully, since an optional extension can fail to compile
without failing installation.

## Install speech models

1. Download [Vosk Small US English 0.15](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip).
   Extract it so `models\vosk\vosk-model-small-en-us-0.15\` directly contains
   `am`, `conf`, `graph` and `ivector`.
2. Verify the command model and fetch the default Whisper Base English
   dictation model.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.check_vosk_model
.\.venv\Scripts\python.exe -m voice_muffin.devtools.fetch_whisper_model base.en
```

The Whisper folder `models\whisper\base.en\` should contain `model.bin`,
`config.json`, `tokenizer.json` and a `vocabulary.*` file. The source defaults
are Whisper Base on CPU with int8. Source runs do not download missing
models on startup. **Debug → Startup details** lists the attempted paths
and missing components. The Vosk checker checks the working directory.

For sound-alike text selection, stage eSpeak NG and its pronunciation data.
Windows Installer may request elevation to extract the MSI locally.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.prepare_phonetics
```

See [phonetic selection](docs/phonetic-selection.md) for native library
discovery and Linux dependencies. For a different model, fetch `small.en`
with the same tool and set `quality_model = "whisper-small"` under `[models]`
in personal settings. The GUI uses the same managed NVIDIA downloads as
the Windows builds. For command-line tools, see the
[GPU setup guide](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/whisper-gpu-cuda-setup.md)
for the optional `whisper-cuda` extra and decoder check.

## Run and diagnose

```powershell
.\start-gui.bat --dry-run
```

This opens the GUI without sending keyboard or mouse input. Quit with
**Exit**, then run `.\start-gui.bat` for live use. Choose **Active** and
try the [Notepad exercise](manual/start.md#your-first-minute). To see
startup errors in a terminal or inspect the hidden Home diagnostics, run
the GUI directly.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.gui --config .\config\default.toml --show-home-diagnostics
```

For command development, try these separately. The first two don't need a
microphone. The last two run until interrupted with Ctrl+C.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.validate_packs
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "up five"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.list_audio_devices
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --transcribe-only
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands
```

`run_commands` defaults to dry-run. Add `--live` only on Windows with a
scratch target in focus. Use `--explain=detailed` to inspect decisions.
See the [developer tools reference](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/developer-tools.md) for context
fixtures, grammar inspection, recording controls and recognition diagnostics.

## Configuration and internals

- [Default settings](config/default.toml) define model paths, audio, command
  packs and text policies. The GUI overlays `%LOCALAPPDATA%\Voice Muffin\settings.toml`
  by key, replacing each supplied value as a whole. Use UTF-8 without a BOM.
  Exit the running instance and launch with `--no-user-settings` to
  bypass personal settings for one session. Check **Debug → Startup details**
  after changes. Relative GUI model paths search the profile first, then
  the checkout. Absolute paths are used directly.
- [Command packs](config/commands/) contain the spoken patterns, slots and
  actions. Default `single_only` commands must stand alone. Use `sequence_safe`
  for self-contained actions eligible for chaining. `alone_only` keeps
  a short standalone phrase out of sequence segmentation. Windows releases
  include only the packs selected by the release builder.
- [Architecture](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/architecture-overview.md)
  and [context capture](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/context.md)
  describe the audio pipeline, recognition, focus and surrounding text.
  A known noneditable target blocks insertion. Password classification is
  diagnostic only. Local diagnostics may contain exact speech and screen text.
- See [number formatting](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/number-formatting.md),
  [replacements](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/hard-replacements.md),
  [learned corrections](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/learned-corrections.md)
  and [keyboard statistics](https://github.com/fbdesignpro/voice-muffin/blob/main/docs/key-statistics.md)
  for reference material.

## Linux development

Capture, recognition and dry-run tools work on Linux with system PortAudio.
Live desktop control is Windows-only. macOS is untested. On Ubuntu or Debian
with Python 3.12 available, start in the checkout.

```bash
sudo apt-get update
sudo apt-get install libportaudio2
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev,whisper]"
.venv/bin/python -m voice_muffin.devtools.validate_packs
```

Use `.venv/bin/python` for the model and command-line examples above. If
PortAudio is missing, check the system library, microphone permissions and
the desktop audio service.

## Development checks

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe -m mypy --platform win32 src
.\.venv\Scripts\python.exe -m mypy --platform linux src
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_tests
```

The wrapper isolates temporary and cache directories and normally keeps
Windows GUI tests on a private desktop. Pass `--show-windows` to watch
them. For repeated concurrency checks use the following command.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_tests -m concurrency --count=20 --repeat-scope=session -x --timeout=30 --timeout-method=thread
```

## Preview the manual

Install the documentation tool separately from the app. Run the strict
build, then start the preview and open the local address printed in the
terminal. Stop it with Ctrl+C.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-docs.txt
.\.venv\Scripts\python.exe -m zensical build --clean --strict
.\.venv\Scripts\python.exe -m zensical serve
```

Edit the Markdown under `manual/` and navigation in `zensical.toml`.
Only `build/manual/` is deployable. See [Publishing the manual](RELEASING.md#publishing-the-manual).
