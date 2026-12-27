# Voice Muffin Windows release

This Windows x64 application includes Python, Vosk Small, Whisper Base.en
(CPU/int8), eSpeak NG and the required fonts. No Python or model download is
needed on the destination. Windows 10/11 and SSE 4.1 are intended.
The packaged app processes microphone audio with the WASAPI-capable PortAudio
DLL and PCM Whisper inference; the optional ASIO and media-file codec stacks
are not included. The Windows OS supplies its own system DLLs.

## Install or run portable

- Run `fbdesignpro.VoiceMuffin-win-Setup.exe` as the standard user. Use the
  desktop or Start menu **Voice Muffin** shortcut to open the app.
- Alternatively, extract the entire portable ZIP to a **separate writable
  folder** and double-click `Voice Muffin.exe` at the root. Do not run it
  from inside the ZIP or a read-only share.
- The real executable is `current\VoiceMuffin.exe`. Keep `current`,
  `Update.exe` and the root launcher together. Do not delete the installed
  `packages` folder; updates can use its full package as a delta base.

On **Home**, choose **? Reference sheet** below **Settings** to open the voice
command guide in your browser. It works offline.

Select **ACTIVE** on HOME after loading. MODEL shows the active model and device.
On a supported NVIDIA system, **Enable enhanced recognition** offers
optional runtime and Whisper Small downloads. Review the terms and space
estimate before accepting. Commands and dictation pause during each model
switch. **Turn off acceleration** retains the verified downloads. Use
**DEBUG → Downloads** and **DEBUG → Acceleration** to inspect failures.
General model selection stays disabled. The header
shows `pack_version` and DEBUG shows the UTC date beside RECOGNITION LOGS.

## Personal data and removal

Personal stores are under `%LOCALAPPDATA%\Voice Muffin`, separate from the
installed application. Reopening an installed shortcut shows the existing
window. Use **EXIT** or the tray Exit action to quit. Windows Settings →
Apps → Installed apps → Voice Muffin → Uninstall retains personal data.
The installed app also has **HOME → SETTINGS → Uninstall Voice Muffin…**,
where you can separately choose **Delete my Voice Muffin data** and
**Delete downloaded models and GPU runtime**. Both start unchecked.
Manual models, unrelated files and externally configured stores remain. Portable and source copies have no uninstall action. If removal
fails, inspect the named report under
`%LOCALAPPDATA%\Voice Muffin Uninstall Reports`.

## Offline verification

Run the following from a terminal, substituting the absolute path to the
actual binary. The report must be outside the installation/extraction.

```powershell
$Exe = "C:\Portable App Tests\Voice Muffin\current\VoiceMuffin.exe"
$Report = Join-Path $env:TEMP ("vm-verify-" + [guid]::NewGuid() + ".json")
$Check = Start-Process -FilePath $Exe -ArgumentList ('--verify-bundle "{0}"' -f $Report) -Wait -PassThru
$Result = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
"exit=$($Check.ExitCode) success=$($Result.success) bundle_root=$($Result.bundle_root)"
$Result.checks | Select-Object name,status,error
```

Expect `exit=0 success=True` and ten passing named checks including `velopack`,
`native_hooks`, `phonetics`, and `models_and_command_packs`. Verification
does not open the GUI or microphone or run Velopack startup, uses isolated
personal stores, and loads and decodes with the CPU Whisper model.

Normal startup writes a font diagnostic to
`%LOCALAPPDATA%\Voice Muffin\gui-fonts.log`; an early failure can write its
traceback to `last-startup-error.txt` there.

`BUILD-INFO.json` (schema `voice-muffin.release-build.v1`) records source
version, packed version, exact commit/tag/dirty state, UTC build time, target,
tool versions, update address, and configuration/model/phonetics hashes.
Copyright (C) 2026 Francois Bertrand (fbdesignpro). Voice Muffin's original
code is licensed under GPL-3.0-or-later; the complete GPLv3 text is
in `LICENSE` beside `VoiceMuffin.exe` and in `sources/voice-muffin.zip`.
Bundled third-party works retain their respective licenses. Retain license
notices, `sources` (including `sources/third-party`), and the phonetics source archives.
A local unsigned build may display Windows warnings. Only circulate public
releases after their license, component inventory and disclosure review.
