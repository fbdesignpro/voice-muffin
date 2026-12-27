# Voice Muffin:<br> World-class voice control and dictation for&nbsp;Windows

Do more in Windows with just your voice, **completely free**. Type, edit,
click and switch apps with no limits on dictation or voice commands.
Voice Muffin is **open source** and recognizes speech **offline on your PC**.

[**Download for Windows**](https://github.com/fbdesignpro/voice-muffin/releases) ·
[Install guide](#install-on-windows) ·
[User manual](manual/index.md) ·
[Reference sheet (PDF)](output/pdf/Voice-Muffin-Reference-Sheet.pdf) ·
[Discord](https://discord.gg/fbg5M6WEUu)

![“Bring coffee period” writes “Bring coffee.” “Scroll down” moves down the page. “Click 5” clicks the button labeled 5. In a spreadsheet, “Cut up five paste bold enter” moves Total from A10 to A5, makes it bold and selects A6.](manual/assets/voice-examples.svg)

## Everyday voice control

- **Dictate and edit.** Turn “Bring coffee.” into “Bring fresh coffee.”
  Voice Muffin handles spaces and capitals in supported apps.
- **Get around hands-free.** Switch apps, jump between browser tabs and
  scroll through long articles.
- **Click by number.** Say “show” to number the buttons, then “click five”
  to choose button 5. Use the grid to click anywhere else.
- **Make it yours.** Teach Voice Muffin tricky names, chain shortcuts or
  set up “add signature” to type your email sign-off.

## Install on Windows

You'll need a microphone and a **Windows 10 or 11 x64** PC with SSE 4.1
support. The installer includes **US English** speech models. You don't
need Python, a dedicated GPU or a separate model download.

1. On [GitHub Releases](https://github.com/fbdesignpro/voice-muffin/releases),
   expand **Assets** and download **`fbdesignpro.VoiceMuffin-win-Setup.exe`**.
2. Run the installer as your usual Windows user. Open **Voice Muffin** from
   the Start menu if it hasn't already opened.
3. On **Home**, check your microphone under **Audio** and choose **Active**.
   Try the [first-minute guide](manual/start.md#your-first-minute) in a blank Notepad document.

**Prefer a portable copy?** Extract the entire
`fbdesignpro.VoiceMuffin-win-Portable.zip` into a writable folder and open
`Voice Muffin.exe`. Keep the files together.

## Explore the project

- **Using Voice Muffin** · [Customization](manual/customize.md) · [Command reference](manual/commands.md) · [Optional NVIDIA acceleration](manual/settings.md#nvidia-acceleration)
- **Help and feedback** · [Troubleshooting](manual/troubleshooting.md) · [Join us on Discord](https://discord.gg/fbg5M6WEUu) · [Report a bug](https://github.com/fbdesignpro/voice-muffin/issues)
- **Development** · [Run from source](BUILDING.md) · [Build a Windows release](RELEASING.md)

Voice Muffin processes your speech and nearby text locally. Update checks
and optional downloads use the internet. Logs can include text from password
fields, so review them before sharing. [More about privacy](manual/privacy.md)

## License

Copyright © 2026 Francois Bertrand (fbdesignpro).

Voice Muffin's original code is free software under the
[GNU General Public License, version 3 or later](LICENSE) (`GPL-3.0-or-later`).
You may use, modify and redistribute it under those terms. It comes without warranty.

Third-party components, models and fonts retain their own licenses. Windows
builds include notices and corresponding source archives for Voice Muffin,
eSpeak NG and Phonemizer. The FrequencyWords-derived files
`word-frequencies.en-US.txt` and `sound-alikes.en-US.txt` retain CC BY-SA 4.0.
See their attribution headers and the
[data license notice](packaging/windows/notices/FrequencyWords/NOTICE.txt).
