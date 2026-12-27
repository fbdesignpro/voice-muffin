# Getting started

You can write your first sentence with just a microphone, a Windows PC and
a blank document. Both Windows downloads include US English speech models
and work on the CPU without a network connection after download.

## Install Voice Muffin

Use **Windows 10 or 11 on an x64 processor with SSE 4.1**. Open
[GitHub Releases](https://github.com/fbdesignpro/voice-muffin/releases),
expand **Assets** and pick one download.

- **Installer** — Download `fbdesignpro.VoiceMuffin-win-Setup.exe` and
  run it as your usual Windows user. Use the Start menu shortcut to reopen
  Voice Muffin.
- **Portable ZIP** — Download `fbdesignpro.VoiceMuffin-win-Portable.zip`
  and extract the entire ZIP to a writable folder. Run `Voice Muffin.exe`
  at the top of that folder. Keep the other files in place.

Both versions keep [personal settings](privacy.md) in your Windows profile.
A portable copy on a USB drive leaves settings on the PC.

The welcome message opens automatically the first three times you start
Voice Muffin. Select **Got it** to close it.

On **Home**, look below **Settings** for **Documentation & feedback**.
Select **Reference sheet** for the [offline command guide](reference-sheet.html)
or **Manual** for the full online manual. You can also reopen **Welcome**,
check the version and license under **About**, or join **Discord** to ask a
question or share feedback.

## Check the microphone

1. On **Home**, choose your input device under **Audio**. Use **Refresh**
   if you just plugged it in.
2. Select **Active** under **Status**. Wait for recognition to start.
3. Enable **Show input level** under **Settings** and say a few words.
   Look for movement in the **Audio** meter. If the bar stays flat,
   [check the input](troubleshooting.md#no-input).

**Active** sends real keystrokes and clicks to your applications. Start with
a blank Notepad document and click inside it.

## Your first minute

Say the phrases separately. Pause after each one and watch the document.

| Say | Look in Notepad |
| --- | --- |
| “Meet me at the park period” | `Meet me at the park.` appears. |
| “Select park” | The word `park` is highlighted. |
| “Library” | The sentence becomes `Meet me at the library.` |
| “Maximize window” | Notepad fills the available desktop. |

If selection doesn't work in another app, it may expose less text to
Windows. Learn how to [edit with a selection](editing.md) or
[use keyboard shortcuts](windows.md).

## Pause or finish

| Control | What happens |
| --- | --- |
| **Active** | Dictation and commands are available. |
| **Sleep** or “go to sleep” | Ordinary speech is ignored. Voice Muffin still listens for “wake up”. |
| **Off** | Recognition stops. Click **Active** to resume. |
| **Exit** | Voice Muffin quits. |

Use **Ctrl+Alt+M** to toggle sleep and wake while recognition is running.
You can [change the shortcut](settings.md#sleep-and-wake-shortcut).
Saying **“microphone off”** puts Voice Muffin to sleep. Use the **Off**
button to stop recognition.

## Find the window again

Closing the window can leave Voice Muffin running in the notification area.
Check the hidden icons by the Windows clock. Double-click the muffin or
right-click it and choose **Show window**. The tray menu also offers
**Mic toggle**. Use **Exit** when you want to quit completely.

Next, try [speaking punctuation](dictation.md) or [clicking by number](mouse.md).
