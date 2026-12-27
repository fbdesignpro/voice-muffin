# Troubleshooting

Start with a blank Notepad document. Choose **Active**, click inside the
document and say **“hello world period”**. If text appears there, check
the settings and focus in the original app.

## No input

1. In **Home → Audio**, select your microphone. Choose **Refresh** if it
   isn't listed. Check the hardware mute switch and the Windows input level.
2. In Windows Settings, search for **Microphone privacy settings**. Allow
   microphone access for desktop apps.
3. In Voice Muffin, enable **Show input level**, select **Active** and
   speak. Check the meter under **Audio**. If it stays flat, test the
   input device in Windows Sound settings.
4. If the meter moves but words don't appear, close Show or Grid, check
   **Active** again and click in an editable field. See [microphone states](start.md#pause-or-finish).

## Wrong words or an unexpected command

Open **Debug** and find the last phrase in the recognition logs. Compare
what Voice Muffin heard with what you meant. Search **Commands** for a
matching shortcut, including any custom phrases. Check **Vocabulary** for
a replacement or a learned choice. For a repeated error, try
[“correct that”](editing.md#pick-a-correction).

Speak one command at a time if a chain fails. Only the commands marked
**Yes** in the [reference](commands.md) support chaining. If labels are
visible, say **“show off”** or **“grid off”** before dictating.

## Selection or spacing fails

Check **Debug → Context** for the focused app and the text it exposes.
Try a longer, unique phrase. If the app rewrote the last insertion, select
its actual text before saying “correct that”. Check **Applications** for
an **Exact** typing rule if spacing is missing.

In **Google Docs** and **Google Sheets**, check **Tools → Accessibility**.
Enable screen reader support (Ctrl+Alt+Z) and braille support (Ctrl+Alt+H)
if they're off. These shortcuts toggle the options. Check the menu before
pressing them. Braille support stays on for your Google account.

In **Google Sheets**, selecting a cell and dictating replaces its contents.
Finish editing the cell before using row or column commands.

## Missing click targets

An app can draw controls without exposing them to Windows. Try **“grid”**
and say the code beside the target. Use [directional adjustments](mouse.md#refine-the-position)
for a more precise click. For a stubborn scrolling pane, place the pointer
over the pane and say **“wheel down”**.

## GPU unavailable

Check the message under **Home → Model**. CPU recognition works without
an NVIDIA GPU. If a transfer stopped, check free space and the connection,
then choose **Retry**. Inspect **Debug → Downloads** and **Debug →
Acceleration** for transfer or test errors. Explicit model or device settings
in `settings.toml` can disable automatic selection. [Review the defaults](settings.md#nvidia-acceleration).

## Missing window or startup error

Look in the notification area near the Windows clock. Double-click the
muffin icon to restore the window. If the app is running but failed to
start recognition, choose **Active** to retry and check **Debug → Startup
details** for model paths or warnings.

For a launch failure, open `%LOCALAPPDATA%\Voice Muffin` in File Explorer
and look for `last-startup-error.txt`. For an unexpected exit, check
`gui-errors.log`, `gui-activity.jsonl` and `gui-faults.log`. You can also
use **Debug → Open log folder** while the app is running.

## Get help

[Ask on Discord](https://discord.gg/fbg5M6WEUu) or
[report a bug on GitHub](https://github.com/fbdesignpro/voice-muffin/issues).
Include your Voice Muffin and Windows versions, the target app, the exact
phrase, what you expected and what happened. Reproduce with sample text
and [review logs or screenshots](privacy.md) before sharing.
