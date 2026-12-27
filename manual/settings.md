# Settings and performance

Most controls are on **Home**. Changes to the microphone, window and
recognition preferences belong to your Windows profile.

## Audio

Choose a microphone in **Audio**. Use **Refresh** after plugging in a headset.
If a session is running, pause your work before changing devices. Enable
**Settings → Show input level**, return to **Active** and speak at your
normal volume to check the level meter.

**Actual volume** shows the Windows input setting. Set **Desired volume**
for the level you want. If another program keeps changing the level,
enable **Watch volume and keep at level**. This changes the Windows device
volume and can affect other apps using that microphone.

## Startup and window

- **Always on top** keeps the main window above other windows.
- **Auto start** starts recognition when Voice Muffin opens. Windows sign-in
  startup is separate.
- **Home** shows usage statistics including audio usage and keystrokes sent.
  Shortcuts can count several keys for a single command.

## Sleep and wake shortcut

Go to **Home → Settings → More settings**. Click the shortcut and press
a combination of Ctrl, Alt, Shift or Win with a letter, digit or F1–F24.
Select **Save**. **Reset to default** restores Ctrl+Alt+M. Look under
**Sleep** for the registered shortcut. If another program owns it,
try a different combination.

## Overlay colors

In **More settings**, choose independent colors for Grid labels and Show
badges. Try a contrasting color for the backgrounds you use most. Select
**Save** and say **“show”** or **“grid”** in the target app to check it.
Use **Default** to restore the configured appearance.

## NVIDIA acceleration

Windows downloads start with **Whisper Base** on the CPU. Vosk handles
quick commands locally. You can keep using this setup offline. Check
**Home → Model** for the current recognition model and device.

On a compatible NVIDIA PC, select **GPU-enhanced recognition** in **Model**.

1. Review the components, licenses, sources and disk space. The first
   download can total about 1.06 GB. Decline the offer to keep your
   current setup, or accept to start.
2. Continue working during the download. Commands and dictation pause
   briefly while **Initializing recognition model** is on screen.
3. Check **Model** after the tests. Voice Muffin tries Base on the GPU
   before Whisper Small. If Small fails, it tries to keep a working Base
   model available.

**Cancel** stops a transfer. **Retry** checks existing files before offering
another download. Clear **GPU-enhanced recognition** to return to CPU
recognition with the default setup. Downloaded files remain on disk.
If the checkbox is unavailable, see [troubleshooting](troubleshooting.md#gpu-unavailable).

## Updates

Installed and portable copies check GitHub at startup and every 12 hours.
Clear **Home → Settings → Check for updates** to stop automatic checks.
**Updates… → Check now** still works.

Open the update notice beside the version, review the changes and choose
**Download**. Save your work, then choose **Restart and update**. **Later**
leaves a completed update ready for the next launch, even if you turn off
automatic checks. Updates keep your [personal data](privacy.md).

## Personal settings file

Most people can use the controls above. For advanced overrides, put only
the settings you want to change in `%LOCALAPPDATA%\Voice Muffin\settings.toml`.
Save as UTF-8 without a byte-order mark and restart. For example, to use
the numbered correction list instead of columns, add this setting to the
file. If the section already exists, add just the second line under it.

```toml
[lexicon.chooser]
column_view = false
```

Remove an override to follow the shipped value again. A malformed personal
file causes a warning and a fallback to the shipped settings. Repair the
file and restart before saving more changes.
