# Privacy and local data

Voice Muffin recognizes your speech **on your computer**. The included
models work offline. You can disconnect after downloading Voice Muffin
and still dictate, navigate and click. No Voice Muffin account is required.

## What the app can read

Voice Muffin uses microphone audio for commands and dictation. It can
read window titles, accessible controls, your selection and the text near
your cursor to find a phrase, check an edit or place a space. These operations
run locally. When Voice Muffin types into another app, that app's own
storage, sync and sharing settings apply.

**Password fields receive the same handling as other text fields.** The
app can report that a field is a password field, but this does not prevent
reading text, sending input or displaying information in diagnostics.
Use **Exit** before working with sensitive material if you want Voice Muffin
completely closed. Check the notification area if you only closed the window.

## Microphone and recordings

- **Active** recognizes dictation and commands.
- **Sleep** still listens for wake phrases. Saying “stop listening” or
  “microphone off” also selects Sleep.
- **Off** stops recognition. **Exit** closes Voice Muffin.

Saving microphone recordings and detailed per-utterance event logs is
off by default. The **Debug** view can still show exact recognized words,
window details and text from your document. Local activity and error logs
can exist even when detailed logging is off. Review anything you share.

## When Voice Muffin connects

| Feature | Connection and controls |
| --- | --- |
| Automatic updates | Installed and portable builds contact GitHub Releases at startup and every 12 hours. Clear **Home → Settings → Check for updates** to disable these checks. |
| Manual updates | **Updates… → Check now** checks independently. Choosing **Download** retrieves the package. |
| GPU and model downloads | Optional files can come from PyPI, Hugging Face or GitHub. Review the download offer before accepting. Recognition continues to run locally. |

For offline use, keep the bundled CPU models and disable automatic checks.
The documentation, support links and third-party apps you choose to open
have their own network behavior.

## Find your data

Paste `%LOCALAPPDATA%\Voice Muffin` into the File Explorer address bar.
Both installed and portable copies use this profile. These are the default
locations. Some folders appear only after you use a feature.

| File or folder | What it contains |
| --- | --- |
| `settings.toml`, `gui-preferences.json` | Personal settings and window preferences |
| `usage-stats.json` | Daily usage totals, including keystrokes sent |
| `commands`, `applications` | Custom commands, text in macros, app settings and window nicknames |
| `lexicon`, `transcription` | Personal words, replacements, learned corrections and punctuation |
| `models`, `runtimes` | Additional speech models and GPU components |
| `gui-activity.jsonl`, `gui-errors.log`, `gui-faults.log` | Local activity, error and crash reports |

Choosing a correction can save heard and chosen words plus surrounding
words in `lexicon\corrections.json`. Correction diagnostics can also be
written to `lexicon\corrections-debug.jsonl`. To turn off that diagnostic
file, set `debug_log = false` under `[lexicon.learning]` in your
[personal settings](settings.md#personal-settings-file). This setting
doesn't clear learned choices.

## Uninstall or remove personal data

Back up custom vocabulary and macros you want to keep before deleting data.
Windows Settings uninstall keeps personal data. To remove it as part of
uninstalling, open the installed app's **Home → Settings → Uninstall Voice
Muffin…**. Both options start unchecked.

- **Delete my Voice Muffin data** removes personal settings, vocabulary,
  corrections, macros, app rules, punctuation, usage statistics and GUI logs.
- **Delete downloaded models and GPU runtime** removes the files Voice
  Muffin manages, including partial downloads. Models you added manually
  stay in place.

Close any other running copies if the data is in use. Check the dialog
for any external data folders that will be kept.

For a portable copy, exit Voice Muffin and remove its extracted application
folder. The Windows profile remains. Check whether another copy uses the
same profile before removing any of its files.
