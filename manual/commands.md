# Command reference

Keep the [illustrated reference sheet](reference-sheet.html) handy for everyday commands.

These are the built-in US English phrases in the Windows downloads. Open
**Commands** to check your own additions, changes and disabled entries.

**How to read a phrase**  
Say the words in the first column. Replace `<n>` with a number from 1 to
99, `<phrase>` with text in the document and `<target>` with an open
window's name. Square brackets mean optional. Choose one of the words in
parentheses separated by a slash. For example, `left [<n>] (word / words)`
accepts “left word” and “left three words”.

**Chain** marks commands you can say together in one breath, as in
**“up five paste bold enter”**. Combine up to eight actions by default.
Say the other commands separately. A missing count means one except for
wheel and scroll.

## Microphone

| Say | Action |
| --- | --- |
| `go to sleep`, `stop listening`, `microphone off` | Sleep while listening for wake commands. |
| `wake up`, `listen to me` | Return from Sleep to Active. |

Use **Home → Off** to stop recognition. [Learn the microphone states](start.md#pause-or-finish).

## Windows and tabs

| Say | Action | Chain |
| --- | --- | --- |
| `switch [<n>]` | Alt+Tab, for example “switch two” | Yes |
| `swap [<n>]` | Next tab with Ctrl+Tab | Yes |
| `re swap [<n>]` | Previous tab with Ctrl+Shift+Tab | Yes |
| `switch to <target>`, `switched <target>`, `switch two <target>` | Bring an open window forward, e.g. “switch to Notepad” | |
| `remember application name` | [Name this window](customize.md#window-nicknames) | |
| `maximize window` | Maximize | |
| `minimize window` | Minimize | |
| `restore window` | Restore the window size | |
| `close window` | Alt+F4 | |

## Navigation

Say **“law”** to move left one word or **“righty”** to move right one word.
Add a count for a longer jump. **“Law three”** and **“left three words”**
both move back three words.

| Say | Action | Chain |
| --- | --- | --- |
| `law [<n>]`, `left [<n>] (word / words)` | Move left by words | Yes |
| `righty [<n>]`, `right [<n>] (word / words)` | Move right by words | Yes |
| `up [<n>]`, `down [<n>]` | Vertical arrows | Yes |
| `left [<n>]`, `right [<n>]` | Horizontal arrows | Yes |
| `home`, `end`, `endo` | Home or End | Yes |
| `page up [<n>]`, `page down [<n>]` | Page through the document | Yes |
| `<chord> [<n>]` | Ctrl, Shift or both with arrows, Home, End, Page Up or Page Down. Try “control shift right two”. | Yes |
| `shift left [<n>] (word / words)`, `shift right [<n>] (word / words)` | Select by words | Yes |
| `escape` | Esc | Yes |
| `save doc` | Ctrl+S | Yes |
| `file open` | Alt+F, then O | |
| `alt up` | Alt+Up, often the parent folder | |
| `go to <n>` | Ctrl+G, number, Enter. Try “go to ten” in an editor with a Go To dialog. | |

## Keyboard

| Say | Action |
| --- | --- |
| `press <keys>` | A key or shortcut, e.g. “press control shift s” |
| `<function_key> [repeat <n>]` | F1–F24 with optional modifiers. Try “control F five” or “F ten repeat three”. |
| `press <symbol>` | Insert one of the symbols below, e.g. “press at sign”. |
| `[hold] shift`, `[hold] control` | Hold the modifier for subsequent input. |

A held modifier can change the meaning of a click or wheel action. To clear
a stuck modifier, press and release the corresponding physical key.

| Symbol | Names after “press” |
| --- | --- |
| `@` | at, at sign |
| `#` | hash, pound, hash sign, pound sign, number sign |
| `_` | underscore |
| `-` | dash, hyphen |
| `.` | dot, period |
| `/` | slash |
| `\` | backslash, back slash |
| `+` | plus |
| `*` | star, asterisk |
| `:` | colon |
| `;` | semicolon |
| `=` | equals |

## Editing shortcuts

| Say | Action | Chain |
| --- | --- | --- |
| `undo [<n>]`, `redo [<n>]` | Ctrl+Z or Ctrl+Y | Yes |
| `copy`, `cut`, `paste` | Ctrl+C, Ctrl+X or Ctrl+V | Yes |
| `paste text only` | Ctrl+Shift+V in apps that support it | |
| `duplicate <n>` | Copy and paste the specified number of times | |
| `select all` | Ctrl+A | Yes |
| `find` | Ctrl+F | |
| `bold`, `underline` | Ctrl+B or Ctrl+U | Yes |
| `bullet point`, `format bullet` | Ctrl+Shift+8 | Yes |
| `space [<n>]` | Space | Yes |
| `enter [<n>]`, `new line [<n>]`, `newline [<n>]` | Enter | Yes |
| `tab [<n>]`, `shift tab [<n>]` | Next or previous field | Yes |
| `del [<n>]`, `delete [<n>]` | Delete key | Yes |
| `back [<n>]` | Backspace | Yes |
| `del [<n>] (word / words)`, `del (word / words) [<n>]` | Ctrl+Delete, e.g. “del two words” | Yes |
| `delete [<n> / this] (line / lines)` | Home, Shift+Down, Delete. Try “delete this line”. | |
| `control o` | Ctrl+O | |

## Selection and dictation

| Say | Action |
| --- | --- |
| `select <phrase>`, `select text <phrase>` | Highlight words, e.g. “select fresh coffee”. |
| `cursor before <phrase>`, `cursor at <phrase>`, `insert at <phrase>`, `insert before <phrase>` | Move before the words. |
| `cursor after <phrase>`, `insert after <phrase>` | Move past the words. |
| `select that` | Select the last insertion or keep the current selection. |
| `correct that` | [Pick alternatives](editing.md#pick-a-correction). |
| `cap that`, `capitalize that` | Capitalize each word in place. |
| `upper that`, `all caps that`, `uppercase that` | Uppercase |
| `lower that`, `no caps that`, `lowercase that` | Lowercase |
| `quote that` | Surround with quotes. |
| `snake that`, `kebab that` | `fresh_coffee` or `fresh-coffee` |
| `camel that`, `pascal that` | `freshCoffee` or `FreshCoffee` |
| `title that` | Rebuild as `Fresh Coffee`. |
| `delete that`, `scratch that` | Delete the selected text or last insertion. |
| `spell <characters>` | Spell letters, digits and symbols, e.g. “spell cap juliet alpha yankee”. |
| `acronym <characters>`, `spell all caps <characters>`, `all caps spell <characters>` | Uppercase spelling, e.g. “acronym a t r”. |

See [how “that” works](editing.md) and the [dictation instructions](dictation.md#formatting-as-you-speak)
for one-time and ongoing formatting, literal words, punctuation and numbers.

## Mouse and overlays

| Say | Action |
| --- | --- |
| `click`, `left click` | Left-click at the pointer. |
| `double click` | Click twice. |
| `right click`, `write click` | Right-click. |
| `middle click` | Press the middle button. |
| `wheel up [<n>]`, `wheel down [<n>]` | Wheel at the pointer, three notches by default. |
| `wheel up full`, `wheel down full` | Wheel 99 notches. |
| `scroll up [<n>]`, `scroll down [<n>]` | Center the pointer on the active window and wheel, three notches by default. |
| `scroll up full`, `scroll down full` | Center and wheel 99 notches. |
| `show`, `show on`, `show off` | Show numbered controls for one click, keep showing them or close. |
| `grid`, `grid on`, `grid off` | Toggle the one-click grid, keep it open or close. |

With labels visible, say a number or grid code. Try “right click two” in
Show or “move see twelve” for C12 in Grid. See [overlay controls](mouse.md)
for directions, modifiers, repeated clicks and navigation with labels up.

## Google Sheets

Say these from the cell grid. They replace the current selection. Use a
count on either side of the noun, for example **“insert three rows”**.

| Say | Action |
| --- | --- |
| `insert [<n>] (row / rows)`, `insert (row / rows) [<n>]` | Insert above. |
| `delete [<n>] (row / rows)`, `delete (row / rows) [<n>]` | Delete from the current row. |
| `insert [<n>] (column / columns)`, `insert (column / columns) [<n>]` | Insert to the left. |
| `delete [<n>] (column / columns)`, `delete (column / columns) [<n>]` | Delete from the current column. |
