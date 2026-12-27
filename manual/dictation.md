# Dictation

Click where you want to write and speak naturally. Say **“I'll bring coffee
comma tea and milk period”** to write **I'll bring coffee, tea and milk.**
Pause between thoughts. Voice Muffin types each passage after you pause.

## Smart spacing and capitals

When an app exposes nearby text, Voice Muffin uses it to decide whether to
add spaces and start a sentence with a capital. In these examples, ∣ marks
the cursor.

| Before | Say | After |
| --- | --- | --- |
| Bring ∣coffee. | “fresh” | Bring fresh coffee. |
| I'll be there.∣ | “see you soon” | I'll be there. See you soon |
| See you ∣ | “tomorrow” | See you tomorrow |

If you mainly type code or commands, choose **Exact** typing for that
[application](customize.md#applications). This skips automatic boundary
spacing and sentence capitalization. Spoken punctuation and explicit
formatting still work.

## Punctuation and line breaks

| Say | Type |
| --- | --- |
| `comma`, `period`, `question mark`, `exclamation mark` | `,` `.` `?` `!` |
| `colon`, `semicolon` | `:` `;` |
| `open quote`, `close quote` | A pair of double quotes around your words |
| `open paren`, `close paren` | `(` and `)` |
| `open bracket`, `close bracket` | `[` and `]` |
| `dot`, `slash`, `hyphen`, `underscore` | `.` `/` `-` `_` joined to nearby text |
| `tilde`, `ampersand`, `pound sign` | `~` `&` `#` |
| `percent sign`, `dollar sign` | `%` `$` |
| `space bar`, `spacebar` | A space |
| `new line`, `newline` | A line break inside dictation, or Enter when spoken alone |

Use **“dot”** inside an address and **“period”** at the end of a sentence.
For example, say “visit example dot com period”. For a single symbol on
its own, try [“press hyphen” or “press at”](commands.md#keyboard).

## Formatting as you speak

You can say these phrases in the middle of a sentence. A one-time instruction
waits for the next applicable word or number. An ongoing setting stays in
effect across pauses until you change it.

| Say | Effect |
| --- | --- |
| `cap` | Capitalize the next word's first letter. |
| `caps on` | Start each word with a capital. |
| `all caps` | Uppercase the next word. |
| `all caps on` | Keep typing in uppercase. |
| `no caps` | Lowercase the next word. |
| `no caps on` | Keep typing in lowercase. |
| `caps off`, `all caps off`, `no caps off` | Clear ongoing capitalization and return to normal. |
| `no space` | Omit the next automatic space. The recognizer may also hear `now space`. |
| `numeral` | Request digits for the next number. |
| `literal` | Keep the following word or numeric phrase as words. |

Say **“bring all caps extra bags”** to write `Bring EXTRA bags`.
Say **“warning all caps on”**, pause, then say **“wet paint”** to write
`WET PAINT` after the warning. Say **“caps off”** before continuing.

For words you already typed, see [“all caps that”](editing.md).

## Numbers

Say “minus twelve”, “three point zero five” or “twenty twenty six” for
`-12`, `3.05` or `2026`. Voice Muffin recognizes whole numbers through
999,999,999, decimals with up to twelve fractional digits and common year
readings. By default, small whole numbers below ten stay in words.
Say **“literal twenty five”** to keep the words **twenty five**.
Use **“numeral four”** for an explicit digit. The words “number” and “numbers”
are ordinary dictation.

For a long code with leading zeroes, spell the individual digits. Spell out
unusual fractions or scientific notation if the app doesn't produce the
format you need.

## Spell a name or acronym

Say **“spell cap juliet alpha yankee”** to insert `Jay`. You can use letter
names, NATO words such as “alpha” and “x ray”, digit words and supported
symbols. Say “cap” before a letter for a single capital.

For `ATR`, say **“acronym alpha tango romeo”**, **“spell all caps a t r”**
or **“all caps spell a t r”**. These leave the ongoing capitalization setting
alone. Spell up to 64 items at a time. Spelling inserts characters directly,
so add a space separately when you need one. If a sequence is rejected,
try a shorter group of letters.

For terms you use often, [teach Voice Muffin the spelling](customize.md).
