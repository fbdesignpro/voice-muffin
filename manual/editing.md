# Editing and corrections

To change “Bring coffee.” to “Bring fresh coffee.”, say **“cursor before
coffee”**, pause and say **“fresh”**. In editors that expose nearby text,
Voice Muffin supplies the space.

## Move the cursor by words

Say **“law”** to jump left one word and **“righty”** to jump right one
word. Add a number to repeat either move. **“Law two”** works like
**“left two words”** and **“righty three”** works like **“right three words”**.

For example, put the cursor just before **coffee** in “Bring fresh coffee
today”. Say **“law”** to move before **fresh**. Say **“righty two”** from
there to land before **today**. Your editor decides where each word begins.

To highlight words as you move, say **“shift left two words”** or
**“shift right three words”**.

## Find a word or phrase

| Say | Result |
| --- | --- |
| “Select coffee” | Highlight the word so your next dictation can replace it. |
| “Select text all” | Look for the word “all”. “Select all” by itself selects the whole document. |
| “Cursor before fresh coffee” | Move to the start of the phrase. |
| “Cursor after coffee” | Move just past the word. |

Use a longer, distinctive phrase if a word appears more than once. Keep
the editor in focus until the selection appears. An app can allow typing
without giving Voice Muffin enough information to locate a phrase. In that
case, try **“shift left two words”** at the end of the phrase.

## What does “that” mean?

If you highlight text, “that” means your selection, even if you typed it
by hand. Otherwise it means what you just dictated, as long as the cursor
is still beside the original text in the same window.

Voice Muffin checks that the most recent insertion still matches. If the
app has changed the spelling, capitalization or quotes, select the application's
actual text by hand and try again. A failed check leaves the document alone.

| Say | Effect on `fresh coffee` |
| --- | --- |
| `select that` | Highlight the phrase. |
| `cap that`, `capitalize that` | `Fresh Coffee`, preserving punctuation and spacing |
| `upper that`, `all caps that`, `uppercase that` | `FRESH COFFEE` |
| `lower that`, `no caps that`, `lowercase that` | `fresh coffee` |
| `quote that` | Put quotes around the phrase. |
| `snake that` | `fresh_coffee` |
| `kebab that` | `fresh-coffee` |
| `camel that` | `freshCoffee` |
| `pascal that` | `FreshCoffee` |
| `title that` | `Fresh Coffee`, rebuilding the words with spaces |
| `delete that`, `scratch that` | Remove the whole phrase. |
| `correct that` | Offer alternative words when available. |

Say each of these commands on its own. **“Delete”** sends the Delete key.
**“Delete that”** targets the selection or the whole last insertion.

## Pick a correction

1. Select a word or phrase, or leave the cursor after your dictation.
   Say **“correct that”**.
2. Look above the text for alternatives. Say the displayed letter for a
   choice or click it. You can pick words in several columns.
3. Say **“done”** or click **Done** to apply the choices together. If the
   labels you want are C and F, you can say **“C F done”** in one breath.

Pick a different label in the same column to switch choices. Repeat a picked
label to clear it. Say **“cancel”** to leave the text untouched. The chooser
can close if you wait too long or change the target. If you see a numbered
list instead, say **“choose”** followed by the displayed number or click a row.

## Improve future suggestions

Voice Muffin can offer custom vocabulary, homophones, alternate spellings
and similar-sounding words. For more possibilities, narrow the selection
to one or two words. A choice can help in similar contexts later. Review
the history under **Vocabulary → Learned corrections**.

If the right option never appears, select the phrase and dictate a replacement,
or [add the term to your vocabulary](customize.md#vocabulary).
