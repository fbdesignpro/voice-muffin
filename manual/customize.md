# Macros, vocabulary and apps

Give a repeated task a short phrase, teach a name with an unusual spelling
or use different typing rules in a terminal and a word processor.

## Macros

To make **“add signature”** insert a sign-off, open **Commands → Macros**.

1. Choose **Add macro**. Under **Spoken phrases**, type `add signature`
   and press Enter.
2. Select the **Type text** step, choose **Edit**, enter `Best wishes, Sam`
   in **Text** and choose **OK**.
3. Choose **Save new macro**, then **Apply changes**.
4. Click in a blank document and say **“add signature”**. You should see
   `Best wishes, Sam`.

Use **Add** under the steps to combine keystrokes, text, pauses, clicks
and scrolling. Use **Record** in a key field to capture a shortcut. You
can limit a command to one app or give it different steps in different
apps. Try each version in a scratch document first.

### Choose the right command type

| Tab in Commands | Use it to… |
| --- | --- |
| **Macros** | Send a sequence of keyboard, text or mouse actions. |
| **Built-in actions** | Give another phrase to an action such as opening Grid or selecting text. |
| **Formatters** | Join words into a single identifier with your chosen separator and capitalization. |

Search for a phrase before adding it. Square brackets mark optional words,
parentheses group alternatives and angle brackets mark parameters. For
example, `next [page]` accepts both “next” and “next page”. Check warnings
about overlaps or unfamiliar words. Spell and acronym phrases are reserved.

**Apply changes** activates saved edits. Closing the manager also applies
pending changes. **Disable** and **Enable** take effect immediately.
Use **Restore default** to undo changes to a built-in command.

## Vocabulary

Choose **Vocabulary** to manage how words sound and how they appear.

- **Custom vocabulary** helps a term appear among correction choices.
  Choose **Add word**, enter `PyTorch` as the written form and choose
  **Save new word**. Select it, enter `pie torch` under pronunciations,
  choose **Add sounds like** and **Save changes**.
- **Literal replacements** always substitute a particular spoken form.
  Choose **Add literal**, enter `ZEBRA-7` as the written form, add
  `project zebra` as a spoken form and choose **Save new literal**.
  Use a distinctive phrase that you rarely mean literally.
- **Punctuation** controls spoken symbols and how they join to the words
  on either side. Search for an existing entry before adding a new one.
  After saving a new symbol, choose **Apply changes** to use it in dictation.
- **Learned corrections** lets you review choices made with
  [“correct that”](editing.md#pick-a-correction). Disable a learned
  association if it keeps offering the wrong spelling.

Use categories to keep related words together. Save edits before switching
tabs. If the manager offers **Apply changes**, use it to activate the saved
version.

## Applications

In **Applications → Application settings**, choose an existing entry or add
one. Match the program name without `.exe`, a distinctive part of the window
title, or both. If you supply both, both must match.

- Choose **Smart** for prose and **Exact** when extra spaces and capitals
  would get in the way. Visual Studio and Windows Terminal use Exact by default.
- Turn on grid-cell entry for an app where typing should replace the selected
  cell. Google Sheets already has this behavior.
- Add a note to remind yourself of an app-specific setting. Check **Home**
  for warnings when the app is active.

You can disable a built-in entry or restore its defaults.

## Window nicknames

1. Bring the window you want to name to the front.
2. Say **“remember application name”**. Check the app and title in the prompt.
3. Say **“switch to mail”**, substituting your preferred name. Say **“confirm”**
   to keep it or **“cancel”** to leave without saving.
4. From another app, say **“switch to mail”** to return to that open window.

Use **Applications → “Switch to” overrides** to rename or delete a nickname,
or choose **Add from open window**. If the recognizer doesn't know a word in
a typed name, choose simpler words.
