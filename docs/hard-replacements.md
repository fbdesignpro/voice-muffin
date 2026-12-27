# Hard replacements

A **hard replacement** turns an exact spelled phrase into one written target.
`et cetera` becomes `etc.`; `three d` becomes `3D`. The set of these phrases is
the **replacement catalog**.

The word *vocabulary* is reserved for a different, phonetic feature and is
never used for hard replacements. The GUI's Vocabulary Manager edits both, on
separate tabs. The interface calls hard replacements **literal replacements**,
and the shipped entries **built-in**; diagnostics and the developer tools keep
the names `hard_replacement` and `shipped`.

## Authoring a catalog

The shipped catalog is the directory `config/transcription/replacements/`, one
YAML file per category. `programming.en-US.yaml`:

```yaml
schema_version: 1
locale: en-US
category: { id: programming, label: Programming }
replacements:
  three_d:
    forms: ["three d", "3 d", "3d"]
    written: "3D"
    capitalization: literal
```

- `category` declares the file's category. The filename is for people; an
  entry's identity is its own id, unique across every file of the directory.
- The key is a stable id (`[a-z][a-z0-9_]*`) used in diagnostics.
- `forms` are the spellings that match. Matching is case-folded, so one form
  covers every casing of it.
- `written` is the exact text inserted, including its own spaces and
  punctuation.
- `capitalization` is `normal` or `literal`; see below.
- `join_left` and `join_right` are optional (`policy` or `join`); see
  [Joining](#joining).

A form may not be claimed by two entries **of the same layer**, even when both
share a written target; the catalog refuses to load rather than choose
silently. Forms and written targets are inline text only: no tabs, line breaks,
or control characters.

`locale` must agree with `directives.locale`. Point `transcription`'s
`replacements_dir` at your own directory to replace the shipped catalog; the two
are never merged. **An existing empty directory is the supported way to disable
hard replacements** — there is no separate enable switch. A missing directory is
an error, so a mistyped path cannot disable them by accident. Form and entry
limits bound the whole catalog, never one file.

Categories are organization only. They affect no match, priority, or shadowing,
and moving an entry to another file changes no digest.

## The user layer

A second catalog lives in your per-user lexicon folder as `replacements.json`
— the same entry shape in JSON, plus a `categories` mapping of your own
categories and a `category` on every entry. An entry may use General, one of
your categories, or a shipped category, which you reference without redeclaring
it. The same document holds your changes to the built-in entries
([below](#changing-a-built-in-entry)). Edit it on the Vocabulary Manager's
**Literal replacements** tab, or with
`voice_muffin.devtools.lexicon` (see the
[developer-tools reference](developer-tools.md)):

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon add --store replacements --id ur_voice_muffin --written "Voice Muffin" --form "voice muffin"
```

What matches is the **effective catalog**: the shipped entries plus yours. Both
layers are matched in one leftmost-longest pass, so the longest form at a
position wins whichever layer it came from; neither layer outranks the other.

**An edit takes effect on the next utterance.** The store travels with each
render rather than with the process configuration, so nothing needs a restart.
One utterance always renders from one immutable snapshot, so an edit made
mid-utterance belongs to the next one.

Entry ids are per-layer, so your entry may reuse a shipped id. Diagnostics name
the layer beside the id, and the applied transform reads
`replacement:user:<id>` rather than `replacement:<id>`.

The `[lexicon] enabled` setting does **not** govern this layer; it scopes to
the phonetic custom vocabulary. As with the shipped catalog, an empty store is
how you turn the user layer off.

### Changing a built-in entry

In the Vocabulary Manager you edit a built-in entry like one of your own. The
installed catalog is never written; `replacements.json` records the change, and
its three sections are always present:

```json
{
  "overrides": {
    "three_d": {
      "forms": ["three d"],
      "written": "3-D",
      "capitalization": "literal",
      "join_left": "policy",
      "join_right": "policy"
    }
  },
  "disabled": ["et_cetera"],
  "builtin_categories": {"three_d": "abbreviations"}
}
```

- An **override** replaces the whole entry, forms included, under the same id. A
  form you remove no longer matches anything. Its decisions keep the layer
  `shipped` and the built-in id. Its forms may not collide with another built-in
  entry's; the save is refused.
- A **disabled** entry matches nothing. Its override is kept for when you enable
  it again.
- **`builtin_categories`** says where a built-in entry is listed. It is apart from
  the override because moving an entry changes nothing about matching.
- **Restore default** removes all three. Editing an entry back to its default
  removes the override too.

The list shows the state as `Built-in`, `Built-in (customized)`, or `Built-in
(disabled)`. A built-in entry cannot be deleted. The `LexiconChanged` event lists
the ids as `customized_builtins` and `disabled_builtins`, and `devtools.lexicon
validate` and `list` print them as **Changed Built-in Replacements**.

A change to an entry this version does not have, because an update removed it, is
skipped and kept in the file in case the entry returns. The rest of the document
works as usual. The manager's problem list offers **Remove that change**.

### Shadowing

When one of your forms case-folds equal to a shipped form, yours **shadows**
it. Shadowing is per form, not per entry: a shipped entry that loses one form
keeps matching on its others, and only an entry that loses every form stops
matching altogether.

Shadowing is legitimate, so it is reported rather than refused.
`devtools.lexicon validate` prints a **Shadowed Shipped Forms** table naming the
form and both entry ids, and the `LexiconChanged` event carries the same list. In
the Vocabulary Manager your entry's status is `Overrides built-in`, and the
built-in one's is, for example, `Built-in (1 of 2 overridden)`. Deleting your
entry restores every form it had taken over. A form that a built-in entry no
longer has, because you removed it or disabled the entry, is not shadowed.

## Joining

`join_left` and `join_right` control the spacing beside a written target, using
the same vocabulary and the same machinery as spoken punctuation:

- `policy` (the default) leaves the target spaced like ordinary text.
- `join` removes the whitespace on that side.

A join applies inside the utterance and at its edges. With
`join_left: join, join_right: join`, an entry writing `-` turns `a dash b` into
`a-b`. When the target sits at the start or end of the payload, the join also
reaches the boundary layer, which may then remove a space already in the
document — exactly as an opening quote or a comma does.

Joins never cross a barrier. Spoken-punctuation output stays a barrier in both
directions, so a join can only close the gap up to it, and an inline directive's
segment split does not defeat an edge join.

Every shipped entry is authored with the default `policy`, so the shipped
catalog renders identically with and without any user layer.

## When matching happens

Hard replacement is the last deterministic pass over dictated text, and it runs
once per directive segment:

1. numbers and spoken punctuation are rendered first;
2. the resulting text is split into **match runs** at every spoken-punctuation
   output;
3. each run is matched separately, leftmost-longest and non-overlapping;
4. every surviving match is substituted simultaneously;
5. casing stages run afterwards.

Because matching sees the built-in output, a form spelled `25 d` can match text
that number rendering produced from `twenty five d`. Nothing is inferred: if
only `three d` is configured, `3 d` matches only because it is also a listed
form.

**Replacement output is never rescanned.** If `alpha` is written as `beta` and
`beta` is itself a form, dictating `alpha` produces `beta`, not `gamma`.

## Barriers

A match never crosses any of these.

**Spoken-punctuation output.** The built-in pass joins punctuation onto the
preceding token, so `three d period` reaches this pass as `three d.`. Matching
each run between punctuation outputs is what lets `three d` still match there.
The same split makes the punctuation an absolute barrier in both directions:
`example dot com` renders as the three pieces `example`, `.`, `com`, so a form
spelled `. com` or `example.com` can never match it, even though the rendered
text shows no space. A form that would contain or consume spoken-punctuation
output cannot be authored in version 1.

Only punctuation *output* is a barrier. A punctuation word preserved by a
literal directive is ordinary text inside a run and can take part in a match.

**Line breaks.** A dictated `new line` is itself punctuation output, so it is
already a barrier: `three new line d` keeps its line break and never becomes
`3D`. The matcher separately rejects any candidate whose tokens are separated
by a line feed, carriage return, next line, line separator, or paragraph
separator, which covers separators arriving inside recognized text. Matches
wholly before and wholly after a break still apply.

**Directive segments.** An inline directive splits the payload, and segments
are never concatenated before matching. `three cap d` renders `three D`.

## Capitalization

Every entry is `normal` or `literal`.

**Normal** means the written spelling is the baseline, not an exemption. It
takes persistent `upper`/`lower`/`initial` casing, capitalization after spoken
punctuation, payload-initial sentence capitalization, and a one-shot. At a
smart document edge, `et cetera and more` becomes `Etc. and more`.

**Literal** protects the whole written output from every casing stage.

- Persistent casing applies only to the unprotected text around it. Under
  persistent upper, `say three d now` becomes `SAY 3D NOW`.
- If a token holds both protected and unprotected characters, only the
  unprotected ones change.
- Sentence and one-shot casing scan in textual order and do not skip a
  protected cased target to reach later text. A casing operation whose first
  cased target is protected is **satisfied**: the range is left exact and the
  transform reports `changed=false`. A one-shot satisfied this way is consumed,
  so it cannot leak into a later utterance.
- A protected target with no cased character at all is not a casing target.
  Casing continues to the next cased text; a one-shot with no such text
  remains pending.

Under persistent `initial`, token-initial positions are measured on the whole
segment, so `example dot com` with a `com` replacement renders `Example.com`
and never `Example.Com`.

## Punctuation the written target contains

Punctuation inside a written target is literal text within its utterance. It
creates no sentence boundary, so `et cetera and more` at a smart document edge
becomes `Etc. and more`, not `Etc. And more`.

Across utterances the behavior is different and intended: once `etc.` has been
inserted, a following utterance sees a real period in its left context, so with
after-terminal-punctuation capitalization enabled `and more` becomes
`And more`.

## Interaction with the literal directive

A literal directive escapes one exact payload token. A match is vetoed only
when it overlaps that token, so:

- `literal hello three d` consumes the directive for `hello` and still renders
  `3D`;
- `literal three d` preserves the whole form as `three d`;
- one escaped token can veto successive stages — a number or punctuation
  candidate first and then a replacement match — and both kinds are reported;
- a vetoed longest match never falls back to a shorter overlapping form;
- a literal with no punctuation, number, or replacement target still consumes,
  and publishes no veto target kind.

## Diagnostics

Every match produces a `ReplacementRenderDecision` on the proposal and the
`MixedTextConsumed` event, with the entry id, its layer (`shipped` or `user`),
the exact form selected, the exact matched text, the configured written target,
the capitalization and join metadata, the outcome (`substituted`, `unchanged`,
or `vetoed_by_literal`), the exact final rendered text, and a final-intrinsic
character span that always selects that rendered text. A match whose text
already equals its target is still recorded as `unchanged`, because literal
protection can still apply.

See the [developer-tools reference](developer-tools.md) for the exact field
names, the coordinate spaces, and the `literal_targets=` ordering.

## Known limitations (version 1, intended)

- **No form crosses spoken punctuation.** A replacement cannot contain or span
  spoken-punctuation output.
- **No punctuation de-duplication.** `et cetera period` renders `etc..`: the
  written target's own period plus the spoken one.
- **Punctuation inside recognized text still attaches.** Only spoken-punctuation
  *output* is a barrier. Punctuation that arrives as part of a recognized token
  is part of that whole token, so it must be present in the configured form.

## Not in version 1

Any layer beyond the shipped catalog, with the user's changes to it, and the
single user store — no profile, application, language, or context-specific overlay;
recognizer grammar or bias injection; command, open-tail, formatter, or
semantic-slot substitution; phoneme, homophone, fuzzy, accent-insensitive, or
LLM matching; recursive replacement; and rich replacement projection in the
explanation and GUI views.
