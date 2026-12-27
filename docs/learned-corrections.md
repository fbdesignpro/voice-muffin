# Learned corrections (M132, M132B, M132D, M200)

When you choose an alternative with **correct that**, Voice Muffin remembers the
choice. It uses that memory on later dictation, and when it next ranks
alternatives. This page covers what is stored, how it is used, and the limits
worth knowing.

## What is stored

The lexicon folder (`[lexicon] data_dir`, by default
`%LOCALAPPDATA%\Voice Muffin\lexicon\`) holds these files:

- `corrections.json`: the learned history, updated in place. Each entry is
  one heard form paired with one target:
  - a *vocabulary* entry refers to one of your custom vocabulary entries by id;
  - a *homophone* entry pairs two ordinary words, for example `write` → `right`;
  - a *variant* entry pairs two spellings of one word, for example `gray` →
    `grey`;
  - a *sound_alike* entry (M200) pairs an ordinary word with a shipped word
    that sounds close to it, for example `beach` → `peach`.

  Each entry also keeps counters (offered, selected, rejected, dismissed,
  reverted, auto-applied), the words seen around it in selected and rejected
  corrections, and your overrides (boost, disabled).
- `corrections-debug.jsonl`: one line per resolved offer, for diagnosis only.
  Nothing reads it back, and deleting it changes nothing. It rolls over to
  `corrections-debug.1.jsonl` at 1 MB. Turn it off with
  `[lexicon.learning] debug_log = false`.

## How it teaches

- **A successful choice** is the only thing that counts as approval.
  - The chosen row counts as *selected*. In the column view (M132D) every
    picked alternative applied by "done" counts as selected, all in one edit.
  - Other displayed rows over the same words as any applied pick count as
    *rejected*. The rest are exposure only.
  - Rejection goes by the words a row changes, not by its column. In a
    merged column, say `their too` with a phrase row `thereto` above it,
    picking `their` → `there` rejects the other `their` rows and the phrase,
    but leaves the `too` rows as exposure: you never saw them lose.
  - A failed or refused edit counts as a dismissal, never as approval.
- **Cancel, timeout, or invalidation** increments counters on entries that
  already exist. It never creates a new entry. In the column view, closing
  with "done" and no pick is a dismissal too, and picks made and then
  abandoned (by cancel, timeout or invalidation) teach nothing.
- **Stopping Voice Muffin** with the chooser open teaches nothing at all.
- **An entry you only rejected is evidence only.** It never becomes a matcher
  route of its own until you choose it once, so a rejection can never make a
  suggestion rank higher.
- **Automatic application** of a learned entry requires at least
  `[lexicon.learning] auto_apply_min_selected` selections. A homophone
  additionally needs the surrounding words to argue for it, with at least
  `[lexicon.learning] homophone_min_context_events` (3) supporting selections. So "right" can replace "write" beside "note" while
  "I write code" is left alone.
- **A spelling preference needs no context.** A variant entry applies on its
  selections alone, because a spelling choice does not depend on the
  sentence: after `gray` → `grey` is chosen twice, "gray skies" becomes "grey
  skies". The exemption covers only that learned spelling pair (casing,
  spacing and apostrophe style aside). Another word reached through the same
  sounds stays offer-only by that route. For example, `chilly` is not
  rewritten after you chose `chili` → `chilli`, and choosing it learns a
  separate homophone entry, never a spelling preference.
- **A sound-alike follows the homophone rule.** A chosen `sound_alike` entry
  applies on its own only after the same selections and supporting context a
  homophone needs, so after `beach` → `peach` is chosen three times beside "ripe",
  "ripe beach" can become "ripe peach" while "the beach was empty" is left alone.
  An unchosen sound-alike row is rejected like any other row and records its
  context, but that context moves its score by only
  `[lexicon.sound_alikes] context_weight` (0.5) of a homophone's, because
  a deep column shows many rows that were never candidates in your mind.
- **One ordinary word needs context to become a vocabulary entry.** If you
  choose `Git` for a dictated `get` twice, a later "get" is still offered,
  not rewritten, until the surrounding words argue for Git as they must for a
  homophone (`offer_only_entry` in the verbose output). The rule covers a
  one-word heard form that the common-word list holds, whether it reaches the
  entry through a learned route or through the entry's own pronunciation
  (`Site` chosen for `sight`). Multi-word forms ("get hub", "pie torch")
  keep the plain two-selection rule, and an entry that applies without any
  history still applies after you choose it.
- **Automatic use is counted** (`auto_applied`) but never treated as approval.
- **Each group of surrounding words counts its three strongest words.** The
  groups are near, same sentence and far (`[lexicon.scoring] context_top_words`).
  Words from one document all appear together, so without that limit, fixing
  the same word repeatedly in one long document would make the document itself
  the reason to replace it.

## How `correct that` ranks alternatives

- An undo of an automatic replacement comes first. Your own vocabulary and
  learned corrections come next, by score, and the shipped homophone catalog
  (`to`/`two`/`too`, `write`/`right`, ...) comes last, by score.
  `[lexicon.chooser] catalog_last = false` sorts every row by score alone.
- **Catalog rows rank by how common the alternative is** next to the word it
  would replace, from the locale's spoken word-frequency list
  (`config/transcription/word-frequencies.en-US.txt`). For a heard `meet`,
  `meat` comes before the far rarer `mete`.
  - `[lexicon.scoring] catalog_frequency_weight` sets how strongly the counts
    move the score; 0 scores every pair alike.
  - A pair with an apostrophe (`there` → `they're`) has no counts and scores a
    neutral 0.5.
  - Learned context and boost add on top, so a pair you keep choosing climbs.
- **`[lexicon.chooser] min_catalog_score`** drops catalog rows scoring below
  it. At the shipped values it drops almost nothing (`you` → `yew`); the
  `correction_offered` line names each dropped pair in its exclusions.
- **Two kinds of catalog row.** `homophone` rows offer a different word that
  sounds alike. `spelling` rows offer another spelling of the same word
  (`gray` → `grey`), from the catalog's `variants` list. The kind belongs to
  the pair, so one word can have both. For a heard `night`, `nite` is a
  `spelling` row and `knight` a `homophone` row, and each choice learns under
  its own kind.
- The chooser also lists weaker vocabulary matches than dictation keeps:
  `[lexicon.chooser] min_match_score` (0.05), rather than
  `[lexicon.scoring] offer_threshold` (0.35). One wrong sound in a short name
  still shows up.

### Sound-alikes and close vocabulary (M200)

Two more sources fill the chooser. Both are offer-only: dictation never reads
them, and `[lexicon.sound_alikes] enabled = false` removes both.

- **Shipped sound-alikes** are ordinary words that sound close to a word in
  the text but are not homophones: `peach` or `pitch` for `beach`, `walked`
  for `walk`. They come from a pregenerated list,
  `config/transcription/sound-alikes.en-US.txt`, and are scored by how close
  they sound (`weight`) and how much more common they are than the word heard
  (`frequency_weight`). They are tagged `sound-alike` and rank after the
  homophone catalog.
- **Close vocabulary** lists your own vocabulary entries that sound close to
  ordinary words in the text, for example `GitHub` for "get hub", even when
  dictation's common-word guard kept the match from being offered. An entry
  must sound at least `vocabulary_min_similarity` (0.80) alike. These rows
  rank with your other vocabulary rows and teach as vocabulary choices do.
- **Scope.** Selecting one or two words (`narrow_max_words`) makes a narrow
  target: its column stacks up to `narrow_column_max_choices` (8)
  alternatives, sound-alikes included. A wider selection, or "correct that"
  on a whole dictation, lists at most `wide_max_rows` sound-alikes in all, the
  best by score wherever they fall, each scoring at least `wide_min_score`;
  `wide_max_rows = 0` lists none there. Close vocabulary has no such limit,
  only the column and overall caps every row has.
- **What is never offered.** Words in
  `config/transcription/sound-alike-exclusions.en-US.txt` (contraction stems,
  single letters, names, foreign function words, interjection spellings), and
  pairs the homophone catalog already holds. Profanity is not excluded, and
  its subtitle counts rank it high: `bitch` lists above `peach` for `beach`.
- **Without pronunciations** (eSpeak missing) the shipped sound-alikes are
  still listed, and close vocabulary is not.

## Controls

Use the Vocabulary Manager's **Learned corrections** tab, or the developer CLI:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections list
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections show <key> --before "I" --after "a note"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections disable <key>
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections enable <key>
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections boost <key> --value 1
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections delete <key>
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections reset
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections promote <key> --id ur_right --category programming
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon corrections sounds-like <key> --vocabulary-id v_pytorch
```

- **Disable** stops a suggestion and keeps its history.
- **Delete** (the GUI's **Reset history**) resets one correction's history: a
  later correction starts from zero. It is not a ban; use Disable for that. The
  CLI's `reset`, which clears the whole store, has no GUI action.
- **Promote** (the GUI's **Promote to literal replacement**) saves the
  correction as a hard replacement and then disables the
  learned source. If the save fails nothing is disabled; if only the disable
  fails, that is reported and can be retried on its own.
- **Add as sounds like** adds the heard spelling to a vocabulary entry. It
  changes neither the correction's counts nor its controls.
- **Categories** are derived: Homophones, Spelling variants, Sound-alikes, or
  `Vocabulary: <category>` for a linked entry. Moving the vocabulary entry
  regroups its corrections without rewriting `corrections.json`.
- A disabled or boosted entry is never evicted to make room.

## Limits to know

- **Stop the app before editing from the CLI.** The Vocabulary Manager is safe
  while the app runs, because it uses the app's own store. Only one process should write
  `corrections.json`. A CLI edit made while the app runs is overwritten by the
  app's next save. `list`, `show`, and `log` are read-only and safe at any time.
- **Durability.** Saves run in the background, so a correction never waits on
  the disk. There is no journal, so a crash can lose the updates made since the
  last completed save, including several coalesced ones. A clean stop flushes
  with a bounded wait (`CORRECTIONS_FLUSH_TIMEOUT_S`) and logs anything left
  unsaved. A failed save leaves the previous file intact, reports
  `lexicon_persistence_failed`, and is retried by the next save or flush.
- **Size and speed at capacity.** `corrections.json` is pretty-printed JSON like
  the other stores. At the shipped limit of 8,192 entries with full
  64-word context buckets, measured on 2026-09-24:
  - the file is about 107 MB;
  - a save takes about 5 s on the save thread;
  - loading at startup takes about 4 s.

  Typical stores are far smaller.
- **Counting basis.** Statistics are tied to how words are bucketed: the rules
  version, the near and far windows, and the stop list
  (`config/transcription/stopwords.en-US.txt`). If any of these changes,
  counts and context reset at the next load. Identities, overrides, and "was
  chosen" survive, and a `corrections.json.bak` is kept first (an earlier backup
  is never overwritten). Changing a scoring weight or threshold resets nothing.
- **A missing word costs no history.** A correction linked to a vocabulary entry
  that no longer exists is withheld from matching, not deleted: the vocabulary file
  may have been lost or started over. Adding the word again brings its history
  back. The manager lists such corrections under **Word missing**.
- **Pronunciation cache.** Learned phones are a cache stamped with the
  pronunciation provider's identity (phonemizer and eSpeak NG versions and
  language). If that identity changes, entries are re-pronounced once, in small
  chunks in the background, without delaying dictation.
- **Two installs sharing one lexicon folder.** A development venv and the
  portable build with different eSpeak NG or phonemizer versions will
  re-pronounce the whole store on every switch. Use the same versions, or give
  one install its own `[lexicon] data_dir`.
- `[lexicon.learning] enabled = false` stops all automatic learning, counting,
  refresh, and logging. Existing history is still used for matching.
- `context_words = false` counts choices without recording new context words.
  Previously stored context is still read.
