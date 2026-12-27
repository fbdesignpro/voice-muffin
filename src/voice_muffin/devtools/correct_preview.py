# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect correction choices without a microphone, document, or runtime session."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import cast

from voice_muffin.core.config import DEFAULT_CONFIG_PATH
from voice_muffin.devtools.lexicon import _open
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidate,
    CorrectionCandidates,
    build_correction_candidates,
    column_row_display,
)
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations, prepare_pronunciations
from voice_muffin.lexicon.scoring import LexiconContextSource, LexiconScoringContext
from voice_muffin.phonetics.pronunciation import PronunciationService


def parse_context(value: str) -> LexiconScoringContext:
    raw = json.loads(value)
    if not isinstance(raw, dict) or set(raw) - {"before_text", "after_text", "source"}:
        raise ValueError("context JSON accepts only before_text, after_text, source")
    return LexiconScoringContext(
        before_text=raw.get("before_text", ""), after_text=raw.get("after_text", ""),
        source=cast(LexiconContextSource, raw.get("source", "none")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--context-json", default="{}", help=(
        'JSON object: before_text, after_text, source (captured, continuity, none). '
        'Source none requires empty text; each text is at most 1024 characters.'
    ))
    parser.add_argument("--lexicon-dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--no-phones", action="store_true")
    parser.add_argument("--flat", action="store_true",
                        help="show the numbered list even when [lexicon.chooser] column_view is true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    try:
        context = parse_context(args.context_json)
        config, store = _open(args.config, args.lexicon_dir)
        lexicon = config.lexicon
        if args.flat:
            lexicon = replace(lexicon, chooser=replace(lexicon.chooser, column_view=False))
        snapshot = store.snapshot()
        if snapshot.has_errors:
            raise ValueError("; ".join(f"{error.store}: {error.message}" for error in snapshot.load_errors))
        prepared = (PreparedPronunciations(status="provider_unavailable", detail="deliberately skipped by --no-phones")
                    if args.no_phones else prepare_pronunciations(args.text, PronunciationService(config.phonetics)))
        started = perf_counter()
        result = build_correction_candidates(
            args.text, snapshot=snapshot, context=context, pronunciations=prepared,
            homophones=config.homophone_catalog, config=lexicon, common_words=config.common_words,
            frequencies=config.word_frequencies, stopwords=config.stopwords.words,
            sound_alikes=config.sound_alikes, casing=config.casing_lexicon,
            phone_distances=config.phone_distances,
        )
        elapsed = (perf_counter() - started) * 1000
    except (OSError, ValueError, TypeError) as exc:
        print(f"correct_preview: {str(exc)!r}", file=sys.stderr)
        return 1
    # This CLI has no retained render basis, so it spends no time in replay.
    summary = {"pronunciation_status": result.pronunciation_status, "pronunciation_detail": prepared.detail,
               "replays": result.replay_count, "replay_ms": 0.0, "build_ms": elapsed}
    if args.json_output:
        print(json.dumps({"text": args.text, **asdict(result), "summary": summary}, ensure_ascii=True))
    else:
        print(f"view={result.view}")
        if result.view == "column":
            _print_columns(args.text, result)
        else:
            print("Ranked correction candidates")
            for index, candidate in enumerate(result.candidates, 1):
                print(f"{index}. kind={candidate.kind} source={candidate.source_id!r} score={candidate.score:.6f} "
                      f"score_base={candidate.score_base} components={candidate.components!r}")
                _print_row_detail(candidate)
        for exclusion in result.exclusions:
            print(f"excluded: {exclusion!r}")
        print(f"summary: pronunciation_status={result.pronunciation_status} replays={result.replay_count} "
              f"replay_ms=0.000 build_ms={elapsed:.3f} detail={prepared.detail!r}")
    return 0


def _print_columns(text: str, result: CorrectionCandidates) -> None:
    """Each column with its exact text and labels, its rows beneath as whole-column text."""
    for number, column in enumerate(result.columns):
        labels = ",".join(result.labels[index] for index in column.rows)
        print(f"column={number} span={column.span} text={column.text!r} labels={labels}")
        for index in column.rows:
            candidate = result.candidates[index]
            display = column_row_display(text, column, candidate)
            print(f"  {result.labels[index]}. display={display.text!r} kind={candidate.kind} "
                  f"source={candidate.source_id!r} score={candidate.score:.6f} "
                  f"score_base={candidate.score_base} components={candidate.components!r}")
            _print_row_detail(candidate, indent="     ")


def _print_row_detail(candidate: CorrectionCandidate, indent: str = "   ") -> None:
    print(f"{indent}expected_visible={candidate.expected_visible!r} applied_text={candidate.applied_text!r} "
          f"final_span={candidate.final_span} resulting_span={candidate.resulting_span} "
          f"applied_text_source={candidate.applied_text_source}")
    print(f"{indent}resulting_text={candidate.resulting_text!r}")
    for identity in candidate.learning:
        print(f"{indent}heard={identity.heard!r} replacement={identity.replacement!r} learning={identity!r}")


if __name__ == "__main__":
    raise SystemExit(main())
