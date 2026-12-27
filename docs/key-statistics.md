# Keyboard usage statistics

The Home statistics card separates keyboard counts from audio usage. Today,
This month, and All time use local calendar dates. The last cell contains
all-time weekday and weekend averages, each divided by days with a positive
count for that particular source. Today participates as soon as it has activity.
Key averages are displayed as whole numbers.

The **Keystrokes sent** row counts keyboard-down records accepted by Windows SendInput:
text, modifiers, navigation, repeated presses, shortcuts, and internal keyboard
actions. Accepted prefixes of failed submissions count too. Key releases and
mouse input do not count. Unicode surrogate pairs produce two keyboard-down
records; direct accessibility text insertion produces none.

Physical keys use a separate native counter and exclude Windows-injected events
from any application. An app-owned keyboard hook can collect while the window is
hidden or the voice session is stopped. Session-only foreground and mouse hooks
are released when the session stops. No Python code, file writes, or allocations
run for individual physical key events. Native daily buckets preserve event
dates across midnight; a sampler backlog exceeding 64 distinct uncollected days
reports `physical_count_overflow` rather than silently claiming complete data.

Daily counts live in the per-user `usage-stats.json` alongside audio history,
under `voice_muffin_keys` and `physical_keys` in format version 4. Missing keyboard
history starts empty. GUI saves are coalesced to ten-second intervals while
dirty and flushed on orderly shutdown; an abrupt process termination can lose
the most recent unsaved interval. The display refreshes once per second.

## Physical monitoring performance gate

Physical collection and its row remain disabled by
`PHYSICAL_KEY_STATS_ENABLED` until the complete interactive benchmark passes.
This is a development gate, not a user preference. The **Keystrokes sent** row is
available independently. Enable the constant only after recording passing CPU,
memory, and input-delivery results here.

Run the complete benchmark from an unlocked Windows desktop using the included
venv. Its temporary receiver consumes F24 probes and aborts if focus changes:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_key_stats --seconds 60 --repeats 2
```

For each repetition, terminal JSON lines report `active=false` (idle) and
`active=true` (20 key-downs/second), first `enabled=false` and then `enabled=true`.
Compare the enabled CPU percentage with its matching baseline. The final JSON
must contain `complete=true`, `passed=true`, and all four `gates` set to `true`:
`idle_cpu`, `active_cpu`, `latency`, and `memory`.

The limits are less than 0.1% of one core added while idle, less than 0.5% added
while active, less than 1 ms added p99 input-delivery latency, and less than
2 MiB added private committed memory. Injected probes measure Windows delivery;
native replay separately exercises physical-event classification and counting.

A non-interactive subset is also available:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_key_stats --counter-only --seconds 60 --repeats 2
```

This sends no desktop keystrokes. It intentionally reports `latency=null`,
`complete=false`, and `passed=false`, even when all measured resource gates pass.
Those results alone must not enable physical monitoring.

## Measurements on 2026-11-13

Two 60-second baseline/enabled pairs were collected per workload on the
development machine. The active comparisons used the paced workload:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_key_stats --counter-only --phase active --seconds 60 --repeats 2
```

| Workload | Repeat | Baseline CPU, one core | Enabled CPU, one core | Added private memory |
| --- | --- | --- | --- | --- |
| Idle | 1 | 0.000% | 0.052% | 120 KiB |
| Idle | 2 | 0.052% | 0.000% | 100 KiB |
| 20 key-downs/second | 1 | 0.000% | 0.026% | 120 KiB |
| 20 key-downs/second | 2 | 0.990% | 0.052% | 100 KiB |

Resource gates passed. Negative CPU differences reflect measurement and
scheduling variation, not a claim that monitoring makes input faster. An earlier
active harness polled at 1 kHz and produced noisy comparisons; it was replaced
with pacing at the actual event rate.

The interactive receiver could not obtain focus on the agent's isolated
desktop. Attaching it to the interactive desktop was rejected by automatic
approval review, so input-delivery latency remains unmeasured. Physical
collection and its row remain disabled pending explicit desktop-test
authorization and a passing latency result.

Lint and mypy checks passed, including both Windows and Linux platform views.
The full suite passed with 6,626 tests. An additional full run encountered an
intermittent GIL crash in the existing `window_resize.py` callback test; all
18 layout tests passed on the isolated rerun. Hidden Tk geometry checks passed
for both row configurations at 100%, 150%, and 200% scaling at 620x520 and
1280x800. The native keyboard extension was rebuilt and installed; the running
application must restart to load it and the new GUI code.
