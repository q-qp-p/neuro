# Pre-registration: the 29 Dec run set (neural path, stop list v2)

Written before any of these runs was executed, so that every number in the README's
"Two Neuro rows" and "Stop list v1 versus v2" sections has a committed artifact behind it.
Harness as committed at 209616d.

## What will be run

Corpus B, the LoCoMo observation memories (`obs/`, 2,541 lines, 1,986 questions), all ten
conversations, one fresh store per conversation, `data/locomo10.json` fetched by `fetch_locomo.py`.

| run file | command |
|---|---|
| `2026-12-29-neuro-v1.json` | `python harness.py --system neuro --all --facts-dir obs --json-out runs/2026-12-29-neuro-v1.json` |
| `2026-12-29-neuro-v2.json` | `python harness.py --system neuro --all --facts-dir obs --stop-list v2 --json-out runs/2026-12-29-neuro-v2.json` |
| `2026-12-29-neural-v1.json` | `python harness.py --system neuro_neural --all --facts-dir obs --json-out runs/2026-12-29-neural-v1.json` |
| `2026-12-29-neural-v2.json` | `python harness.py --system neuro_neural --all --facts-dir obs --stop-list v2 --json-out runs/2026-12-29-neural-v2.json` |
| `2026-12-29-bm25-v1.json` | `python harness.py --system bm25 --all --facts-dir obs --json-out runs/2026-12-29-bm25-v1.json` |
| `2026-12-29-bm25-v2.json` | `python harness.py --system bm25 --all --facts-dir obs --stop-list v2 --json-out runs/2026-12-29-bm25-v2.json` |
| `2026-12-29-dense-v1.json`, `-dense-v2.json` | as above with `--system dense`, only if `sentence-transformers` and all-MiniLM-L6-v2 are available here |
| `2026-12-29-mem0-v1.json`, `-mem0-v2.json` | as above with `--system mem0`, only if `mem0ai` and the configuration it needs are available here |

A system that cannot be run in this environment gets no number and a line saying so. It does not
get an estimate.

## Metrics

Whatever the harness reports, unchanged: containment@5 and @1, refusal on unanswerable, the
four-way partition's plausible-wrong cell, the strict adversarial-leak count kept separate from it,
false abstention, tokens per query, p50 latency.

## What is already known, and why that is not a pre-registration

These figures were measured earlier, outside this tree, and are recorded in the private research
record and in the packaged tarball's copy of this README. They are written here as the expectation
the runs are checked against, and labelled as such:

- neural path: 24.0% / 15.2% under v1, 24.7% / 15.6% under v2
- rules gate: 12.3% / 10.6% under v1, 12.7% / 11.0% under v2
- BM25: 22.8% / 15.1% under v1, 23.8% / 15.6% under v2
- Mem0: 36.0% / 16.6% under v1, 37.4% / 17.1% under v2

A run that lands on a different number is published as the measurement, with the difference stated
next to the expectation. The expectation does not win.

## Rules for this run set

1. One run per row. No re-running until a number looks better.
2. Nothing tuned after the numbers are seen: no stop list edits, no threshold moves, no prompt changes.
3. A failed run, a crash, or a result nobody expected is written into the same record, not dropped.
4. Each README section leads with the verdict, then the table, then what the run cost (tokens per
   query, p50) beside what it gained.
