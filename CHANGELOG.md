# Changelog

Every entry here is backed by a file in this repository. Numbers come from
`benchmarks/unified_grader/unified_table.csv` and the run files under
`benchmarks/locomo_fact_recall/`.

## 0.3.2 (unreleased)

### Fixed: remembering a new fact could silently hide an old one

`remember()` could hide an unrelated fact about the same subject. When a
sentence carried a change word and exactly one earlier memory shared a word with
it, the older memory was marked superseded even if the two statements described
different things. "The redesign is led by Nadia" hid "The redesign is tracked as
PRJ-330", and the hidden fact stopped coming back from `recall()` with nothing
in the output to say it was gone.

Supersession now compares what the two sentences actually say. A fact is
replaced only when it states the same thing about the same subject with a
different value; a second attribute of the same subject is kept alongside the
first. Where the comparison cannot be made, the older behaviour is kept, because
a stale fact that is still visible costs less than a fact that is silently gone.
The four cases (same attribute with and without a change word, a second attribute
with and without a change word) are a regression test in
`tests/test_mcp_server.py`. A genuine update is now found whether or not the
sentence contains a change word; before, the version without one left the stale
value in place.

### Fixed: the comparison table matches the committed CSV

The Neuro row in `benchmarks/unified_grader/unified_table.csv` was a generation
old: it described the pre-fix engine, not the build in this release. The BM25 and
Mem0 rows are engine-independent, so the table looked internally consistent and
nobody caught it. The row is now regenerated from the shipped build's own run
file, and the aggregation reads that run file rather than the stale rows file, so
the table cannot drift from the package again. The README's prose and its table
disagreed on the same two numbers, a "five times less likely than Mem0" claim was
wrong, Mem0's recall cell was labelled as five returned lines when the CSV records
it over up to 20 (at five lines it is 29.5%), one sentence about the dataset had
no artifact behind it and is gone, and the harness docstring no longer hard-codes
a set of numbers that matched no table. `docs/index.html` carried a whole
generation of stale cells and now reads the same values as the CSV.

### The numbers this release ships

LoCoMo corpus B, stop list v2, 1,986 questions, from
`benchmarks/locomo_fact_recall/runs/2026-12-29-neuro-v2.json`:

- 213 of 1,540 answerable questions contain the gold answer in the five returned
  lines: 13.8%. BM25 is 23.8% at five lines, Mem0 37.4% over up to 20 (29.5% at
  five).
- It abstains on 251 of the 446 unanswerable questions (56.3%), is plausibly
  wrong on 89 (20.0%) and irrelevant on 106 (23.8%).
- It abstains on 494 of the 1,540 it could have answered (32.1%).
- Against Mem0's 68.2% plausible-wrong rate, Neuro is 3.4 times less likely to
  give a confident wrong answer. Of the answers it does give on unanswerable
  questions, 106 of 195 (54%) are obviously irrelevant to the question.

### Changed: a re-tagged release no longer fails

The publish workflow runs on any `v*` tag. Tagging a version PyPI already has
attempted a second upload and left a failed run on the repository's most visible
page. The publish step now skips an existing version instead of failing.

## 0.3.1

- `neuro_list` and `neuro_forget` tools, and a nearest-miss hint when a recall
  returns nothing.
- `--help` and `--version` on the command line.
- Store list and delete operations fixed for first use.
- The README no longer points at files that are not in the wheel, and documents
  `top_k` and the store path.
- Usage accounting: `neuro_stats` reports days active and whether this install
  came back for a second session. Local only, no network, no identifiers.
- CI: the Python 3.9 leg runs on an image where its interpreter exists.
