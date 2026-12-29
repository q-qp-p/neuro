# Changelog

Every entry here is backed by a file in this repository. Numbers come from
`benchmarks/unified_grader/unified_table.csv` and the run files under
`benchmarks/locomo_fact_recall/`.

## 0.3.7

### Fixed: the package description carried two ratios from the previous build

Text only. Nothing in the code changed.

The description PyPI shows is built from `README.md`. At the 0.3.6 tag it still
said Mem0 is "3.8 times less likely" to be confidently wrong and finds the
answer "2.9 times as often", while the same page in the repository already said
4.0 and 3.0. Both repository figures are the correct arithmetic on the current
cells: 68.2 / 17.0 = 4.0, and 37.4 / 12.5 = 3.0. The 3.8 and 2.9 came from the
previous build's 17.9 and 12.7.

This release rebuilds the description from the corrected page, so the repository
and the package index state the same numbers. Two loose phrases in the same
family now state their number instead of "a third": `README.md` and
`docs/index.html` say 34.9% of the questions it could have answered.

## 0.3.6

### Fixed: a question no longer changes its answer by capitalisation, and "port" no longer matches a question about a portfolio

Two matching defects, each with a test written before the fix.

- The entity gate read names from capitalised query tokens only, so "what does
  nexus use?" got no gate while "What does Nexus use?" did: the same question,
  two different answers, and nothing in the output to say which one you got. A
  query word that a stored line capitalises now counts as a name whichever way it
  was typed (`tests/test_case_invariant_gate.py`).
- Word matching compared query words to stored words as substrings, so "port"
  matched "portfolio" and "cat" matched "category". The stored line answers a
  different question and the reply looks like any other hit. Words now match on
  token boundaries, with inflectional suffixes still allowed
  (`tests/test_token_boundary_matching.py`).

Measured on this build (`c2b3659`), corpus B, one stop list, cells from
`benchmarks/unified_grader/unified_table.csv`: matching on token boundaries and
making the entity gate case-invariant makes the gate stricter: on corpus B it
refuses 15 more questions it could have answered (523 to 538, p < 0.001 paired)
and 5 more it could not (269 to 274, p = 0.06), at the cost of 3 answers (195 to
192, p = 0.25).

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

### Fixed: a semantic tag could answer on its own

Fixed: rows found through a semantic tag were returned with a fixed score of 3.5 and skipped the
word-alignment check, so a loosely related row could come back as an answer. Those rows now go
through the same scoring as every other candidate. On corpus B the rules gate moves from 13.8% to
12.7% at five lines, abstention on unanswerable questions from 56.3% to 60.3%, false abstention from
32.1% to 34.0%, plausible-wrong from 20.0% to 17.9% and irrelevant-wrong from 23.8% to 21.7%; the
neural path is unchanged at 27.5%, which is the check that the change is where we say it is.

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

LoCoMo corpus B, stop list v2, 1,986 questions. The pooled counts and the ten per-sample summaries
are in `benchmarks/locomo_fact_recall/runs/2026-12-29-neuro-1631c6b-v2-summary.json`; the
per-question rows behind them are regenerated by the command in
`benchmarks/locomo_fact_recall/REPRODUCE.md` at commit 1631c6b.

- 195 of 1,540 answerable questions contain the gold answer in the five returned lines: 12.7%. BM25 is
  23.8% at five lines, Mem0 37.4% over up to 20 (29.5% at five).
- It abstains on 269 of the 446 unanswerable questions (60.3%), is plausibly wrong on 80 (17.9%) and
  irrelevant on 97 (21.7%).
- It abstains on 523 of the 1,540 it could have answered (34.0%).
- Against Mem0's 68.2% plausible-wrong rate, Neuro is 3.8 times less likely to give a confident wrong
  answer. Of the answers it does give on unanswerable questions, 97 of 177 (55%) are obviously
  irrelevant to the question.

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
