# Note for the research lead: the wide-k question is partly answered already

From the benchmark side, 2026-12-29. Written to be read before spending a day on the wide-k run.

Your pre-registration asks whether the line carrying the answer appears anywhere in Neuro's candidate
pool at wide k. On corpus B, with one grader over 1,540 answerable questions, part of that is already
measured - and for one of the two paths it is measured at k=5, the narrow end.

## The numbers

| system | containment@1 | ceiling (oracle@5) | headroom |
|---|---|---|---|
| rules gate (`neuro`) | 11.0% | **12.4%** | 1.4 pts |
| neural path (`neuro_neural`) | 15.6% | **23.8%** | 8.2 pts |
| BM25 | 15.6% | 23.4% | 7.8 pts |
| MiniLM dense | 17.1% | 27.2% | 10.1 pts |
| Mem0 OSS, as returned (~20 lines) | 17.1% | 32.9%* | not comparable |
| Mem0 OSS, truncated to 5 lines | 17.1% | 27.2% | 10.1 pts |

\* Mem0's 32.9% is an oracle over the ~20 lines it returns, not over 5. Truncated to five lines Mem0
reproduces the dense row in every cell, because Mem0 and MiniLM dense return the identical five-line set
on 1,974 of 1,974 joined questions. Treat Mem0 as dense with a longer tail, not as a fifth retriever, and
do not use its 32.9% as a target.

**Ceiling (oracle@5)** = the gold answer is fully present in at least one of the five lines the system
itself returned: what a perfect top-1 reranker could reach on that candidate set. Two versions matter for
you, and the table carries both:

- *within system*: over the lines that system chose to return. Not comparable across rows, because a
  system that abstains or returns 1.4 lines is scored on a smaller pool.
- *common basis*: over the retriever's own top 5 with the system's gate, threshold or truncation removed.
  This is the comparable column.

The rules gate reads 12.4% within system and **23.8% on the common basis**, because its retriever is the
same store and embedding as the neural path. So the gate's own rules throw away 11.4 points of ceiling
before any ranking happens: it can find the answer more than twice as often as it keeps it. If you are
looking for where the rules path loses its recall, it is there, not in the retriever under it.

## What it means for your run: two different problems, not one

The overlap analysis changes how this should be posed, so read this section before the table.

**The rules path is a pool problem, and it is closed.** A 12.4% ceiling against 11.0% achieved means a
perfect reranker could gain 1.4 points, because the line carrying the answer is usually not in the pool at
all. Note what that is not: a ranking failure. On the 184 answerable questions where both the rules gate
and the neural path have the gold line in their returned set, the gate puts it at top-1 **89.7%** of the
time against the neural path's **77.7%**. The gate ranks its own candidates better than the neural path
does. It simply sees far fewer of them: 190 answer-bearing questions against the neural path's 364. Wide-k
on the rules path measures a gap already known to be small, and the gate is not the thing to fix.

**The neural path shares dense's pool, and it ranks as well as dense does inside it.** It sits in the
same answer-bearing pool as MiniLM dense (pool Jaccard 0.642, shared component at the pre-registered
threshold). They agree on 305 answer-bearing questions at k=5, the neural path has 59 dense does not, and
dense has 111 the neural path does not. Inside the 305 they share, dense is at top-1 210/305 (68.9%) and
the neural path 205/305 (67.2%).

Five questions is not a ranking problem, and the rank distribution says so directly. Re-run at k=20 with a
score captured for every candidate (`PRE_REGISTRATION-RANK.md`, `rank_distribution.json`):

| of the questions where gold is somewhere in the top 20 | neural path (448) | dense (503) |
|---|---|---|
| first answer-bearing line at rank 1 | **53.1%** | 52.3% |
| at rank <= 2 | 66.7% | 66.6% |
| at rank <= 3 | 74.6% | 74.6% |
| at rank <= 5 | 81.2% | 82.7% |
| at rank <= 10 | 90.8% | 91.1% |

Those percentages are shares of the 448 and 503 respectively, not of all answerable questions.

**Those are the same curve.** Where the neural path has the answer in its candidates it orders it as well
as a free encoder, marginally better at rank 1. The difference between the two systems is entirely what
reaches the pool: 448 answer-bearing questions against 503 at k=20, 55 more for dense, which is exactly the
3.4-point difference in their ceilings (29.3% against 32.9%).

**So both levers are supply, and ranking is close to exhausted.** This corrects an earlier version of this
note, which called the neural path a ranking problem on the strength of the 1.7-point shared-pool gap.

1. **Supply at k=5.** Dense's pool is 416 answer-bearing questions against the neural path's 364.
2. **Supply at wide k.** At k=20 the gap persists almost unchanged, 503 against 448. Quadrupling k buys the
   neural path +84 questions (+5.5 points of pool recall, 23.8% to 29.3%) and dense +87 (+5.7 points, 27.2%
   to 32.9%). Widening k is a slow lever for both, and it does not close the gap between them.
3. **Ranking.** 1.7 points on the shared subset, and a rank curve that coincides with dense's. A reranker
   has very little left to win here, and the place to look is the 55 questions dense reaches and the neural
   path does not.

Numbers to aim at, per system and for the union, with k stated because two of these are one keystroke
apart and at different k:

| answer-bearing questions, denominator 1,528 | k=5 | k=20 |
|---|---|---|
| rules gate's retriever (= neural path, gate bypassed) | 364 (23.8%) | 448 (29.3%) |
| BM25 | 370 (24.2%) | 454 (29.7%) |
| MiniLM dense (= Mem0 at k=5) | 416 (27.2%) | 503 (32.9%) |
| **union across the distinct retrievers** | **493 (32.3%)** | **545 (35.7%)** |

So the bar at k=20 is **545 questions**, not 503: 503 is dense alone. Judge your wide-k run against the
union at its own k, and against the per-system figure for whichever retriever you widen. Artefact:
`pool_union.json`.

Denominators, so a number cannot be carried into the wrong sentence: 1,540 answerable questions counted per
question; 1,528 distinct answerable keys once the 12 questions that repeat their text inside their own
conversation collapse; 1,974 distinct keys including unanswerable ones; 444 keys with no gold answer. Every
percentage in this note is of 1,528 except where a row says otherwise.

## The part that bears directly on your wide-k design

The overlap analysis (`PRE_REGISTRATION-OVERLAP.md`, `overlap.py`, `overlap_matrix.csv`) asked whether
these systems retrieve the same lines. Two findings matter for you:

1. **The answer-bearing pools are not one pool.** The rules gate's answer-bearing set (190 questions) and
   the neural path's (364) have Jaccard 0.497; neural, BM25 and dense sit between 0.64 and 0.72 of each
   other. So a wide-k pool measured on one path does not transfer to another, and the gate's small pool is
   a property of its retriever, not of the corpus.
2. **At k=5 the ceiling is nowhere near the corpus.** The union of all five systems' answer-bearing
   questions is 493 of 1,974, and only 151 questions are answer-bearing for every system. Whatever wide k
   buys has to come from the ~1,480 questions no system currently reaches at k=5, which is exactly the
   gap your run is designed to size.

### A pre-registered prediction that failed, published as failed

The overlap pre-registration predicted low line-set Jaccard between Mem0 and the rest. The measured value
against MiniLM dense is **1.000**: identical five-line sets on 1,974 of 1,974 joined questions. The
prediction was wrong in the most useful direction, because the reason it failed is that Mem0 and dense are
the same retriever at k=5, which is what collapsed the five-system table to four and what made the
shared-pool comparison above possible at all. It is recorded as failed in
`../unified_grader/README.md` and in the log entry, not quietly dropped.

Two measurement notes for your run, both learned the hard way today:

- Use the four-way partition for unanswerable questions, never two cells: abstained / plausible-wrong /
  irrelevant-wrong, plus the strict adversarial leak beside it. The two wrong-answer quantities are
  different numbers with a similar name, and quoting one as the other understated the rules gate's
  plausible-wrong rate by 12.6 points before it was caught. See `../unified_grader/README.md`, "The three
  unanswerable numbers".
- Grade under stop list v2. Under v1 the rules gate's plausible-wrong was 12.1%; the same run under v2 is
  18.2%. Nothing about the retrieval changed; only the ruler did.

## Files

- `benchmarks/unified_grader/unified_table.csv` - the table, columns `ceiling_within_system`,
  `ceiling_common_basis`,
  `plausible_wrong`, `irrelevant_wrong`, `adversarial_leak`
- `benchmarks/unified_grader/PRE_REGISTRATION.md` and `PRE_REGISTRATION-OVERLAP.md` - what was run,
  written before each run
- `benchmarks/unified_grader/README.md` - verdict, and predictions versus results for both runs
- `benchmarks/unified_grader/overlap_matrix.csv`, `overlap_run.txt` - the overlap numbers, and the check
  that the texts used reproduce the table
- `benchmarks/unified_grader/PRE_REGISTRATION-RANK.md`, `rank_distribution.json` - the rank distribution,
  pre-registered, with its two failed predictions recorded
- `benchmarks/unified_grader/_rows_<system>.json` - per-question rows; `aggregate.py` re-derives the table
  from them without re-running anything

Same corpus as everything else: corpus B, LoCoMo's own observation memories, 2,541 lines, ten
conversations, top_k=5, grader = `harness.py --stop-list v2`.
