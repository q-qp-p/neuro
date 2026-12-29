# Pre-registration: where the answer-bearing line sits in our own scoring

Written before the run, 2026-12-29, at the research lead's request. Corpus B, answerable questions only.

## Question

The overlap analysis showed the neural path shares an answer-bearing pool with MiniLM dense and ranks 1.7
points behind it inside that pool (67.2% against 68.9% top-1 on the 305 shared questions). A rank
distribution turns that single number into a curve: of the questions where the gold line is somewhere in
the candidates at all, at what rank does each system place it?

## Data, and what had to be re-run

The existing artifacts cannot answer this. `_rows_<system>.json` carries graded scalars only (no question
text, no returned lines, no scores), and the curve collectors' JSONs carry one scalar `score` per question,
the top candidate's, not a per-line score. So this is a re-run, not a re-read, of the neural path and of
MiniLM dense, capturing a score for every candidate returned, at k=20.

## Definitions, fixed now

1. **Candidate set**: the system's own top 20, scored, with no gate, threshold or abstention applied. For
   the neural path that is `store.recall_candidates(..., top_k=20)`; for dense it is cosine over the same
   2,541 memory lines.
2. **Answer-bearing candidate**: a returned line in which the gold answer is fully contained, the same
   `harness.answer_hit` rule as every containment number in this package.
3. **Pool recall at k=20**: the fraction of answerable questions with at least one answer-bearing candidate
   in the top 20. Reported per system.
4. **Rank of the first answer-bearing candidate**: the smallest rank (1-based) among that question's
   answer-bearing candidates. Questions with none are excluded from the rank distribution and counted in
   the pool-recall denominator instead.
5. **Cumulative rank distribution**: fraction of the included questions whose first answer-bearing candidate
   is at rank 1, <= 2, <= 3, <= 5, <= 10, <= 20.
6. **Bar-aligned check**: the same rank-1 rate restricted to questions where the gold line is in the
   system's top 5. This must reproduce the published 67.2% (neural path) and 68.9% (dense) on the 305
   shared questions; if it does not, the runner is wrong and nothing else in this file counts.

## Predictions, recorded before the run

- The bar-aligned check reproduces 67.2% and 68.9% within one question. If it does not, the run is void.
- Pool recall at k=20 is higher for dense than for the neural path, because dense's pool is already larger
  at k=5 (416 against 364 answer-bearing questions).
- For both systems, most answer-bearing candidates that are in the top 20 sit at ranks 2 to 5 rather than
  rank 1: the ranking gap is real but it is not "the answer is usually second".
- Going from k=5 to k=20 adds at least 8 points of pool recall for the neural path.

## What would change a conclusion

If the neural path's pool recall at k=20 approaches dense's, then its deficit is ranking, not candidate
supply, and the research lead's wide-k run has less to buy than the k=5 ceiling suggests. If the neural
path's pool recall at k=20 stays well below dense's, the substrate itself is the limit and a reranker
cannot fix it.
