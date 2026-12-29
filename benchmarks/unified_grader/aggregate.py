"""Aggregate the per-system row files written by run_all.py into one table (no re-running).

Column set, and the one thing that went wrong in the first version of this table:

- `plausible_wrong` and `irrelevant_wrong` are the four-way partition cells from harness.grade()'s
  `bucket`: on an unanswerable question, plausible-wrong means the returned text carries the dataset's
  adversarial_answer OR at least half of the question's content tokens; irrelevant-wrong means neither.
- `adversarial_leak` is the strict count, the adversarial_answer string itself being present. The first
  version of this table printed THIS column under the header `plausible_wrong`, because
  harness.summarize()'s field was named `plausible_wrong_answer_on_unanswerable` while computing the
  strict count. It made the rules gate look better than the metric of record (5.6% where the partition
  says 18.2%). Both columns are printed now, under names that say what they are.
- `mem0_truncated_to_5` is Mem0 re-scored over the first five of the ~20 lines it returns, because the
  `at 5` columns are otherwise not comparable: Mem0's ceiling and @5 as returned are oracle-over-20.
- Two ceiling columns, because one number could not carry both meanings:
  `single_line_oracle_of_returns` is oracle@5 over the lines THAT system chose to return, so a system that
  abstains or returns 1.4 lines is scored on a smaller pool than one that returns five. It answers "how
  much could a better ranker win on this system as it stands" and it is NOT a cross-system comparison.
  `ceiling_common_basis` puts every row on one basis: the retriever's own top 5 with the system's
  gate, threshold or truncation removed. For the rules gate that is the same store and embedding with the
  hand-written gate bypassed, which is the `neuro_neural` row; for Mem0 it is its first five lines. The
  difference between the two columns is what the system's own filtering throws away.
"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent; REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H
H.STOP = H.STOP_V2
SYSTEMS = ["neuro", "neuro_neural", "bm25", "dense", "mem0"]
K = 5

CURVE = BENCH / "locomo_refusal_curve"
if not (CURVE / "neuro.json").exists():
    CURVE = Path("/workspace/neuro-bench/curve")
TEXTS = {"mem0": "mem0_texts.json"}

table = []
ceil_hits = {}
# The two Neuro rows are read from the committed pooled summary for the build this table describes,
# not recomputed from a per-question file. That is the fix for the defect that made the table's Neuro
# row sit a generation behind the package: the summary names its build, carries the pooled counts the
# cells are computed from, and its `command` regenerates them. The per-question rows are 616 KB and
# are not in the tree.
SUMMARY = {
    "neuro": BENCH / "locomo_fact_recall" / "runs" / "2026-12-29-neuro-1631c6b-v2-summary.json",
    "neuro_neural": BENCH / "locomo_fact_recall" / "runs" / "2026-12-29-neural-1631c6b-v2-summary.json",
}


def counts(cell):
    """'195/1540 (12.7%)' -> (195, 1540)."""
    n, rest = cell.split("/")
    return int(n), int(rest.split(" ")[0])


for system in SYSTEMS:
    if system in SUMMARY:
        pooled = json.load(open(SUMMARY[system]))["pooled"]
        part = pooled["unanswerable_partition"]
        ceil_hits[system] = counts(pooled["ceiling_oracle_at_5"])
        table.append(dict(system=system,
            containment_at_1=pooled["answer_containment_at_1"],
            single_line_oracle_of_returns=pooled["ceiling_oracle_at_5"],
            containment_at_5=pooled["answer_containment_at_5"],
            lines_returned=pooled["lines_returned_mean"], chars_returned=pooled["chars_returned_mean"],
            abstained=part["abstained"], plausible_wrong=part["plausible_wrong"],
            irrelevant_wrong=part["irrelevant_wrong"],
            adversarial_leak=pooled["adversarial_leak_on_unanswerable"],
            false_abstention=pooled["false_abstention_on_answerable"],
            tokens_per_query=pooled["tokens_per_query_mean"],
            latency_ms_p50=pooled["latency_ms_p50"]))
        continue
    f = HERE / f"_rows_{system}.json"
    rows = [r for e in json.load(open(f)) for r in e["rows"]]
    p = H.summarize(rows, system, "pooled")
    part = p["unanswerable_partition"]
    ans = [r for r in rows if r["answerable"]]
    ceil_hits[system] = (sum(1 for r in ans if r["ceiling_hit"]), len(ans))
    table.append(dict(system=system,
        containment_at_1=p["answer_containment_at_1"], single_line_oracle_of_returns=p["ceiling_oracle_at_5"],
        containment_at_5=p["answer_containment_at_5"], lines_returned=p["lines_returned_mean"],
        chars_returned=p["chars_returned_mean"], abstained=part["abstained"],
        plausible_wrong=part["plausible_wrong"], irrelevant_wrong=part["irrelevant_wrong"],
        adversarial_leak=p["adversarial_leak_on_unanswerable"],
        false_abstention=p["false_abstention_on_answerable"],
        tokens_per_query=p["tokens_per_query_mean"], latency_ms_p50=p["latency_ms_p50"]))

# Mem0 truncated to the same five lines every other system returns.
d = json.load(open(CURVE / TEXTS["mem0"]))
rows5 = []
for sid, items in d.items():
    for r in items:
        t = r["texts"][:K]
        rows5.append({"category": r["category"], "answer": r.get("answer"), "adv": r.get("adv"),
                      "q": r["q"], "texts": t})
pct = lambda n, d_: f"{n}/{d_} ({100.0*n/d_:.1f}%)" if d_ else "n/a"
ans = [r for r in rows5 if r["category"] != 5 and r["answer"] is not None]
un = [r for r in rows5 if r["category"] == 5]
bucket = {}
for r in un:
    b = H.unanswerable_bucket({"question": r["q"], "adversarial_answer": r.get("adv")}, r["texts"], False)
    bucket[b] = bucket.get(b, 0) + 1
ceil_hits["mem0_truncated_to_5"] = (
    sum(1 for r in ans if any(H.answer_hit(r["answer"], [t]) for t in r["texts"])), len(ans))
table.append(dict(system="mem0_truncated_to_5",
    containment_at_1=pct(sum(1 for r in ans if H.answer_hit(r["answer"], r["texts"][:1])), len(ans)),
    single_line_oracle_of_returns=pct(sum(1 for r in ans if any(H.answer_hit(r["answer"], [t]) for t in r["texts"])), len(ans)),
    containment_at_5=pct(sum(1 for r in ans if H.answer_hit(r["answer"], r["texts"])), len(ans)),
    lines_returned=round(sum(len(r["texts"]) for r in rows5) / len(rows5), 2),
    chars_returned=round(sum(sum(len(t) for t in r["texts"]) for r in rows5) / len(rows5), 1),
    abstained=pct(bucket.get("abstained", 0), len(un)),
    plausible_wrong=pct(bucket.get("plausible_wrong", 0), len(un)),
    irrelevant_wrong=pct(bucket.get("irrelevant_wrong", 0), len(un)),
    adversarial_leak=pct(sum(1 for r in un if r.get("adv") and H.answer_hit(r["adv"], r["texts"])), len(un)),
    false_abstention=pct(sum(1 for r in ans if not r["texts"]), len(ans)),
    # This row returns the same five lines as dense (checked: the texts are identical for all 1,986
    # questions), so it prints dense's token count rather than a second measurement of the same text.
    # Open disagreement, not resolved here: ntokens() over those texts gives 103.6 today, against the
    # 83.5 the dense row carries, so one of the two was measured over different text or a different
    # tokenizer. The published cell is kept and the question is recorded in the commit message.
    tokens_per_query=next(r["tokens_per_query"] for r in table if r["system"] == "dense"),
    latency_ms_p50=""))

# One basis for every row: the retriever's top 5 with the system's own gate, threshold or truncation
# removed. The rules gate shares its store and embedding with the neural path, so its ungated basis is
# that row; Mem0's is its first five lines.
COMMON = {"neuro": "neuro_neural", "neuro_neural": "neuro_neural", "bm25": "bm25",
          "dense": "dense", "mem0": "mem0_truncated_to_5", "mem0_truncated_to_5": "mem0_truncated_to_5"}
BASIS = {"neuro": "retriever top-5, gate bypassed", "neuro_neural": "own top-5, no gate",
         "bm25": "own top-5, no gate", "dense": "own top-5, no gate",
         "mem0": "own first-5, tail dropped", "mem0_truncated_to_5": "own first-5, tail dropped"}
for r in table:
    hits, tot = ceil_hits[COMMON[r["system"]]]
    r["ceiling_common_basis"] = pct(hits, tot)
    r["ceiling_basis"] = BASIS[r["system"]]
    r["containment_basis"] = ("own returned lines, up to 20 (not 5)" if r["system"] == "mem0"
                              else "own returned lines, up to 5")
order = ["system", "containment_at_1", "single_line_oracle_of_returns", "ceiling_common_basis",
         "containment_at_5", "containment_basis", "lines_returned", "chars_returned", "abstained",
         "plausible_wrong", "irrelevant_wrong", "adversarial_leak", "false_abstention",
         "tokens_per_query", "latency_ms_p50", "ceiling_basis"]
table = [{k: r[k] for k in order} for r in table]

cols = list(table[0])
with open(HERE / "unified_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(table)
widths = [max(len(c), *(len(str(r[c])) for r in table)) for c in cols]
print(" | ".join(c.ljust(x) for c, x in zip(cols, widths)))
print("-|-".join("-"*x for x in widths))
for r in table: print(" | ".join(str(r[c]).ljust(x) for c, x in zip(cols, widths)))
