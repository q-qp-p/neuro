"""Where the answer-bearing line sits in each system's own scoring. See PRE_REGISTRATION-RANK.md.

Inputs: /tmp/rank_neuro.json (neural path, store score_mv, top 20 scored candidates) and
/tmp/rank_dense.json (MiniLM cosine, top 20).
Outputs: rank_distribution.json and a printed table.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent; REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H
H.STOP = H.STOP_V2
K = 20
SRC = {"neuro_neural": "/tmp/rank_neuro.json", "dense": "/tmp/rank_dense.json"}

def load(p):
    d = json.load(open(p))
    return {(sid, r["q"]): r for sid, rows in d.items() for r in rows}

R = {k: load(v) for k, v in SRC.items()}
keys = sorted(set(R["neuro_neural"]) & set(R["dense"]))

def first_rank(row):
    for i, t in enumerate(row["texts"]):
        if row.get("answer") is not None and H.answer_hit(row["answer"], [t]):
            return i + 1
    return None

ans = [k for k in keys if R["neuro_neural"][k]["category"] != 5 and R["neuro_neural"][k]["answer"] is not None]
print("answerable questions:", len(ans))
out = {"answerable": len(ans), "k": K, "systems": {},
       "denominator_note": (
           "Every percentage below is a share of the questions in its own column, NOT of all answerable "
           "questions: 'of the 448 (neural path) / 503 (dense) questions where the gold line is somewhere "
           "in that system's top 20'. The denominator for the whole file is %d distinct answerable "
           "questions (1,540 counted per question, less 12 questions that repeat their text inside their "
           "own conversation)." % len(ans))}
for s in SRC:
    ranks = {k: first_rank(R[s][k]) for k in ans}
    pool5 = sum(1 for k in ans if ranks[k] and ranks[k] <= 5)
    pool20 = sum(1 for k in ans if ranks[k] is not None)
    inc = [ranks[k] for k in ans if ranks[k] is not None]
    cum = {f"<={r}": sum(1 for x in inc if x <= r) for r in (1, 2, 3, 5, 10, 20)}
    out["systems"][s] = {"pool_at_5": pool5, "pool_at_20": pool20, "included": len(inc),
                         "cumulative": cum,
                         "cumulative_pct": {c: round(100*v/len(inc), 1) for c, v in cum.items()}}
    print(f"\n{s}: gold in top-5 {pool5}/{len(ans)} ({100*pool5/len(ans):.1f}%), "
          f"in top-20 {pool20}/{len(ans)} ({100*pool20/len(ans):.1f}%)")
    print("  of the %d questions with gold somewhere in the top 20, first answer-bearing rank:" % len(inc))
    for c, v in cum.items():
        print(f"    rank {c:>3}: {v:4d} ({100*v/len(inc):5.1f}%)")

shared = [k for k in ans if (first_rank(R["neuro_neural"][k]) or 99) <= 5 and (first_rank(R["dense"][k]) or 99) <= 5]
print("\nbar-aligned check on the shared top-5 questions: %d" % len(shared))
for s in SRC:
    r1 = sum(1 for k in shared if first_rank(R[s][k]) == 1)
    out["systems"][s]["shared"] = len(shared); out["systems"][s]["shared_rank1"] = r1
    print("  %-12s rank-1 %d/%d (%.1f%%)" % (s, r1, len(shared), 100*r1/len(shared)))

print("\nk=5 -> k=20 pool recall gain:")
for s in SRC:
    p5 = out["systems"][s]["pool_at_5"]; p20 = out["systems"][s]["pool_at_20"]
    print("  %-12s +%d questions (%+.1f points)" % (s, p20-p5, 100*(p20-p5)/len(ans)))
    late = [first_rank(R[s][k]) for k in ans if (first_rank(R[s][k]) or 0) > 5]
    out["systems"][s]["late"] = {"n": len(late), "median_rank": sorted(late)[len(late)//2] if late else None,
                                 "ranks_6_10": sum(1 for x in late if x <= 10),
                                 "ranks_11_20": sum(1 for x in late if x > 10)}
    print("    of those, ranks 6-10: %d, 11-20: %d" % (out["systems"][s]["late"]["ranks_6_10"], out["systems"][s]["late"]["ranks_11_20"]))
json.dump(out, open(HERE / "rank_distribution.json", "w"), indent=1)
print("\nwrote rank_distribution.json")
