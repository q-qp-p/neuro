"""Pool unions at k=5 and k=20, on one denominator. See PRE_REGISTRATION-RANK.md.

Two numbers in this package look inconsistent at a glance and are at different k: the overlap analysis
reports a union of 493 answer-bearing questions across the five systems, and the rank analysis reports 503
for MiniLM dense alone. 493 is at k=5, 503 is at k=20. This script states both on the same denominator.

k=5 sources are the curve collectors (all five systems). k=20 sources are the rank runners (neural path,
dense, BM25). Mem0 is dense at both k (identical five-line sets, proven in the overlap analysis) and the
rules gate's retriever is the neural path, so neither adds a distinct pool at k=20.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent; REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H
H.STOP = H.STOP_V2
CURVE = BENCH / "locomo_refusal_curve"
K5 = {"neuro": "neuro.json", "neuro_neural": "rules_off.json", "bm25": "bm25.json",
      "dense": "dense.json", "mem0": "mem0_texts.json"}
K20 = {"neuro_neural": "/tmp/rank_neuro.json", "dense": "/tmp/rank_dense.json", "bm25": "/tmp/rank_bm25.json"}

ref = {}
for path in K5.values():
    for sid, rows in json.load(open(CURVE / path)).items():
        for r in rows:
            ref[(sid, r["q"])] = r.get("answer")

def load(path, k):
    out = {}
    for sid, rows in json.load(open(path)).items():
        for r in rows:
            out[(sid, r["q"])] = r["texts"][:k]
    return out

def bearing_set(rows):
    out = set()
    for k, texts in rows.items():
        a = ref.get(k)
        if a is None or CAT.get(k) == 5:
            continue
        if any(H.answer_hit(a, [t]) for t in texts):
            out.add(k)
    return out

r5 = {s: load(CURVE / f, 5) for s, f in K5.items()}
r20 = {s: load(p, 20) for s, p in K20.items()}
CAT = {}
for path in K5.values():
    for sid, rows in json.load(open(CURVE / path)).items():
        for r in rows:
            CAT[(sid, r["q"])] = r.get("category")
# denominator: distinct answerable keys with a gold answer, the same one the ceiling column uses
den = len([k for k, a in ref.items() if a is not None and CAT.get(k) != 5])
res = {"denominator": den, "k5": {}, "k20": {}}
print("%-14s %7s %7s" % ("system", "k=5", "k=20"))
for s in ("neuro", "neuro_neural", "bm25", "dense", "mem0"):
    b5 = len(bearing_set(r5[s])); res["k5"][s] = b5
    b20 = len(bearing_set(r20[s])) if s in r20 else None
    res["k20"][s] = b20
    print("%-14s %7d %7s" % (s, b5, b20 if b20 is not None else "-"))
u5 = set().union(*(bearing_set(r5[s]) for s in r5))
u20 = set().union(*(bearing_set(r20[s]) for s in r20))
res.update({"union_k5": len(u5), "union_k20": len(u20),
            "union_k5_pct": round(100*len(u5)/den, 1), "union_k20_pct": round(100*len(u20)/den, 1)})
print("\ndenominator, answerable questions with a gold answer: %d" % den)
print("union at k=5 : %d (%.1f%%), all five systems" % (len(u5), 100*len(u5)/den))
print("union at k=20: %d (%.1f%%), the three distinct retrievers" % (len(u20), 100*len(u20)/den))
print("k=20 adds %d questions to the union" % (len(u20) - len(u5)))
json.dump(res, open(HERE / "pool_union.json", "w"), indent=1)
print("wrote pool_union.json")
