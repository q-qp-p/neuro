"""Pairwise overlap of returned line sets and of answer-bearing sets across the five systems.

See PRE_REGISTRATION-OVERLAP.md: definitions and thresholds were fixed before this ran.

DATA-SOURCE CORRECTION (recorded before the numbers were looked at): the pre-registration named
`_rows_<system>.json` as the source and asserted each row carries `texts`, `answer` and `ceiling_hit`.
It does not: those files carry only the graded scalars (no question text, no returned lines), so the
join and the line-set Jaccard are impossible from them. The same corpus, the same systems and the same
k=5 retrievals are re-read from the collectors' saved texts in ../../curve/ (neuro.json, rules_off.json,
bm25.json, dense.json, mem0_texts.json) and `ceiling_hit` is recomputed here with harness.answer_hit under
the v2 stop list. As a check that these are the same retrievals as the unified table, the containment and
ceiling columns are recomputed from these texts and printed next to unified_table.csv.
"""
import csv, json, sys
from itertools import combinations
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent; REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H
H.STOP = H.STOP_V2

CURVE = BENCH / "locomo_refusal_curve"
if not (CURVE / "neuro.json").exists():
    CURVE = Path("/workspace/neuro-bench/curve")
FILES = {"neuro": "neuro.json", "neuro_neural": "rules_off.json", "bm25": "bm25.json",
         "dense": "dense.json", "mem0": "mem0_texts.json"}
SYSTEMS = list(FILES)
K = 5

def load(name):
    d = json.load(open(CURVE / FILES[name]))
    out = {}
    for sid, rows in d.items():
        for r in rows:
            out[(sid, r["q"])] = r
    return out

rows = {s: load(s) for s in SYSTEMS}
all_keys = sorted(set.intersection(*(set(v) for v in rows.values())))
# Denominator: distinct (conversation, question) pairs that are answerable and carry a gold answer. This is
# the same denominator the ceiling column uses, so an answer-bearing count here and a ceiling percentage
# there are the same quantity. It is 1,528 rather than 1,540 because 12 questions repeat their text inside
# their own conversation and collapse into one key.
keys = [k for k in all_keys if rows["dense"][k]["category"] != 5 and rows["dense"][k]["answer"] is not None]
print("questions joined across all five systems: %d (%d answerable, the denominator)" % (len(all_keys), len(keys)))

print("\nrecomputed from these texts (v2 grader) vs unified_table.csv:")
uni = {r["system"]: r for r in csv.DictReader(open(HERE / "unified_table.csv"))}
for s in SYSTEMS:
    rs = [rows[s][k] for k in keys]
    ans = [r for r in rs if r["category"] != 5 and r["answer"] is not None]
    a1 = sum(1 for r in ans if H.answer_hit(r["answer"], r["texts"][:1]))
    a5 = sum(1 for r in ans if H.answer_hit(r["answer"], r["texts"]))
    ce = sum(1 for r in ans if any(H.answer_hit(r["answer"], [t]) for t in r["texts"][:K]))
    n = len(ans)
    u = uni.get(s, {})
    print("  %-12s @1 %5.1f%% (table %s)  @5 %5.1f%% (table %s)  ceiling over first 5 %5.1f%% "
          "(table within-system %s, common basis %s)" % (
        s, 100*a1/n, u.get("containment_at_1", "?"), 100*a5/n, u.get("containment_at_5", "?"),
        100*ce/n, u.get("ceiling_within_system", "?"), u.get("ceiling_common_basis", "?")))

line_j = {}
for a, b in combinations(SYSTEMS, 2):
    vals = []
    for k in keys:
        A = set(rows[a][k]["texts"][:K]); B = set(rows[b][k]["texts"][:K])
        vals.append(len(A & B) / len(A | B) if (A | B) else 0.0)
    line_j[(a, b)] = sum(vals) / len(vals)

A = {s: {k for k in keys if rows[s][k]["answer"] is not None
         and any(H.answer_hit(rows[s][k]["answer"], [t]) for t in rows[s][k]["texts"][:K])}
     for s in SYSTEMS}
print("\nanswer-bearing set sizes (gold present in some returned line):")
for s in SYSTEMS:
    print("  %-12s %4d/%d (%.1f%%)" % (s, len(A[s]), len(keys), 100*len(A[s])/len(keys)))
union = set().union(*A.values()); every = set.intersection(*A.values())
print("  union        %4d | in every system: %d" % (len(union), len(every)))

pool_j = {}
for a, b in combinations(SYSTEMS, 2):
    inter = len(A[a] & A[b]); uni_ = len(A[a] | A[b])
    pool_j[(a, b)] = inter / uni_ if uni_ else 0.0

parent = {s: s for s in SYSTEMS}
def find(x):
    while parent[x] != x: x = parent[x]
    return x
for (a, b), j in pool_j.items():
    if j >= 0.5: parent[find(a)] = find(b)
comps = {}
for s in SYSTEMS: comps.setdefault(find(s), []).append(s)

excl = {s: len(A[s] - set().union(*[A[t] for t in SYSTEMS if t != s])) for s in SYSTEMS}

distinct_counts = []
for k in keys:
    sets = set()
    for s in SYSTEMS:
        t = tuple(sorted(set(rows[s][k]["texts"][:K])))
        if t and any(H.answer_hit(rows[s][k]["answer"], [x]) for x in t):
            sets.add(t)
    if sets: distinct_counts.append(len(sets))
print("\nsupplementary: over the %d questions where at least one system's returned lines contain gold," % len(distinct_counts))
print("  mean distinct answer-bearing line-sets per question: %.2f" % (sum(distinct_counts)/len(distinct_counts)))
from collections import Counter
print("  distribution:", dict(sorted(Counter(distinct_counts).items())))

# ---- exact-set agreement (how often two systems returned the identical first-K set)
print("\nquestions with an identical first-%d line set:" % K)
for a, b in combinations(SYSTEMS, 2):
    same = sum(1 for k in keys if set(rows[a][k]["texts"][:K]) == set(rows[b][k]["texts"][:K]))
    print("  %-12s %-12s %4d/%d (%.1f%%)" % (a, b, same, len(keys), 100*same/len(keys)))

# ---- mem0 returns ~20 lines; every "at 5" column in the table is oracle over all of them
print("\nmem0 line-count and truncation check:")
mn = [len(rows["mem0"][k]["texts"]) for k in keys]
print("  mean lines returned by mem0: %.2f (min %d, max %d)" % (sum(mn)/len(mn), min(mn), max(mn)))
ans = [rows["mem0"][k] for k in keys if rows["mem0"][k]["category"] != 5 and rows["mem0"][k]["answer"] is not None]
n = len(ans)
def pct(f): return 100*sum(1 for r in ans if f(r))/n
print("  mem0 over all returned lines : @1 %.1f%%  @5 %.1f%%  ceiling %.1f%%" % (
    pct(lambda r: H.answer_hit(r["answer"], r["texts"][:1])),
    pct(lambda r: H.answer_hit(r["answer"], r["texts"])),
    pct(lambda r: any(H.answer_hit(r["answer"], [t]) for t in r["texts"]))))
print("  mem0 truncated to first %d    : @1 %.1f%%  @5 %.1f%%  ceiling %.1f%%" % (K,
    pct(lambda r: H.answer_hit(r["answer"], r["texts"][:1])),
    pct(lambda r: H.answer_hit(r["answer"], r["texts"][:K])),
    pct(lambda r: any(H.answer_hit(r["answer"], [t]) for t in r["texts"][:K]))))

print("\nline-set Jaccard (first %d lines):" % K)
print("            " + "".join(f"{s:>13}" for s in SYSTEMS))
for a in SYSTEMS:
    print(f"{a:>12}" + "".join(f"{line_j.get((a,b), line_j.get((b,a), 1.0)):>13.3f}" for b in SYSTEMS))
print("\nanswer-bearing pool Jaccard:")
print("            " + "".join(f"{s:>13}" for s in SYSTEMS))
for a in SYSTEMS:
    print(f"{a:>12}" + "".join(f"{pool_j.get((a,b), pool_j.get((b,a), 1.0)):>13.3f}" for b in SYSTEMS))
print("\ndistinct pools at Jaccard >= 0.5:", len(comps), "->", list(comps.values()))
print("exclusive answer-bearing questions:", excl)

with open(HERE / "overlap_matrix.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair_type", "system_a", "system_b", "jaccard"])
    for (a, b), v in line_j.items(): w.writerow(["line_set", a, b, round(v, 4)])
    for (a, b), v in pool_j.items(): w.writerow(["answer_bearing", a, b, round(v, 4)])
    for s in SYSTEMS: w.writerow(["exclusive_answer_bearing", s, "", excl[s]])
    for s in SYSTEMS: w.writerow(["answer_bearing_size", s, "", len(A[s])])
print("\nwrote overlap_matrix.csv")
