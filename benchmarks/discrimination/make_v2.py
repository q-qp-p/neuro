"""ADN-388 v2: the same 388 questions, with the `why` column recomputed under the v2 stop list.

The question set does not change - that would be a different ruler. Only the explanatory text changes:
v1 reported the question's content words absent from memory using a 23-word stop list, so function words
like does/many/what appeared in that list. v2 uses scikit-learn's ENGLISH_STOP_WORDS. Every row is also
re-checked against the hard filter under v2, and any row that would now fail is reported rather than
silently dropped.
"""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks')
sys.path.insert(0, str(BENCH / 'locomo_fact_recall'))
import harness as H

DATA = BENCH / 'locomo_fact_recall' / 'data' / 'locomo10.json'
d = json.load(open(DATA))
mem = {}
for s in d:
    lines = []
    for sk in sorted(s['observation'], key=lambda x: int(re.findall(r'\d+', x)[0])):
        for spk, facts in s['observation'][sk].items():
            for f in facts: lines.append(f[0].strip())
    mem[s['sample_id']] = set(re.findall(r"[a-z0-9']+", " ".join(lines).lower()))

# Closed class of interrogatives and auxiliaries: absent from statement-style memories by nature, so
# listing them says nothing about why the question is unanswerable. Reported separately, so the raw list
# stays complete and the informative words are visible.
FRAME = set('''a an the does do did is are was were has have had how what when where which who whom whose why
many much any some of to in on at for with about and or by from as be been'''.split())

rows = list(csv.DictReader(open(HERE / 'negatives.csv')))
out, failed = [], 0
for r in rows:
    q = r['question']; mw = mem[r['conversation']]
    content = {w for w in H.WORD.findall(q.lower()) if w not in H.STOP_V2}
    absent = sorted(content - mw)
    if not absent:                      # every content word is in the memory: the contaminated shape
        failed += 1
        continue
    key = [w for w in absent if w not in FRAME]
    out.append(dict(conversation=r['conversation'], family=r['family'], question=q,
                    absent_key_words=' '.join(key),
                    why=(f"absent from this conversation's memories (v2 stop list = scikit-learn "
                         f"ENGLISH_STOP_WORDS): content words {absent}; informative words {key}")))
with open(HERE / 'negatives_v2.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['conversation','family','question','absent_key_words','why'])
    w.writeheader(); w.writerows(out)

# handoff file, same questions and labels, v2 why text
pos = []
for s in d:
    for q in H.load_locomo(s['sample_id']):
        if q['category'] == 5: continue
        pos.append(dict(sample_id=s['sample_id'], question=q['question'], label=1,
                        family='locomo_answerable',
                        why="LoCoMo's own answerable question (category != 5), unchanged"))
neg = [dict(sample_id=r['conversation'], question=r['question'], label=0, family=r['family'], why=r['why'])
       for r in out]
with open(HERE / 'adn388_v2.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['sample_id','question','label','family','why'])
    w.writeheader(); w.writerows(pos + neg)
print("negatives kept", len(out), "of", len(rows), "| dropped by the v2 hard filter:", failed)
print("wrote negatives_v2.csv and adn388_v2.csv")
