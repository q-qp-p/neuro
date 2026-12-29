"""Build adn388.csv: the handoff file for anyone running a signal against ADN-388.

Columns: sample_id, question, label, family, why
  label = 1 for an answerable question (LoCoMo's own, category != 5), 0 for an ADN-388 negative.
Positives are included so a runner needs no join against LoCoMo: load the CSV, group by sample_id,
rebuild that conversation's memory store, score each question, compute AUC on label.
"""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks')
sys.path.insert(0, str(BENCH / 'locomo_fact_recall'))
import harness as H

DATA = BENCH / 'locomo_fact_recall' / 'data' / 'locomo10.json'
d = json.load(open(DATA))
rows = []
for s in d:
    sid = s['sample_id']
    for q in H.load_locomo(sid):
        if q['category'] == 5:
            continue
        rows.append(dict(sample_id=sid, question=q['question'], label=1,
                         family='locomo_answerable',
                         why="LoCoMo's own answerable question (category != 5), unchanged"))
for r in csv.DictReader(open(HERE / 'negatives.csv')):
    rows.append(dict(sample_id=r['conversation'], question=r['question'], label=0,
                     family=r['family'], why=r['why']))
with open(HERE / 'adn388.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['sample_id','question','label','family','why'])
    w.writeheader(); w.writerows(rows)
from collections import Counter
print("wrote adn388.csv:", len(rows), "rows |", Counter(r['label'] for r in rows))
