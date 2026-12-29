"""BM25 at k=20 with its returned lines, for the k=20 pool-union count. See pool_union.py."""
import json, re, sys
sys.path.insert(0,'/tmp/neuro_main/benchmarks/locomo_fact_recall'); sys.path.insert(0,'/tmp/neuro_main')
import harness as H
from pathlib import Path
DATA=Path('/tmp/neuro_main/benchmarks/locomo_fact_recall/data/locomo10.json')
K=20
d=json.load(open(DATA)); out={}
for s in d:
    sid=s['sample_id']; lines=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: lines.append(f[0].strip())
    qa=H.load_locomo(sid)
    e=H.BM25(re.sub(r"\W","",sid)[:12]); e.ingest(lines)
    rows=[]
    for q in qa:
        texts,ab,ms=e.query(q['question'], K)
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),"texts":texts})
    out[sid]=rows; print("bm25", sid, len(rows), flush=True)
json.dump(out, open('/tmp/rank_bm25.json','w'))
