import json, re, sys
sys.path.insert(0,'/tmp/neuro_main/benchmarks/locomo_fact_recall'); sys.path.insert(0,'/tmp/neuro_main')
import harness as H
from pathlib import Path
import tempfile
DATA=Path('/tmp/neuro_main/benchmarks/locomo_fact_recall/data/locomo10.json')
K=20
d=json.load(open(DATA))
out={}
from brain_memory.mcp_server import PersistentNeuroMCP
for s in d:
    sid=s['sample_id']; lines=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: lines.append(f[0].strip())
    qa=H.load_locomo(sid)
    m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/"m.json")
    for l in lines: m.remember(l)
    rows=[]
    for q in qa:
        with m._file_lock():
            m._sync_from_disk_unlocked()
            total,_=m.store.counts()
            hits=m.store.recall_candidates(q['question'], top_k=K, candidate_limit=max(150,K*4), superseded_flag=0)[:K]
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                     "scores":[float(h["score_mv"]) for h in hits],
                     "texts":[str(h["text"]).strip() for h in hits]})
    out[sid]=rows; print("neuro", sid, len(rows), flush=True)
json.dump(out, open('/tmp/rank_neuro.json','w'))
