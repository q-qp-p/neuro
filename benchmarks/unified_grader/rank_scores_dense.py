import json, re, sys
sys.path.insert(0,'/tmp/neuro_main/benchmarks/locomo_fact_recall'); sys.path.insert(0,'/tmp/neuro_main')
import harness as H
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
DATA=Path('/tmp/neuro_main/benchmarks/locomo_fact_recall/data/locomo10.json')
K=20
d=json.load(open(DATA))
model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
out={}
for s in d:
    sid=s['sample_id']; lines=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: lines.append(f[0].strip())
    F=model.encode(lines, normalize_embeddings=True, batch_size=64)
    qa=H.load_locomo(sid)
    Q=model.encode([q['question'] for q in qa], normalize_embeddings=True, batch_size=64)
    rows=[]
    for i,q in enumerate(qa):
        sims=F@Q[i]; idx=np.argsort(-sims)[:K]
        rows.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                     "scores":[float(sims[j]) for j in idx],
                     "texts":[lines[int(j)] for j in idx]})
    out[sid]=rows; print("dense", sid, len(rows), flush=True)
json.dump(out, open('/tmp/rank_dense.json','w'))
