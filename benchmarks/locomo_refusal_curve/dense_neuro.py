"""Dense encoder in place of FTS5 inside Neuro: MiniLM picks the candidates, Neuro's own receptor
scoring and every hand-written gate stay as they are. Only SQLiteNeuroStore._select_fts_candidates
is replaced, from a wrapper. Nothing in the repo changes.
"""
import json, re, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks')
REPO = Path('/tmp/neuro_main')
sys.path.insert(0, str(BENCH / "locomo_fact_recall"))
sys.path.insert(0, str(REPO))
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP
from sentence_transformers import SentenceTransformer

K=5; 
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
d=json.load(open(DATA))
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
OUT=HERE/'dense_neuro.json'
store=json.load(open(OUT)) if OUT.exists() else {}

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

for s in d:
    sid=s['sample_id']
    if sid in store: continue
    lines=lines_for(s); qa=H.load_locomo(sid)
    m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/"m.json")
    for l in lines: m.remember(l)
    con=m.store._ensure_open()
    rows=con.execute("SELECT id, turn_idx, text, neg, seq_json, ents_json, core_tokens_json FROM episodes").fetchall()
    by_text={}
    for r in rows: by_text.setdefault(str(r[2]).strip(), r)
    texts=list(by_text.keys())
    F=model.encode(texts, normalize_embeddings=True, batch_size=32)
    Q=model.encode([q['question'] for q in qa], normalize_embeddings=True, batch_size=32)
    q_index={q['question']:i for i,q in enumerate(qa)}
    def _select(self, query, total_docs, candidate_limit, superseded_flag=0, _F=F,_Q=Q,_qi=q_index,_bt=by_text):
        i=_qi.get(query)
        if i is None: return []
        sims=_F@_Q[i]
        idx=np.argsort(-sims)[:max(candidate_limit,64)]
        return [_bt[j] for j in idx if j in _bt]
    m.store._select_fts_candidates=_select.__get__(m.store)
    out=[]
    for q in qa:
        r=m.recall(q['question'], top_k=K)
        hits=r.get('hits',[])
        out.append({"q":q['question'],"category":q['category'],"answer":q.get('answer'),
                    "adv":q.get('adversarial_answer'),
                    "score":(hits[0]['score_mv'] if hits else None),
                    "texts":[h['text'] for h in hits]})
    store[sid]=out
    print('dense_neuro',sid,len(out),flush=True)
    json.dump(store,open(OUT,'w'))
