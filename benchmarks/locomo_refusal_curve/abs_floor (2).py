"""One question: if the gate's floor were absolute instead of a ratio against the best score in the
pool, would the MiniLM-candidate run stop collapsing?

The floor is a local variable inside the recall path, so this loads mcp_server.py's source, replaces
`pv_ratio = 0.45 if is_broad else 0.78` with `pv_ratio = 0.0` (making the floor max(min_mv, 0), the
absolute 2.5 mV floor), and execs the module under a new name. The repo is not touched.

configs: fts_ratio (control), fts_abs, dense_ratio (control), dense_abs (the question)
"""
import json, re, sys, tempfile, types
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks')
REPO = Path('/tmp/neuro_main')
sys.path.insert(0, str(BENCH / 'locomo_fact_recall'))
sys.path.insert(0, str(REPO))
import harness as H
from sentence_transformers import SentenceTransformer

K = 5
DATA = BENCH / 'locomo_fact_recall' / 'data' / 'locomo10.json'
d = json.load(open(DATA))
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')

def load_module(absolute):
    src = (REPO / 'brain_memory' / 'mcp_server.py').read_text()
    if absolute:
        src = src.replace("pv_ratio = 0.45 if is_broad else 0.78", "pv_ratio = 0.0 if is_broad else 0.0")
        assert "pv_ratio = 0.0" in src
    mod = types.ModuleType('mcp_abs' if absolute else 'mcp_ratio')
    mod.__package__ = 'brain_memory'
    mod.__file__ = str(REPO / 'brain_memory' / 'mcp_server.py')
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    return mod

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

cfg, mode = sys.argv[1], sys.argv[2]
absolute = cfg.endswith('abs')
mod = load_module(absolute)
OUT = HERE / f'floor_{cfg}.json'
store = json.load(open(OUT)) if OUT.exists() else {}

for s in d:
    sid = s['sample_id']
    if sid in store: continue
    lines = lines_for(s); qa = H.load_locomo(sid)
    m = mod.PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/'m.json')
    for l in lines: m.remember(l)
    if mode == 'dense':
        con = m.store._ensure_open()
        rows = con.execute("SELECT id, turn_idx, text, neg, seq_json, ents_json, core_tokens_json FROM episodes").fetchall()
        by_text = {}
        for r in rows: by_text.setdefault(str(r[2]).strip(), r)
        texts = list(by_text.keys())
        F = model.encode(texts, normalize_embeddings=True, batch_size=32)
        Q = model.encode([q['question'] for q in qa], normalize_embeddings=True, batch_size=32)
        qi = {q['question']: i for i, q in enumerate(qa)}
        def _select(self, query, total_docs, candidate_limit, superseded_flag=0, _F=F,_Q=Q,_qi=qi,_bt=by_text):
            i = _qi.get(query)
            if i is None: return []
            idx = np.argsort(-(_F @ _Q[i]))[:max(candidate_limit, 64)]
            return [_bt[j] for j in idx if j in _bt]
        m.store._select_fts_candidates = _select.__get__(m.store)
    out = []
    for q in qa:
        r = m.recall(q['question'], top_k=K)
        hits = r.get('hits', [])
        out.append({"q": q['question'], "category": q['category'], "answer": q.get('answer'),
                    "adv": q.get('adversarial_answer'),
                    "score": (hits[0]['score_mv'] if hits else None),
                    "texts": [h['text'] for h in hits]})
    store[sid] = out
    print(cfg, sid, len(out), flush=True)
    json.dump(store, open(OUT, 'w'))
