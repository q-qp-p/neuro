"""Score every existing signal against the clean discrimination set.

Signals (all specified before this set existed; none is tuned here):
  coverage_retrieved  fraction of the question's content tokens present in the top-5 retrieved lines
  coverage_memory     fraction of the question's content tokens present anywhere in the memory
  top_mv              Neuro's own top candidate score (score_mv), FTS5 path
  cosine              MiniLM cosine of the top-1 candidate
  recon_err           least-squares reconstruction residual of the question from the top-5, negated so
                      that higher always means "looks answerable"

Not available here: population share and surprisal reduction are the research lead's implementations.
The set is published so they can be run against it; no number is invented for them.
"""
import csv, json, re, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks'); REPO = Path('/tmp/neuro_main')
sys.path.insert(0, str(BENCH / 'locomo_fact_recall')); sys.path.insert(0, str(REPO))
import harness as H
from brain_memory.mcp_server import PersistentNeuroMCP
from sentence_transformers import SentenceTransformer

DATA = BENCH / 'locomo_fact_recall' / 'data' / 'locomo10.json'
d = json.load(open(DATA))
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
negs = list(csv.DictReader(open(HERE / 'negatives.csv')))
by_conv = {}
for r in negs: by_conv.setdefault(r['conversation'], []).append(r)

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

def residual(qv, F):
    sims = F @ qv; idx = np.argsort(-sims)[:5]; A = F[idx]
    c,_,_,_ = np.linalg.lstsq(A.T, qv, rcond=None)
    return float(np.linalg.norm(qv - A.T @ c) / (np.linalg.norm(qv) or 1.0)), float(sims[idx[0]]), [int(i) for i in idx]

rows = []
for s in d:
    sid = s['sample_id']; mem = lines_for(s); qa = H.load_locomo(sid)
    F = model.encode(mem, normalize_embeddings=True, batch_size=32)
    memtok = set(re.findall(r"[a-z0-9]+", " ".join(mem).lower()))
    m = PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/'m.json')
    for l in mem: m.remember(l)
    items = [(q['question'], 1) for q in qa if q['category'] != 5]
    items += [(r['question'], 0) for r in by_conv.get(sid, [])]
    Q = model.encode([q for q,_ in items], normalize_embeddings=True, batch_size=32)
    for i,(q,label) in enumerate(items):
        err, cos, idx = residual(Q[i], F)
        texts = [mem[j] for j in idx]
        r = m.recall(q, top_k=5)
        content = {t for t in H.WORD.findall(q.lower()) if t not in H.STOP}
        rows.append(dict(conversation=sid, label=label, question=q,
                         coverage_retrieved=H.question_overlap(q, texts),
                         coverage_memory=len(content & memtok)/max(1,len(content)),
                         top_mv=(r['hits'][0]['score_mv'] if r.get('hits') else 0.0),
                         cosine=cos, recon_err=-err))
json.dump(rows, open(HERE/'signal_rows.json','w'))

def auc(scores, labels):
    scores=np.asarray(scores,float); labels=np.asarray(labels,int)
    order=np.argsort(scores); ranks=np.empty(len(scores)); ranks[order]=np.arange(1,len(scores)+1)
    n1=labels.sum(); n0=len(labels)-n1
    return (ranks[labels==1].sum()-n1*(n1+1)/2)/(n1*n0)

labels=[r['label'] for r in rows]
print("positives", sum(labels), "negatives", len(labels)-sum(labels))
print("\nAUC on the clean discrimination set (0.5 = chance, higher = better separation):")
for k in ('coverage_retrieved','coverage_memory','top_mv','cosine','recon_err'):
    a=auc([r[k] for r in rows], labels); print("  %-18s %.3f" % (k, max(a,1-a)))
