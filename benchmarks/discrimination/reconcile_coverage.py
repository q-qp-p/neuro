"""Reconcile the coverage number: same questions, four pools/definitions, one table.

coverage(q, texts) = |content_tokens(q) ∩ tokens(union of texts)| / |content_tokens(q)|
content_tokens = WORD.findall(q.lower()) minus harness.STOP (23 words, listed below)
Pools: MiniLM top-5 (what signals.py used), Neuro FTS5 top-5, and top-1 of each.
Also the variant with all question words (no stopword removal), and the 0.50-encoder variant is the
research lead's store-internal notion, which this script cannot reproduce and does not fake.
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
rows = list(csv.DictReader(open(HERE / 'adn388.csv')))
by_conv = {}
for r in rows: by_conv.setdefault(r['sample_id'], []).append(r)

def lines_for(s):
    out=[]
    for sk in sorted(s['observation'], key=lambda x:int(re.findall(r'\d+',x)[0])):
        for spk,facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

def cov(q, texts, stop):
    toks=[t for t in H.WORD.findall(q.lower()) if t not in stop]
    if not toks: return 0.0
    hay=set(H.norm(" \n ".join(texts)).split())
    return len([t for t in toks if t in hay])/len(toks)

def auc(scores, labels):
    s=np.asarray(scores,float); l=np.asarray(labels,int)
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    n1=l.sum(); n0=len(l)-n1
    return (r[l==1].sum()-n1*(n1+1)/2)/(n1*n0)

out=[]
for s in d:
    sid=s['sample_id']; mem=lines_for(s); items=by_conv.get(sid,[])
    F=model.encode(mem, normalize_embeddings=True, batch_size=32)
    Q=model.encode([r['question'] for r in items], normalize_embeddings=True, batch_size=32)
    m=PersistentNeuroMCP(store_path=Path(tempfile.mkdtemp())/'m.json')
    for l in mem: m.remember(l)
    for i,r in enumerate(items):
        q=r['question']
        idx=np.argsort(-(F@Q[i]))[:5]
        dense5=[mem[j] for j in idx]
        hits=m.recall(q, top_k=5).get('hits',[])
        neuro5=[h['text'] for h in hits]
        out.append(dict(label=int(r['label']),
                        dense5=cov(q,dense5,H.STOP), dense1=cov(q,dense5[:1],H.STOP),
                        neuro5=cov(q,neuro5,H.STOP), neuro1=cov(q,neuro5[:1],H.STOP),
                        dense5_all=cov(q,dense5,set()), neuro5_all=cov(q,neuro5,set())))
labels=[r['label'] for r in out]
print("questions", len(out), "positives", sum(labels))
print("\ncoverage definition variants, AUC on ADN-388:")
for k in ('dense5','dense1','neuro5','neuro1','dense5_all','neuro5_all'):
    print("  %-12s %.3f" % (k, max(auc([r[k] for r in out], labels), 1-auc([r[k] for r in out], labels))))
json.dump(out, open(HERE/'coverage_variants.json','w'))
