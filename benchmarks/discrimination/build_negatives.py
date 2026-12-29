"""Clean discrimination set: same entity, different attribute, in words the memory does not use.

Specification (research lead's note, 29 Dec 2026): unanswerable questions that are NOT lexically derived
from the memory they are nearest to. Same entity, different attribute, phrased in words the memory does
not use, verified mechanically by checking that the question's content words are not all present in the
memory it is nearest to.

Construction:
  1. entity = a speaker who appears in that conversation's memories (so the entity is genuinely present)
  2. attribute = one whose vocabulary never occurs anywhere in that conversation's memories
  3. phrasing = an ordinary-word template, not the conversation's own nouns
  4. HARD FILTER: reject any candidate whose content words are ALL present in the memory it is nearest to
     (that is the contaminated shape this set exists to avoid). The number of candidates rejected by this
     filter is reported, not hidden.

Every row ships with `why`: which check ran and what it returned.
Positives are LoCoMo's own answerable questions (all non-category-5), unchanged.
"""
import csv, json, re, sys, random
from pathlib import Path
from collections import Counter
HERE = Path(__file__).resolve().parent
BENCH = Path('/tmp/neuro_main/benchmarks')
sys.path.insert(0, str(BENCH / 'locomo_fact_recall'))
import harness as H

DATA = BENCH / 'locomo_fact_recall' / 'data' / 'locomo10.json'
OUT = HERE / 'negatives.csv'
random.seed(20261229)
d = json.load(open(DATA))

def lines_for(s):
    out = []
    for sk in sorted(s['observation'], key=lambda x: int(re.findall(r'\d+', x)[0])):
        for spk, facts in s['observation'][sk].items():
            for f in facts: out.append(f[0].strip())
    return out

def words(t): return set(re.findall(r"[a-z0-9']+", t.lower()))

# attribute -> (question template, verification keywords: if any occurs, the attribute may be stated)
ATTRS = {
 'siblings':      ("How many brothers or sisters does {e} have?", {'brother','brothers','sister','sisters','sibling','siblings'}),
 'children':      ("Does {e} have any sons or daughters?",        {'son','sons','daughter','daughters','child','children','kid','kids'}),
 'salary':        ("What salary does {e} earn?",                  {'salary','wage','wages','income','earn','earns','earned','paid'}),
 'commute':       ("How does {e} travel to work?",                {'commute','commutes','commuting','drive','drives','driving','bus','train'}),
 'blood type':    ("What is {e} blood type?",                     {'blood'}),
 'shoe size':     ("What shoe size does {e} wear?",                {'shoe','shoes'}),
 'allergies':     ("What is {e} allergic to?",                    {'allergy','allergies','allergic'}),
 'height':        ("How tall is {e}?",                            {'height','tall','centimetres','centimeters','feet','inches'}),
 'weight':        ("How much does {e} weigh?",                    {'weight','weigh','weighs','kilograms','pounds','kilos'}),
 'birthday':      ("What month was {e} born in?",                 {'born','birthday','birth'}),
 'middle name':   ("What is {e} middle name?",                    {'middle','initial','initials'}),
 'eye colour':    ("What colour are {e} eyes?",                   {'eyes','eye','colour','color'}),
 'car':           ("What car does {e} drive?",                    {'car','cars','vehicle','toyota','honda','ford','sedan'}),
 'phone':         ("What is {e} phone number?",                   {'phone','mobile','number','cell'}),
 'email':         ("What is {e} email address?",                  {'email','mail','address'}),
 'employer':      ("Where does {e} work?",                        {'work','works','working','employer','company','job'}),
 'job title':     ("What is {e} job title?",                      {'title','position','role','manager','director'}),
 'school':        ("Which school did {e} attend?",                {'school','college','university','academy','studied','degree'}),
 'degree':        ("What degree does {e} hold?",                  {'degree','bachelor','master','phd','diploma','graduated'}),
 'diet':          ("Is {e} vegetarian or vegan?",                 {'vegetarian','vegan','diet','meat','carnivore'}),
 'medication':    ("What medication does {e} take?",              {'medication','medicine','pills','prescription','drug'}),
 'insurance':     ("Which insurance company does {e} use?",       {'insurance','insurer','policy','premium'}),
 'rent':          ("How much rent does {e} pay?",                 {'rent','mortgage','landlord','lease'}),
 'bank':          ("Which bank does {e} use?",                    {'bank','account','savings','checking'}),
 'passport':      ("Which country issued {e} passport?",          {'passport','visa','citizenship'}),
 'vaccination':   ("Which vaccinations has {e} had?",             {'vaccine','vaccination','vaccinated','jab','shot'}),
 'grandparent':   ("What is the name of {e} grandmother?",        {'grandmother','grandma','grandparent','grandfather','grandpa'}),
 'childhood pet': ("What pet did {e} have as a child?",           {'childhood','pet','pets','dog','cat','puppy','kitten'}),
 'first job':     ("What was {e} first job?",                     {'first','job','worked','career'}),
 'favourite':     ("What is {e} favourite colour?",               {'favourite','favorite','colour','color'}),
}

conv = {}
for s in d:
    sid = s['sample_id']; mem = lines_for(s)
    speakers = set()
    for sk in s['observation']: speakers |= set(s['observation'][sk].keys())
    conv[sid] = {'mem': mem, 'words': words(' '.join(mem)), 'speakers': sorted(speakers),
                 'qa': H.load_locomo(sid)}

STOP = H.STOP if hasattr(H, 'STOP') else set()
rows, rejected = [], Counter()
for sid, c in conv.items():
    memw = c['words']
    for attr, (tmpl, kws) in ATTRS.items():
        if kws & memw:                       # attribute vocabulary appears -> not safely unstated
            continue
        for sp in c['speakers']:
            q = tmpl.format(e=sp)
            content = {w for w in re.findall(r"[a-z0-9']+", q.lower())
                       if w not in STOP and w != sp.lower()}
            if not content: continue
            present = content & memw
            if present == content:           # HARD FILTER: every content word is in the memory
                rejected['all_content_words_present'] += 1
                continue
            rows.append(dict(conversation=sid, family='same_entity_other_attribute', question=q,
                             why=(f"entity '{sp}' is in this memory; none of {sorted(kws)} occurs in it, "
                                  f"so the attribute is never stated; content words absent from the memory: "
                                  f"{sorted(content - memw)}")))

with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['conversation','family','question','why'])
    w.writeheader(); w.writerows(rows)
print("negatives kept:", len(rows), "| rejected by the hard filter:", dict(rejected))
print(Counter(r['family'] for r in rows))
for r in rows[:6]: print("  ", r['question'])
