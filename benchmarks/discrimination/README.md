# ADN-388: Attribute-Divergence Negatives, a clean discrimination set for memory recall

**Name**: ADN-388. **What it is**: 388 unanswerable questions over LoCoMo's ten conversations, where the
entity in the question genuinely appears in the memory, the attribute asked about never does, and the
question's wording avoids the memory's own nouns. **Why it exists**: LoCoMo's own category-5 negatives are
written from the memory's words, which inverts any lexical-relevance signal measured against them. **What
it is for**: any claim of the form "signal A discriminates better than signal B". **What it must not be
used for**: recall or refusal rates, which are counts over fixed labels and are unaffected by this defect.

Built 29 Dec 2026. The note that established the LoCoMo defect is the research lead's; this directory is
the replacement ruler and the re-run of every signal against it.

## How the negatives are built (`build_negatives.py`)

Specification followed: **same entity, different attribute, phrased in words the memory does not use,
verified mechanically by checking that the question's content words are not all present in the memory it
is nearest to.**

1. **Entity**: a speaker who genuinely appears in that conversation's memories, so the subject is present
   and the question is not about a stranger.
2. **Attribute**: one whose vocabulary never occurs anywhere in that conversation's memories. Thirty
   templates (siblings, salary, commute, blood type, employer, degree, medication, and so on), each with an
   explicit keyword set; a template is used only for a conversation where none of its keywords appears.
3. **Phrasing**: ordinary words, not the conversation's own nouns.
4. **Hard filter**: a candidate is rejected if every one of its content words is present in the memory it
   is nearest to - the contaminated shape this set exists to avoid. Rejections are reported, not hidden.

Result: **388 negatives kept, 6 rejected by the hard filter** across the ten conversations. Few are
rejected because step 2 already removes the attribute vocabulary, which is the point: the negatives are
unanswerable for a reason that has nothing to do with sharing rare words with the memory.

Every row of `negatives.csv` carries `why`: which check ran and what it returned, including the content
words absent from the memory. Any row can be verified by hand.

## v2 of the `why` column, and why the question set did not change

`negatives_v2.csv` and `adn388_v2.csv` are the v2 files. `make_v2.py` regenerates the explanation only:

- **The 388 questions are byte-identical to v1.** Changing the question set would be a different ruler,
  and every AUC in the table below would need re-measuring against it. 388 kept, 0 dropped, verified by
  comparing the question sets directly.
- **`why` is recomputed under the v2 stop list** (scikit-learn's `ENGLISH_STOP_WORDS`). v1 used the
  harness's 23-word list, so function words such as does, many and what appeared in the reported list of
  "content words absent from memory", which says nothing about why a question is unanswerable.
- **A new `absent_key_words` column** carries the informative part: the absent words minus a closed class
  of interrogatives and auxiliaries (`FRAME` in `make_v2.py`). The full list stays in `why` so nothing is
  hidden; the narrow column is what a reader should look at first.
- **The hard filter is re-checked under v2** and any row that would now fail is reported, not silently
  dropped. Zero rows failed.

v1 files are kept unedited: the AUCs in "Signals, re-run unchanged" were measured on `negatives.csv`.

Positives are LoCoMo's own answerable questions (all non-category-5), unchanged: 1,540.

## Files and columns

| file | rows | what it is |
|---|---|---|
| `negatives.csv` | 388 | the negatives only, the primary evidence: `conversation, family, question, why` |
| `adn388.csv` | 1,928 | **the handoff file**: negatives plus LoCoMo's answerable questions, ready to score. **Generated, not committed** - `python make_handoff.py` writes it from `negatives.csv` plus the public `locomo10.json`; 1,928 rows (1,540 label=1, 388 label=0) |
| `negatives_v2.csv` | 388 | the same negatives with `why` recomputed under the v2 stop list, plus an `absent_key_words` column |
| `adn388_v2.csv` | 1,928 | the handoff file with the same v2 `why` column |
| `signal_rows.json` | 1,928 | per-question signal values from `signals.py` |

`adn388.csv` columns (run `python make_handoff.py` first; the file is generated rather than shipped, so a stale copy cannot drift from the negatives it was built from):

| column | meaning |
|---|---|
| `sample_id` | the LoCoMo conversation the question belongs to (`conv-26` ... `conv-50`); build that conversation's memory store from it |
| `question` | the question text, verbatim |
| `label` | **1 = answerable** (LoCoMo's own, category != 5), **0 = unanswerable** (an ADN-388 negative) |
| `family` | `locomo_answerable`, or `same_entity_other_attribute` for the negatives |
| `why` | the check that was run for that row and what it returned; read it, report it, do not parse it |

A runner needs nothing else: load the CSV, group by `sample_id`, rebuild the memory for that
conversation, score every question, compute AUC on `label`. No join against LoCoMo is required, because
the positives are included unchanged.

## Signals, re-run unchanged

None of these was tuned against this set; all were specified before it existed.

| signal | clean set AUC | contaminated set AUC (LoCoMo cat-5) |
|---|---|---|
| coverage over retrieved lines | **0.837** | - |
| coverage over the whole memory | **0.839** | - |
| Neuro's top score (score_mv) | **0.724** | 0.697 |
| MiniLM cosine, top-1 | **0.957** | 0.781 |
| reconstruction residual (negated) | **0.961** | 0.749 |

Population share and surprisal reduction are the research lead's implementations and are not re-run here.
No number is invented for them; the set is published so they can be run against it unchanged.

## Coverage: the definition, and why the number moves with the pool

`coverage(q, texts) = |content(q) ∩ tokens(union(texts))| / |content(q)|`, where `content(q)` is the
question's tokens minus `harness.STOP` (23 words: the, a, an, of, in, on, at, to, and, is, was, were, for,
her, his, their, it, that, with, by, from, as, be, been), matched exactly after lowercasing and
`[A-Za-z0-9]+` tokenisation. No stemming, no encoder similarity. The pool and k are the whole story
(`reconcile_coverage.py`):

| pool | coverage AUC on ADN-388 |
|---|---|
| MiniLM top-5 union | **0.838** |
| MiniLM top-1 | 0.728 |
| Neuro FTS5 top-5 union | 0.671 |
| Neuro FTS5 top-1 | 0.654 |

The same definition spans 0.65 to 0.84 depending only on how many lines the pool returns - Neuro hands
back 1.43 lines on average, so its "union of the top-5" is usually one line. **State the pool beside every
coverage number.** On one fixed pool (MiniLM top-5) the signals are: coverage 0.838, MiniLM cosine 0.957,
reconstruction residual 0.961, Neuro's own top score 0.724 - coverage beats Neuro's score and loses to the
two semantic signals, and no comparison across different pools is meaningful.

## What this establishes, and what it does not

**Establishes**: every signal here carries real discrimination when the negatives are not lexically
derived from the memory. Nothing is at chance, and the ordering is not the ordering the contaminated set
suggested - the dense cosine and the reconstruction residual are near ceiling (0.96), the coverage
features sit at 0.84, and Neuro's own score is the weakest of the four at 0.72.

**Does not establish**: which signal is best in the regime that matters, and the reason is next to the
table rather than buried below it - **this set is easy**. The attribute words are absent from the memory by
construction, so an off-topic negative is genuinely off-topic, and almost any relevance signal separates it.
A real unanswerable question discusses the topic and omits the fact. Read the AUCs above as "these signals
are not broken", never as "this one is best". This set is clean but also
**easy** - the attribute words are absent from the memory by construction, so an off-topic negative is
genuinely off-topic. Real unanswerable questions look like LoCoMo's: the topic is discussed, the specific
fact is not. No template-built set reproduces that without reintroducing the lexical proximity that made
the original ruler unusable. The honest reading: the four failures were judged on an inverted ruler, all
these signals do discriminate, and a ranking between them still needs a harder clean set than this one.

## Building your own version for a different corpus

The construction is corpus-agnostic; only step 2 depends on the data.

1. For each conversation, collect its memory lines and its speaker names.
2. For each candidate attribute, define the vocabulary that would appear if it were stated (see `ATTRS` in
   `build_negatives.py`). Drop the attribute for a conversation if any of that vocabulary occurs in it.
3. Render the question from the entity's name and an ordinary-word template.
4. Apply the hard filter: reject the candidate if every content word of the question is present in the
   memory it is nearest to.
5. Record, per row, the check that was run and the content words that are absent. Never ship a row whose
   unanswerability you cannot point at.

## Proposal: the harder set (not built)

The set above cannot rank signals because its negatives are off-topic. The hard version keeps the topic and
removes only the fact, without reintroducing lexical contamination:

- **Anchor on a stated event**: take a fact the memory does state ("Caroline attended the charity race and
  felt proud").
- **Ask for an attribute the memory never gives for that event**: "How much did Caroline raise at the
  charity race?" - the event is present, the amount is not.
- **Verify mechanically**: the asked attribute's answer type (money, duration, count, date) never co-occurs
  with that event anywhere in the memory, and no sentence in the memory contains both the event's subject
  and a value of that type.
- **Paraphrase the event**: use a synonym of the memory's verb or noun so that exact-string overlap is not
  a free pass.

That construction has high lexical proximity by design, so a signal cannot score well on it by matching
words; it has to know that a stated event does not state a particular kind of fact. It is harder to
generate and it needs a value-type recogniser, which is why it is a proposal and not a measurement.

## Reproduce

```bash
python build_negatives.py     # writes negatives.csv, prints kept and rejected counts
python make_v2.py             # writes negatives_v2.csv and adn388_v2.csv, reports any row failing under v2
python signals.py             # writes signal_rows.json, prints the AUC table
```

`build_negatives.py` needs only the repo and numpy; `signals.py` additionally needs
`sentence-transformers` for the dense and residual signals, and the repo on `PYTHONPATH`.
