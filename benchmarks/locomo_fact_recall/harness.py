#!/usr/bin/env python3
"""LoCoMo fact-ingestion recall benchmark: Neuro vs plain BM25 vs Mem0.

The numbers live in the tables, not in this docstring: `benchmarks/unified_grader/unified_table.csv`
for corpus B (the figures quoted in the top-level README) and `README.md` next to this file for
corpus A and the build history. Numbers hard-coded here go stale and then match nothing, which is
how the previous set (11.5 / 18.7 / 28.1) ended up describing corpus A in a sentence about corpus B.

What it measures
----------------
Each conversation is ingested as a set of dated facts (see facts/*.txt), the way an
agent would call a memory tool, then every LoCoMo question for that conversation is
asked and the returned text is graded by deterministic token matching. No LLM judge,
no API keys, CPU only.

Systems
-------
  neuro   brain_memory.mcp_server.PersistentNeuroMCP (this repository), default settings
  bm25    plain SQLite FTS5 over the same fact lines (keyword baseline)
  mem0    Mem0 OSS in storage mode (infer=False), local MiniLM-L6-v2 embeddings

Metrics (one line each, the name in this file is the name in the README)
  answer_containment_at_1              the same test on the top-1 returned line only; this is the
                                       metric to compare systems that return different amounts of text
  answer_containment_at_5              every content token of the gold answer appears
                                       in the 5 returned lines
  false_abstention_on_answerable       answerable question, system returned nothing
  abstention_on_unanswerable           LoCoMo category 5, system returned nothing
  plausible_wrong_answer_on_unanswerable
                                       LoCoMo category 5, returned text contains the
                                       question's adversarial_answer
  tokens_per_query_mean                cl100k tokens of the returned text
  lines_returned_mean / chars_returned_mean
                                       how much text the system hands back; containment@5 rewards it
  latency_ms_p50                       wall clock per query

Usage
-----
  python fetch_locomo.py                       # downloads data/locomo10.json
  python harness.py --system neuro --sample conv-26
  python harness.py --system bm25  --sample conv-26
  python harness.py --system mem0  --sample conv-26     # needs: pip install mem0ai
  python harness.py --system neuro --all                # every sample with a facts file
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
FACTS = HERE / "facts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
except Exception:                                    # optional
    _enc = None


def ntokens(text: str) -> int:
    if _enc is None:
        raise RuntimeError(
            "tiktoken is not installed, so tokens_per_query cannot be measured. Refusing the len(text)//4 "
            "fallback: it moved the published Neuro token counts by about 24% while the other rows used "
            "cl100k, so one column carried two tokenizers. pip install tiktoken.")
    return len(_enc.encode(text))


WORD = re.compile(r"[a-z0-9]+")
STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "is", "was", "were",
    "for", "her", "his", "their", "it", "that", "with", "by", "from", "as", "be", "been",
}

# v2 stop list: scikit-learn's ENGLISH_STOP_WORDS (frozen copy, 319 entries), used when --stop-list v2
# is passed. v1 stays the default so every number published before 29 Dec 2026 stays reproducible
# exactly as published. Rationale: v1 has 23 words and omits does/many/what/how/did, so `answer_hit`
# demanded the gold answer's function words in the output, which made every containment figure an
# undercount.
STOP_V1 = STOP
STOP_V2 = frozenset("""a about above across after afterwards again against all almost alone along already also
although always am among amongst amoungst amount an and another any anyhow anyone anything anyway anywhere
are around as at back be became because become becomes becoming been before beforehand behind being below
beside besides between beyond bill both bottom but by call can cannot cant co computer con could couldnt cry
de describe detail do done down due during each eg eight either eleven else elsewhere empty enough etc even
ever every everyone everything everywhere except few fifteen fifty fill find fire first five for former
formerly forty found four from front full further get give go had has hasnt have he hence her here hereafter
hereby herein hereupon hers herself him himself his how however hundred i ie if in inc indeed interest into is
it its itself keep last latter latterly least less ltd made many may me meanwhile might mill mine more
moreover most mostly move much must my myself name namely neither never nevertheless next nine no nobody none
noone nor not nothing now nowhere of off often on once one only onto or other others otherwise our ours
ourselves out over own part per perhaps please put rather re same see seem seemed seeming seems serious
several she should show side since sincere six sixty so some somehow someone something sometime sometimes
somewhere still such system take ten than that the their them themselves then thence there thereafter thereby
therefore therein thereupon these they thick thin third this those though three through throughout thru thus to
together too top toward towards twelve twenty two un under until up upon us very via was we well were what
whatever when whence whenever where whereafter whereas whereby wherein whereupon wherever whether which while
whither who whoever whole whom whose why will with within without would yet you your yours yourself
yourselves""".split())
STOP = STOP_V1


def norm(text: str) -> str:
    return " ".join(WORD.findall(str(text).lower()))


def answer_hit(answer, texts) -> bool:
    """True when every content token of the gold answer is present in the returned text.

    Deterministic by design: an LLM judge would be a paid API call per question and
    would make the numbers unreproducible.
    """
    toks = [t for t in WORD.findall(str(answer).lower()) if t not in STOP]
    if not toks:
        return False
    hay = set(norm(" \n ".join(texts)).split())
    return bool(hay) and all(t in hay for t in toks)


# --------------------------------------------------------------------------- systems
class Neuro:
    name = "neuro"

    def __init__(self, tag: str):
        from brain_memory.mcp_server import PersistentNeuroMCP   # this repo
        self.dir = tempfile.mkdtemp(prefix=f"neuro_{tag}_")
        self.m = PersistentNeuroMCP(store_path=Path(self.dir) / "mem.json")

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        for line in lines:
            self.m.remember(line)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        result = self.m.recall(question, top_k=k)
        ms = (time.perf_counter() - t0) * 1000
        return [h["text"] for h in result.get("hits", [])], bool(result.get("abstained")), ms


class NeuroNeural:
    """The neural decision path: the store's own scored candidates decide, no hand-written gate.

    Same store, same ingest, same embedding as `neuro`; the only difference is that the
    hand-written gate in PersistentNeuroMCP.recall() is not applied. The top-k scored candidates are
    returned as they come out of the store, and the system abstains when there are none. This is the
    row the rules-based system has to beat.
    """
    name = "neuro_neural"

    def __init__(self, tag: str):
        from brain_memory.mcp_server import PersistentNeuroMCP
        self.dir = tempfile.mkdtemp(prefix=f"neural_{tag}_")
        self.m = PersistentNeuroMCP(store_path=Path(self.dir) / "mem.json")

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        for line in lines:
            self.m.remember(line)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        with self.m._file_lock():
            self.m._sync_from_disk_unlocked()
            total, _ = self.m.store.counts()
            hits = []
            if total and question.strip():
                hits = self.m.store.recall_candidates(
                    question, top_k=k, candidate_limit=max(150, k * 4), superseded_flag=0)[:k]
        ms = (time.perf_counter() - t0) * 1000
        return [str(h["text"]).strip() for h in hits], len(hits) == 0, ms


class BM25:
    name = "bm25"

    def __init__(self, tag: str):
        self.path = Path(tempfile.mkdtemp(prefix=f"bm25_{tag}_")) / "fts.db"
        self.con = sqlite3.connect(self.path)
        self.con.execute("CREATE VIRTUAL TABLE m USING fts5(text)")

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        self.con.executemany("INSERT INTO m(text) VALUES (?)", [(l,) for l in lines])
        self.con.commit()
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        toks = WORD.findall(question.lower())
        texts = []
        if toks:
            expr = " OR ".join(f'"{t}"' for t in toks[:12])
            try:
                texts = [r[0] for r in self.con.execute(
                    "SELECT text FROM m WHERE m MATCH ? ORDER BY bm25(m) LIMIT ?", (expr, k))]
            except Exception:
                texts = []
        return texts, len(texts) == 0, (time.perf_counter() - t0) * 1000


class Mem0:
    """Mem0 OSS in storage mode. No LLM: add(..., infer=False) stores the raw line and
    embeds it locally. Mem0's extraction / update / contradiction logic needs an LLM and
    is therefore NOT exercised here; every Mem0 number is retrieval-only."""

    name = "mem0"

    def __init__(self, tag: str):
        try:
            from mem0 import Memory
        except ImportError as exc:
            raise SystemExit("mem0 not installed: pip install mem0ai") from exc
        self.dir = tempfile.mkdtemp(prefix=f"mem0_{tag}_")
        cfg = {
            "vector_store": {"provider": "qdrant",
                             "config": {"collection_name": f"c_{tag}", "path": self.dir,
                                        "embedding_model_dims": 384}},
            "embedder": {"provider": "huggingface",
                         "config": {"model": "sentence-transformers/all-MiniLM-L6-v2",
                                    "embedding_dims": 384}},
            "llm": {"provider": "ollama",
                    "config": {"model": "qwen2.5:1.5b-instruct",
                               "ollama_base_url": "http://localhost:11434"}},
        }
        self.m = Memory.from_config(cfg)
        self.user = f"u_{tag}"

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        for line in lines:
            self.m.add(line, user_id=self.user, infer=False)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        try:
            result = self.m.search(question, filters={"user_id": self.user}, limit=k)
            items = result.get("results", []) if isinstance(result, dict) else result
            texts = [str(i.get("memory", "")) for i in items]
        except Exception:
            texts = []
        return texts, len(texts) == 0, (time.perf_counter() - t0) * 1000


class Dense:
    """all-MiniLM-L6-v2 cosine over the same memory lines, top-k, no gate and no threshold."""
    name = "dense"

    def __init__(self, tag: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.lines = []
        self.F = None

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        self.lines = list(lines)
        self.F = self.model.encode(self.lines, normalize_embeddings=True, batch_size=32)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        q = self.model.encode([question], normalize_embeddings=True)[0]
        idx = np.argsort(-(self.F @ q))[:k]
        ms = (time.perf_counter() - t0) * 1000
        return [self.lines[int(i)] for i in idx], False, ms


SYSTEMS = {"neuro": Neuro, "neuro_neural": NeuroNeural, "bm25": BM25, "dense": Dense, "mem0": Mem0}


# --------------------------------------------------------------------------- dataset
def load_locomo(sample_id: str):
    path = DATA / "locomo10.json"
    if not path.exists():
        raise SystemExit(f"{path} missing - run: python fetch_locomo.py")
    data = json.load(open(path))
    for sample in data:
        if sample["sample_id"] != sample_id:
            continue
        return [q for q in sample["qa"]]
    raise SystemExit(f"sample {sample_id} not in locomo10.json (available: "
                     f"{[s['sample_id'] for s in data]})")


# --------------------------------------------------------------------------- grading
def question_overlap(question: str, texts) -> float:
    """Fraction of the question's content tokens that appear in the returned text."""
    toks = {t for t in WORD.findall(question.lower()) if t not in STOP}
    if not toks:
        return 0.0
    hay = set(norm(" \n ".join(texts)).split())
    return len(toks & hay) / len(toks)


def unanswerable_bucket(qa, texts, abstained, overlap_threshold: float = 0.5) -> str:
    """Four-way partition for a LoCoMo category-5 (unanswerable) question.

    abstained        nothing returned (the correct behaviour here)
    plausible_wrong  returned text carries the dataset's adversarial_answer, or at
                     least half of the question's content tokens (on-topic, confident)
    irrelevant_wrong returned text is off-topic: no adversarial answer and under half
                     of the question's tokens
    correct          cannot occur by construction: for an unanswerable question the
                     only correct behaviour is abstaining, which is the first bucket
    """
    if abstained or not texts:
        return "abstained"
    if answer_hit(qa.get("adversarial_answer"), texts):
        return "plausible_wrong"
    if question_overlap(qa["question"], texts) >= overlap_threshold:
        return "plausible_wrong"
    return "irrelevant_wrong"


def grade(qa_rows, results):
    """qa_rows: LoCoMo qa entries. results: [(texts, abstained, ms), ...]."""
    rows = []
    for qa, (texts, abstained, ms) in zip(qa_rows, results):
        category = qa["category"]
        adversarial = qa.get("adversarial_answer")
        rows.append({
            "category": category,
            "answerable": category != 5,
            "abstained": abstained,
            "answer_hit": answer_hit(qa["answer"], texts) if qa.get("answer") is not None else None,
            "top1_hit": answer_hit(qa["answer"], texts[:1]) if qa.get("answer") is not None else None,
            "ceiling_hit": (any(answer_hit(qa["answer"], [t]) for t in texts)
                            if qa.get("answer") is not None else None),
            "n_lines": len(texts),
            "n_chars": sum(len(t) for t in texts),
            "plausible_wrong": answer_hit(adversarial, texts) if adversarial else None,
            "bucket": unanswerable_bucket(qa, texts, abstained) if category == 5 else None,
            "overlap": round(question_overlap(qa["question"], texts), 3) if category == 5 else None,
            "ms": ms,
            "tokens": ntokens("\n".join(texts)),
        })
    return rows


def summarize(rows, system: str, sample: str):
    pct = lambda x, y: f"{x}/{y} ({100.0 * x / y:.1f}%)" if y else "n/a"
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    ms = sorted(r["ms"] for r in rows)
    return {
        "system": system,
        "sample": sample,
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answer_containment_at_5": pct(sum(1 for r in answerable if r["answer_hit"]), len(answerable)),
        "answer_containment_at_1": pct(sum(1 for r in answerable if r["top1_hit"]), len(answerable)),
        "ceiling_oracle_at_5": pct(sum(1 for r in answerable if r["ceiling_hit"]), len(answerable)),
        "false_abstention_on_answerable": pct(sum(1 for r in answerable if r["abstained"]), len(answerable)),
        "abstention_on_unanswerable": pct(sum(1 for r in unanswerable if r["abstained"]), len(unanswerable)),
        # This is the STRICT count: the dataset's adversarial_answer string appears in the returned
        # text. It is NOT the four-way partition's plausible_wrong cell, which also counts questions
        # where at least half of the question's content tokens are present. Both are reported so the
        # two can never be quoted as one number again; the partition cell is the metric of record.
        "adversarial_leak_on_unanswerable": pct(
            sum(1 for r in unanswerable if r["plausible_wrong"]), len(unanswerable)),
        # Deprecated alias, kept so older artifacts still parse. The name has always meant the
        # adversarial-string count above, never the partition cell. Do not read it as plausible-wrong.
        "plausible_wrong_answer_on_unanswerable": pct(
            sum(1 for r in unanswerable if r["plausible_wrong"]), len(unanswerable)),
        "unanswerable_partition": {
            b: pct(sum(1 for r in unanswerable if r["bucket"] == b), len(unanswerable))
            for b in ("abstained", "plausible_wrong", "irrelevant_wrong")
        },
        "tokens_per_query_mean": round(sum(r["tokens"] for r in rows) / len(rows), 1),
        "lines_returned_mean": round(sum(r["n_lines"] for r in rows) / len(rows), 2),
        "chars_returned_mean": round(sum(r["n_chars"] for r in rows) / len(rows), 1),
        "latency_ms_p50": round(statistics.median(ms), 2),
    }


# --------------------------------------------------------------------------- main
def run(system: str, sample: str, quiet: bool = False, facts_dir=None):
    facts_file = (Path(facts_dir) if facts_dir else FACTS) / f"{sample}.txt"
    if not facts_file.exists():
        raise SystemExit(f"{facts_file} missing")
    lines = [l.strip() for l in facts_file.read_text().splitlines() if l.strip()]
    qa = load_locomo(sample)
    engine = SYSTEMS[system](re.sub(r"\W", "", sample)[:12])
    ingest_s = engine.ingest(lines)
    results = [engine.query(q["question"], 5) for q in qa]
    rows = grade(qa, results)
    summary = summarize(rows, system, sample)
    summary["facts"] = len(lines)
    summary["ingest_seconds"] = round(ingest_s, 2)
    if not quiet:
        print(json.dumps(summary, indent=1))
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--sample", help="e.g. conv-26")
    ap.add_argument("--all", action="store_true", help="every sample that has a facts file")
    ap.add_argument("--json-out", help="write {summary, rows} for each sample to this path")
    ap.add_argument("--facts-dir", help="directory of <sample>.txt corpus files (default: facts/)")
    ap.add_argument("--stop-list", choices=["v1","v2"], default="v1",
                    help="v1 = 23-word list used for every number published before 29 Dec 2026; "
                         "v2 = scikit-learn ENGLISH_STOP_WORDS (319 entries). Default v1.")
    args = ap.parse_args()
    global STOP
    STOP = STOP_V2 if args.stop_list == "v2" else STOP_V1

    corpus = Path(args.facts_dir) if args.facts_dir else FACTS
    samples = sorted(p.stem for p in corpus.glob("*.txt")) if args.all else [args.sample]
    if not samples or samples == [None]:
        ap.error("give --sample conv-26 or --all")

    out = []
    for sample in samples:
        summary, rows = run(args.system, sample, facts_dir=args.facts_dir)
        out.append({"summary": summary, "rows": rows})

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=1))

    if len(out) > 1:                       # pooled across samples
        all_rows = [r for entry in out for r in entry["rows"]]
        pooled = summarize(all_rows, args.system, "pooled")
        pooled["samples"] = samples
        print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
