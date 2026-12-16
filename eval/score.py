"""Deterministic scores from saved runs. Standard library only. See PROTOCOL.md for the definitions.

Usage: python score.py [--runs runs] [--chunks chunks.json] [--judged judged.json] [--out results]
"""
import argparse
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = ["graph-full", "graph-no-traversal", "crag-full", "crag-no-correction"]
TYPES = ["single", "multi", "unanswerable"]


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def doc(chunk_id):
    return chunk_id.split("#")[0]


def context_ids(out):
    """Chunks whose text reached the answering model."""
    if out.get("llm") is None:
        return set()
    if out["mode"] == "corrective":
        return {s["chunk_id"] for s in out["kept_strips"]}
    ids = {c["chunk_id"] for c in out["retrieved_chunks"]}
    ids |= {t["chunk_id"] for t in out.get("triples", [])}
    return ids | {s["chunk_id"] for p in out.get("graph_paths", []) for s in p["steps"]}


def passage_ids(out):
    """Chunks shown as passages. Leaves out chunks of which only a quoted relation was shown."""
    if out.get("llm") is None:
        return set()
    return {x["chunk_id"] for x in (out["kept_strips"] if out["mode"] == "corrective" else out["retrieved_chunks"])}


# Facts that the question itself already states, found after judging. An answer has no reason to repeat them.
STATED_IN_QUESTION = {"q11": [3], "q13": [2], "q14": [2]}


def score_run(q, run, chunks):
    out = run["output"]
    ctx, cited, removed = context_ids(out), out["citations"], out["removed_citations"]
    row = {"qid": q["qid"], "type": q["type"], "abstained": out["abstained"], "abstain_reason": out["abstain_reason"],
           "context_chunks": len(ctx), "cache_hit": run["cache_hit"], "latency_retrieval_ms": out["latency_retrieval_ms"],
           # Retrieval time plus the answering call itself. Wall time would include waits for rate limits in one system only.
           "latency_total_ms": round(out["latency_retrieval_ms"] + 1000 * (out.get("llm") or {}).get("latency_s", 0), 1), "llm_calls": run["llm_calls"],
           "citation_validity": len(cited) / (len(cited) + len(set(removed))) if cited or removed else None}
    if q["type"] != "unanswerable":
        gold_docs, gold_chunks, docs = set(q["gold_doc_ids"]), set(q["gold_chunk_ids"]), {doc(c) for c in ctx}
        row["doc_recall"] = len(gold_docs & docs) / len(gold_docs)
        row["chunk_hit"] = len(gold_chunks & ctx) / len(gold_chunks)
        row["passage_hit"] = len(gold_chunks & passage_ids(out)) / len(gold_chunks)
        row["doc_precision"] = len(gold_docs & docs) / len(docs) if docs else None
        quotes = [norm(e["quote"]) for e in q["fact_evidence"]]
        good = [c for c in cited if c in gold_chunks or any(x in norm(chunks[c]) for x in quotes)]
        row["citation_precision"] = len(good) / len(cited) if cited else None
    return row


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def percentile(values, p):
    """Nearest-rank percentile, so the result is always an observed value."""
    values = sorted(values)
    return values[max(0, math.ceil(p * len(values)) - 1)] if values else None


def summarize(rows):
    fresh = [r for r in rows if not r["cache_hit"]]
    models = sorted({m for r in rows for m in r["llm_calls"]})
    return {"n": len(rows), "abstained": sum(r["abstained"] for r in rows),
            **{k: mean([r.get(k) for r in rows]) for k in ("doc_recall", "chunk_hit", "passage_hit", "doc_precision", "citation_validity", "citation_precision", "context_chunks")},
            "latency_n": len(fresh), "cached_runs": len(rows) - len(fresh),
            **{f"{k}_{name}": f([r[f"latency_{k}_ms"] for r in fresh]) if fresh else None
               for k in ("retrieval", "total") for name, f in (("median", statistics.median), ("p90", lambda v: percentile(v, 0.9)))},
            "calls_per_question": {m: round(sum(r["llm_calls"].get(m, 0) for r in rows) / len(rows), 2) for m in models}}


def add_judged(rows, judged):
    """Counts of judged results. Abstentions on answerable questions have fact recall 0 and are counted separately."""
    out = {"answered": 0, "correct": 0, "partial": 0, "incorrect": 0, "grounded_yes": 0, "grounded_partial": 0, "grounded_no": 0,
           "facts_found": 0, "facts_total": 0, "new_facts_found": 0, "new_facts_total": 0, "not_judged": 0}
    for r in rows:
        skip = STATED_IN_QUESTION.get(r["qid"], [])
        out["facts_total"] += r["n_facts"]
        out["new_facts_total"] += r["n_facts"] - len(skip)
        if r["abstained"]:
            continue
        out["answered"] += 1
        j = judged.get(r["qid"])
        if r["type"] == "unanswerable":
            continue
        if not j:
            out["not_judged"] += 1
            continue
        out[j["correctness"]] += 1
        out["grounded_" + j["grounded"]] += 1
        out["facts_found"] += sum(j["facts"])
        out["new_facts_found"] += sum(f for i, f in enumerate(j["facts"]) if i not in skip)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=HERE / "runs", type=Path)
    ap.add_argument("--chunks", default=HERE / "chunks.json", type=Path)
    ap.add_argument("--judged", default=HERE / "judged.json", type=Path)
    ap.add_argument("--out", default=HERE / "results", type=Path)
    a = ap.parse_args()
    questions = [json.loads(x) for x in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks = json.loads(a.chunks.read_text(encoding="utf-8"))
    judged = json.loads(a.judged.read_text(encoding="utf-8")) if a.judged.exists() else {}
    rows, summary = [], {}
    for config in CONFIGS:
        mine = []
        for q in questions:
            path = a.runs / config / f"{q['qid']}.json"
            if path.exists():
                row = score_run(q, json.loads(path.read_text(encoding="utf-8")), chunks)
                mine.append({"config": config, "n_facts": len(q["required_facts"]), **row})
        rows += mine
        summary[config] = {"runs_found": len(mine)}
        for t in TYPES:
            part = [r for r in mine if r["type"] == t]
            if part:
                summary[config][t] = {**summarize(part), **({"judged": add_judged(part, judged.get(config, {}))} if judged else {})}
        if mine:
            summary[config]["all"] = summarize(mine)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for config, s in summary.items():
        print(f"{config}: {s['runs_found']} of {len(questions)} runs")
        for t in TYPES:
            if t in s:
                print(f"  {t:13} n={s[t]['n']} abstained={s[t]['abstained']} doc_recall={s[t]['doc_recall']} chunk_hit={s[t]['chunk_hit']} "
                      f"citation_precision={s[t]['citation_precision']}")


if __name__ == "__main__":
    main()
