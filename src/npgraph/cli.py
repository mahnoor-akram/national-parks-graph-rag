"""Command line: build-graph, ask, stats."""
import argparse
import json
import logging
import sys

from . import config
from .chunking import chunk_corpus
from .corpus import load_documents
from .extraction import extract_all, load_extractions
from .graph_build import build, save
from .llm_client import BudgetExceeded, GroqClient


def build_graph(args):
    chunks = chunk_corpus(load_documents())
    missing = len(chunks) - len(load_extractions().keys() & {c["chunk_id"] for c in chunks})
    if args.extract and missing:
        config.load_env()
        client = GroqClient(config.CACHE_DIR, config.DAILY_REQUEST_BUDGET, config.TOKENS_PER_MINUTE)
        calls, left = (missing + 1) // 2, config.DAILY_REQUEST_BUDGET - client.requests_today(config.AUX_MODEL)
        print(f"{missing} chunks to extract: about {calls} requests; {left} left in today's budget")
        if calls > left:
            print("Saved work is kept. Run the same command again when the budget resets.")
        try:
            extract_all(client, chunks)
        except BudgetExceeded as exc:
            print(f"Stopped: {exc}")
            return 1
    elif missing:
        print(f"Note: {missing} chunks have no extraction output (use --extract to call the model)")
    graph, report = build(chunks, load_extractions())
    save(graph, report, chunks)
    print(f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, {report['kept']} relations kept, "
          f"{sum(report['dropped'].values())} dropped")
    return 0


def ask(args):
    from .pipeline import GraphRAG
    out = GraphRAG().ask(args.question, traversal=not args.no_traversal)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    print(out["answer"])
    print("\nCitations:", ", ".join(out["citations"]) or "none")
    print("Entities:", ", ".join(f"{s['name']} ({s['method']} {s['score']})" for s in out["seed_entities"]) or "none")
    for p in out["graph_paths"]:
        print("Path:", " -> ".join(p["nodes"]))
    if out["abstained"]:
        print("Abstained:", out["abstain_reason"])
    return 0


def stats(_):
    print((config.GRAPH_DIR / "graph_stats.md").read_text(encoding="utf-8"))
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="npgraph")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("build-graph", help="build the graph from saved extraction output")
    p.add_argument("--extract", action="store_true", help="call the model for chunks with no saved output")
    p.set_defaults(func=build_graph)
    p = sub.add_parser("ask", help="answer a question")
    p.add_argument("question")
    p.add_argument("--no-traversal", action="store_true", help="ablation: only chunks that mention a linked entity")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=ask)
    sub.add_parser("stats", help="show graph statistics").set_defaults(func=stats)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
