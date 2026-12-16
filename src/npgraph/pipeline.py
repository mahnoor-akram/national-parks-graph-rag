"""End-to-end question answering over the saved graph."""
import time

from . import config
from .entity_linking import EntityLinker
from .generation import ABSTAIN, generate
from .graph_build import load
from .llm_client import GroqClient
from .retrieval import MIN_CHUNK_SCORE, GraphRetriever


class GraphRAG:
    def __init__(self, client=None, graph=None, chunks=None, embedder=None):
        config.load_env()
        if graph is None:
            graph, chunks = load()
        self.client = client or GroqClient(config.CACHE_DIR, config.DAILY_REQUEST_BUDGET, config.TOKENS_PER_MINUTE)
        self.graph, self.chunks = graph, chunks
        self.linker = EntityLinker(graph, {c["park_code"]: c["park_name"] for c in chunks.values()}, embedder)
        self.retriever = GraphRetriever(graph, chunks)

    def ask(self, question, traversal=True):
        start = time.perf_counter()
        seeds = self.linker.link(question)
        result = self.retriever.retrieve(seeds, traversal=traversal)
        retrieval_ms = (time.perf_counter() - start) * 1000
        best = max((c["score"] for c in result["chunks"]), default=0)
        if not seeds:
            reason = "no entity linked"
        elif traversal and best < MIN_CHUNK_SCORE:
            reason = "best chunk score below threshold"
        else:
            reason = None
        if reason:
            out = {"answer": ABSTAIN, "citations": [], "removed_citations": [], "abstained": True,
                   "abstain_reason": reason, "llm": None}
        else:
            out = generate(self.client, question, result, self.chunks)
        return {"question": question, "mode": "graph" if traversal else "no-traversal",
                "answer": out["answer"], "citations": out["citations"], "seed_entities": seeds,
                "graph_paths": result["paths"], "retrieved_chunks": result["chunks"], "triples": result["triples"],
                "abstained": out["abstained"], "abstain_reason": out["abstain_reason"],
                "removed_citations": out["removed_citations"], "llm": out["llm"],
                "latency_retrieval_ms": round(retrieval_ms, 1),
                "latency_total_ms": round((time.perf_counter() - start) * 1000, 1)}
