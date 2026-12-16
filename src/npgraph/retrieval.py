"""Graph retrieval: personalized PageRank, bounded expansion, seed-to-seed paths, chunk scoring.

No vector search over chunks happens here. Chunks are reached only through the graph.
"""
import math
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx

PREDICATE_WEIGHT = defaultdict(lambda: 1.0, {"ASSOCIATED_WITH": 0.5, "LOCATED_IN": 0.7, "PART_OF": 0.7})
DAMPING = 0.75
HOPS = 2
NEIGHBOURS_PER_NODE = 15
MAX_PATH_EDGES = 4
PATH_BONUS = 0.05
TOP_CHUNKS = 6
TOP_TRIPLES = 20
CONTEXT_WORDS = 2300
MIN_CHUNK_SCORE = 0.02


def undirected_view(g):
    """Collapse parallel edges; the weight is the sum of predicate weights, damped for repeats."""
    u = nx.Graph()
    u.add_nodes_from(sorted(g))
    sums = defaultdict(float)
    for s, o, p in g.edges(data="predicate"):
        sums[tuple(sorted((s, o)))] += PREDICATE_WEIGHT[p]
    for (a, b), w in sorted(sums.items()):
        u.add_edge(a, b, weight=1 + math.log(w) if w > 1 else w)
    for a, b, d in u.edges(data=True):
        # Paths prefer strong edges and avoid hubs such as a park node.
        d["cost"] = math.log2(2 + max(u.degree(a), u.degree(b))) / d["weight"]
    return u


def entity_chunks(node):
    return node["chunk_ids"] + node["metadata_chunk_ids"]


class GraphRetriever:
    def __init__(self, graph, chunks):
        self.g, self.chunks, self.u = graph, chunks, undirected_view(graph)
        self.parallel = Counter(frozenset(e) for e in graph.edges())

    def pagerank(self, seeds):
        # Specific entities get more restart mass than entities found in many chunks.
        p = {s["entity"]: s["score"] / math.sqrt(max(1, len(entity_chunks(self.g.nodes[s["entity"]])))) for s in seeds}
        return nx.pagerank(self.u, alpha=DAMPING, personalization=p, weight="weight")

    def expand(self, seeds, ppr):
        """Seeds plus a bounded neighbourhood: the strongest neighbours of each node, two hops out."""
        kept = {s["entity"] for s in seeds}
        frontier = set(kept)
        for _ in range(HOPS):
            nxt = set()
            for n in sorted(frontier):
                near = sorted((m for m in self.u[n] if m not in kept), key=lambda m: (-ppr[m], m))
                nxt.update(near[:NEIGHBOURS_PER_NODE])
            kept |= nxt
            frontier = nxt
        return kept

    def paths(self, seeds):
        out = []
        for a, b in combinations([s["entity"] for s in seeds], 2):
            try:
                p = nx.shortest_path(self.u, a, b, weight="cost")
            except nx.NetworkXNoPath:
                continue
            if len(p) - 1 <= MAX_PATH_EDGES:
                out.append(p)
        return out

    def edges_between(self, a, b):
        for s, o in ((a, b), (b, a)):
            for d in (self.g.get_edge_data(s, o) or {}).values():
                yield s, o, d

    def retrieve(self, seeds, traversal=True, top_chunks=TOP_CHUNKS):
        """traversal=False is the ablation: only chunks that mention a seed, with no PPR and no paths."""
        if not seeds:
            return {"chunks": [], "triples": [], "paths": []}
        score, triples, paths, path_chunks = defaultdict(float), {}, [], []
        if not traversal:
            for s in seeds:
                ids = entity_chunks(self.g.nodes[s["entity"]])
                for cid in ids:
                    score[cid] += s["score"] / math.sqrt(len(ids))
        else:
            ppr = self.pagerank(seeds)
            paths = self.paths(seeds)
            kept = self.expand(seeds, ppr) | {n for p in paths for n in p}
            for n in kept:
                ids = entity_chunks(self.g.nodes[n])
                for cid in ids:
                    score[cid] += ppr[n] / math.sqrt(len(ids))
            on_path = {frozenset(e) for p in paths for e in zip(p, p[1:])}
            flow = {n: ppr[n] / max(self.u.degree(n, weight="weight"), 1e-9) for n in kept}
            for s, o, d in self.g.edges(data=True):
                if s in kept and o in kept:
                    mass = (flow[s] + flow[o]) * self.u[s][o]["weight"] / self.parallel[frozenset((s, o))]
                    if frozenset((s, o)) in on_path:
                        mass += PATH_BONUS / self.parallel[frozenset((s, o))]
                        path_chunks.append((mass, d["chunk_id"]))
                    score[d["chunk_id"]] += mass
                    key = (s, d["predicate"], o)
                    if mass > triples.get(key, (0,))[0]:
                        triples[key] = (mass, d)
        ranked = sorted(score, key=lambda c: (-score[c], c))
        chosen = self._select(ranked, seeds, path_chunks, top_chunks)
        top = sorted(triples.items(), key=lambda t: (-t[1][0], t[0]))[:TOP_TRIPLES]
        return {
            "chunks": [{"chunk_id": c, "score": round(score[c], 5)} for c in chosen],
            "triples": [{"subject": self.name(s), "predicate": p, "object": self.name(o), "chunk_id": d["chunk_id"],
                         "evidence": d["evidence"], "score": round(m, 5)} for (s, p, o), (m, d) in top],
            "paths": [self.describe(p) for p in paths]}

    def _select(self, ranked, seeds, path_chunks, n):
        """Best chunk per seed and up to two path chunks are guaranteed a place; the rest go by score."""
        must = []
        for s in seeds:
            ids = set(entity_chunks(self.g.nodes[s["entity"]]))
            must += [c for c in ranked if c in ids][:1]
        must += [c for _, c in sorted(path_chunks, reverse=True)][:2]
        picked = list(dict.fromkeys(must))[:n]
        picked += [c for c in ranked if c not in picked][:n - len(picked)]
        rank = {c: i for i, c in enumerate(ranked)}
        words, out = 0, []
        for c in sorted(picked, key=rank.get):
            size = len(self.chunks[c]["text"].split())
            if words + size <= CONTEXT_WORDS:
                out.append(c)
                words += size
        return out

    def name(self, key):
        return self.g.nodes[key]["name"]

    def describe(self, path):
        steps = []
        for a, b in zip(path, path[1:]):
            s, o, d = max(self.edges_between(a, b), key=lambda e: (PREDICATE_WEIGHT[e[2]["predicate"]], e[2]["chunk_id"]))
            steps.append({"subject": self.name(s), "predicate": d["predicate"], "object": self.name(o),
                          "chunk_id": d["chunk_id"], "evidence": d["evidence"]})
        return {"nodes": [self.name(n) for n in path], "steps": steps}
