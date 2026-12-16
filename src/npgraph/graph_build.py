"""Build, save, load and describe the knowledge graph (NetworkX MultiDiGraph)."""
import json
from collections import Counter

import networkx as nx

from .config import GRAPH_DIR
from .extraction import validate
from .resolution import normalize_name, resolve


def build(chunks, extractions):
    by_id = {c["chunk_id"]: c for c in chunks}
    parks = {c["park_code"]: c["park_name"] for c in chunks}
    valid, report = {}, {"kept": 0, "dropped": Counter(), "dropped_relations": []}
    for cid, raw in extractions.items():
        if cid not in by_id:
            continue
        entities, kept, dropped = validate(raw, by_id[cid])
        valid[cid] = (entities, kept)
        report["kept"] += len(kept)
        for reason, r in dropped:
            report["dropped"][reason] += 1
            report["dropped_relations"].append({"chunk_id": cid, "reason": reason, **r})
    mentions = [e for entities, _ in valid.values() for e in entities.values()]
    surface_key, nodes, merges = resolve(mentions, parks)
    g = nx.MultiDiGraph()
    for key, n in nodes.items():
        g.add_node(key, **n, chunk_ids=[], doc_ids=[], metadata_chunk_ids=[])
    for cid, (entities, kept) in valid.items():
        chunk = by_id[cid]
        local = {norm: surface_key[surface] for norm, (surface, _) in entities.items()}
        for key in set(local.values()):
            g.nodes[key]["chunk_ids"].append(cid)
        for s, p, o, quote in kept:
            if local[s] != local[o]:
                g.add_edge(local[s], local[o], predicate=p, chunk_id=cid, doc_id=chunk["doc_id"], evidence=quote)
    # Every chunk belongs to its park through page metadata, even when the text never names the park.
    for c in chunks:
        node = g.nodes[normalize_name(c["park_name"])]
        if c["chunk_id"] not in node["chunk_ids"]:
            node["metadata_chunk_ids"].append(c["chunk_id"])
    for _, n in g.nodes(data=True):
        n["chunk_ids"].sort()
        n["doc_ids"] = sorted({cid.split("#")[0] for cid in n["chunk_ids"]})
    report["merges"] = merges
    report["chunks_extracted"] = len(valid)
    return g, report


def save(g, report, chunks, folder=GRAPH_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(g, edges="edges")
    (folder / "graph.json").write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
    with (folder / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    with (folder / "merge_log.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("method\tfrom\tto\n")
        f.writelines("\t".join(m) + "\n" for m in report["merges"])
    with (folder / "dropped_relations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in report["dropped_relations"])
    (folder / "graph_stats.md").write_text(stats_markdown(g, report, len(chunks)), encoding="utf-8", newline="\n")


def load(folder=GRAPH_DIR):
    g = nx.node_link_graph(json.loads((folder / "graph.json").read_text(encoding="utf-8")), edges="edges")
    with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
        return g, {c["chunk_id"]: c for c in map(json.loads, f)}


def stats_markdown(g, report, n_chunks):
    degree = dict(g.degree())
    parts = sorted(map(len, nx.connected_components(g.to_undirected())), reverse=True)
    total = report["kept"] + sum(report["dropped"].values())
    out = ["# Graph statistics", "",
           f"- Chunks: {n_chunks}; with extraction output: {report['chunks_extracted']}",
           f"- Relations proposed: {total}; kept: {report['kept']}; dropped: {total - report['kept']}",
           f"- Nodes: {g.number_of_nodes()}; edges: {g.number_of_edges()}",
           f"- Entities found in more than one document: {sum(len(n['doc_ids']) > 1 for _, n in g.nodes(data=True))}",
           f"- Connected components: {len(parts)}; largest: {parts[0]} nodes; isolated nodes: {sum(d == 0 for d in degree.values())}",
           f"- Merges: {len(report['merges'])} (see merge_log.tsv)"]

    def table(title, head, rows):
        out.extend(["", f"## {title}", "", f"| {head} | Count |", "|---|---:|"])
        out.extend(f"| {a} | {b} |" for a, b in rows)

    table("Dropped relations by reason", "Reason", report["dropped"].most_common())
    table("Entity types", "Type", Counter(n["type"] for _, n in g.nodes(data=True)).most_common())
    table("Predicates", "Predicate", Counter(p for _, _, p in g.edges(data="predicate")).most_common())
    bins = Counter("0" if d == 0 else "1" if d == 1 else "2-4" if d < 5 else "5-9" if d < 10 else "10-19" if d < 20 else "20+"
                   for d in degree.values())
    table("Degree distribution", "Degree", [(b, bins[b]) for b in ("0", "1", "2-4", "5-9", "10-19", "20+")])
    table("Top entities by degree", "Entity", [(g.nodes[k]["name"], d) for k, d in sorted(degree.items(), key=lambda x: (-x[1], x[0]))[:20]])
    return "\n".join(out) + "\n"


