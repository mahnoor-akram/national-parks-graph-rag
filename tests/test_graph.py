import networkx as nx
import numpy as np
import pytest
from conftest import PARKS, FakeEmbedder

from npgraph import graph_build
from npgraph.entity_linking import EntityLinker
from npgraph.retrieval import GraphRetriever


def link(toy, question):
    return EntityLinker(toy[0], PARKS, FakeEmbedder()).link(question)


def test_every_edge_has_provenance(toy):
    graph, chunks, _ = toy
    for _, _, d in graph.edges(data=True):
        assert d["evidence"].lower() in chunks[d["chunk_id"]]["text"].lower()
        assert d["doc_id"] == d["chunk_id"].split("#")[0]


def test_save_and_load_round_trip(toy, tmp_path):
    graph, chunks, report = toy
    graph_build.save(graph, report, list(chunks.values()), tmp_path)
    loaded, loaded_chunks = graph_build.load(tmp_path)
    assert dict(loaded.nodes(data=True)) == dict(graph.nodes(data=True))
    assert sorted(loaded.edges(data="evidence")) == sorted(graph.edges(data="evidence"))
    assert loaded_chunks == chunks


def test_linking_exact_alias_and_fuzzy(toy):
    assert [(s["entity"], s["method"]) for s in link(toy, "What do wolves eat?")] == [("gray wolf", "exact")]
    assert link(toy, "Tell me about Yellowstone")[0]["name"] == "Yellowstone National Park"
    hit = link(toy, "Who was Enos Milles?")[0]
    assert hit["entity"] == "enos mill" and hit["method"] == "fuzzy"


def test_unrelated_question_links_nothing(toy):
    assert link(toy, "Who won the 2018 football World Cup?") == []


def test_path_connects_seeds_across_documents(toy):
    graph, chunks, _ = toy
    seeds = link(toy, "How are wolves linked to aspen?")
    result = GraphRetriever(graph, chunks).retrieve(seeds)
    assert [p["nodes"] for p in result["paths"]] in ([["gray wolves", "elk", "aspen"]], [["aspen", "elk", "gray wolves"]])
    assert {"yell-ecology-01#c01", "yell-ecology-01#c02"} <= {c["chunk_id"] for c in result["chunks"]}


def test_traversal_reaches_chunks_that_do_not_mention_the_seed(toy):
    graph, chunks, _ = toy
    seeds = link(toy, "What do wolves eat?")
    r = GraphRetriever(graph, chunks)
    direct = {c["chunk_id"] for c in r.retrieve(seeds, traversal=False)["chunks"]}
    full = {c["chunk_id"] for c in r.retrieve(seeds)["chunks"]}
    assert direct == {"yell-ecology-01#c01"}
    assert "yell-ecology-01#c02" in full and "romo-history-01#c01" not in full


def test_pagerank_favours_nearer_entities(toy):
    graph, chunks, _ = toy
    ppr = GraphRetriever(graph, chunks).pagerank(link(toy, "wolves"))
    assert ppr["gray wolf"] > ppr["aspen"] > ppr["enos mill"]
    assert sum(ppr.values()) == pytest.approx(1)


def small_linker(*names):
    graph = nx.MultiDiGraph()
    for name, kind in names:
        graph.add_node(name.lower(), name=name, type=kind, aliases=[])

    class Same:
        """Every text gets the same vector, so embedding similarity is always 1."""

        def embed(self, texts):
            return [np.ones(4) for _ in texts]
    return EntityLinker(graph, {"glac": "Glacier National Park"}, Same())


def test_capitalised_glacier_inside_a_sentence_is_the_park():
    linker = small_linker(("Glacier National Park", "Park"), ("glacier", "Landform"))
    assert {s["mention"]: s["type"] for s in linker.link("Which bears live in Glacier?")}["Glacier"] == "Park"
    assert {s["mention"]: s["type"] for s in linker.link("How does a glacier move?")}["a glacier"] == "Landform"


def test_numbers_and_generic_words_are_not_linked_by_similarity():
    linker = small_linker(("2019", "TimePeriod"))
    assert linker.link("2018 species?") == []
    assert linker.link("What happened in 2019?")[0]["name"] == "2019"
