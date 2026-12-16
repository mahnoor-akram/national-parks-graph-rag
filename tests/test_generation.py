from conftest import FakeClient, FakeEmbedder

from npgraph.generation import ABSTAIN, check_citations
from npgraph.pipeline import GraphRAG


def rag(toy, payload):
    graph, chunks, _ = toy
    client = FakeClient(payload)
    return GraphRAG(client, graph, chunks, FakeEmbedder()), client


def test_citation_check_removes_unknown_ids():
    text, valid, removed = check_citations("A [yell-ecology-01#c01]. B [zion-geology-01#c09]. C [yell-ecology-01#c01, yell-ecology-01#c02].",
                                           {"yell-ecology-01#c01", "yell-ecology-01#c02"})
    assert valid == ["yell-ecology-01#c01", "yell-ecology-01#c02"]
    assert removed == ["zion-geology-01#c09"] and "zion" not in text


def test_answer_with_citation(toy):
    r, client = rag(toy, {"sufficient": True, "answer": "They eat elk [yell-ecology-01#c01]."})
    out = r.ask("What do wolves eat?")
    assert not out["abstained"] and out["citations"] == ["yell-ecology-01#c01"]
    assert {"answer", "citations", "seed_entities", "graph_paths", "retrieved_chunks", "abstained",
            "latency_retrieval_ms", "latency_total_ms"} <= out.keys()
    assert len(client.calls) == 1


def test_abstains_without_calling_the_model_when_nothing_links(toy):
    r, client = rag(toy, {"sufficient": True, "answer": "France."})
    out = r.ask("Who won the 2018 football World Cup?")
    assert out["abstained"] and out["answer"] == ABSTAIN and out["abstain_reason"] == "no entity linked"
    assert not client.calls


def test_abstains_on_insufficient_uncited_or_broken_output(toy):
    for payload in ({"sufficient": False, "answer": "?"}, {"sufficient": True, "answer": "They eat elk."},
                    {"sufficient": True, "answer": "Elk [zion-geology-01#c01]."}, "not json"):
        out = rag(toy, payload)[0].ask("What do wolves eat?")
        assert out["abstained"] and out["answer"] == ABSTAIN and out["citations"] == []
