import hashlib
import json

import numpy as np
import pytest

from npgraph.graph_build import build

PARKS = {"yell": "Yellowstone National Park", "romo": "Rocky Mountain National Park"}


def make_chunk(cid, text, park="yell", title="Test"):
    return {"chunk_id": cid, "doc_id": cid.split("#")[0], "park_code": park, "park_name": PARKS[park],
            "title": title, "url": "https://www.nps.gov/", "section": title, "text": text}


def ent(*pairs):
    return [{"name": n, "type": t} for n, t in pairs]


def rel(s, p, o, q):
    return {"subject": s, "predicate": p, "object": o, "quote": q}


class FakeEmbedder:
    """Deterministic vectors: unrelated texts are close to orthogonal."""

    def embed(self, texts):
        for t in texts:
            seed = int(hashlib.sha256(t.lower().encode()).hexdigest()[:8], 16)
            yield np.random.default_rng(seed).normal(size=64)


class FakeClient:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def chat(self, model, messages, **params):
        self.calls.append((model, messages, params))
        content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return {"content": content, "model": model, "usage": {}, "latency_s": 0.1, "cached": False}


@pytest.fixture
def toy():
    """Gray wolf - elk - aspen across two parks, plus an unconnected person."""
    texts = {
        "yell-ecology-01#c01": ("Gray wolves feed on elk in the northern range of the park.", "yell"),
        "yell-ecology-01#c02": ("Elk feed on aspen shoots during the winter months.", "yell"),
        "romo-ecology-01#c01": ("Aspen groves are threatened by heavy browsing in the valley.", "romo"),
        "romo-history-01#c01": ("Enos Mills advocated for Rocky Mountain National Park for years.", "romo"),
    }
    chunks = [make_chunk(c, t, p) for c, (t, p) in texts.items()]
    raw = {
        "yell-ecology-01#c01": {"entities": ent(("gray wolves", "Species"), ("elk", "Species")),
                                "relations": [rel("gray wolves", "FEEDS_ON", "elk", "Gray wolves feed on elk")]},
        "yell-ecology-01#c02": {"entities": ent(("elk", "Species"), ("aspen", "Species")),
                                "relations": [rel("elk", "FEEDS_ON", "aspen", "Elk feed on aspen shoots")]},
        "romo-ecology-01#c01": {"entities": ent(("aspen", "Species"), ("browsing", "Event")),
                                "relations": [rel("aspen", "THREATENED_BY", "browsing", "Aspen groves are threatened by heavy browsing")]},
        "romo-history-01#c01": {"entities": ent(("Enos Mills", "Person"), ("Rocky Mountain National Park", "Park")),
                                "relations": [rel("Enos Mills", "ADVOCATED_FOR", "Rocky Mountain National Park",
                                                  "Enos Mills advocated for Rocky Mountain National Park")]},
    }
    graph, report = build(chunks, raw)
    return graph, {c["chunk_id"]: c for c in chunks}, report
