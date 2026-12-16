"""Link a question to graph entities without an LLM: exact/alias, then fuzzy, then embedding."""
import os
import re

import numpy as np
from rapidfuzz import fuzz, process

from .config import CACHE_DIR, EMBED_MODEL
from .resolution import alias_map, normalize_name

FUZZY_THRESHOLD = 90
EMBED_THRESHOLD = 0.80  # on 58 development words, matches from 0.76 to 0.80 were wrong and nearly all above were right
MAX_NGRAM = 7
MAX_SEEDS = 6
STOP = set("""a an the of in on at to for from by with and or but is are was were be been do does did how what which who whom
whose when where why that this these those it its their there as into about between during after before both also can could
would should may might has have had not no any all some more most many much than then them they you your i we us our if
between common share shared connect connected connection relate related relationship play played role help helped make made
build built name list describe explain tell give compare happen happened become became get got use used part year day time kind type
number long old big large first park parks national""".split())
# Too generic to anchor retrieval alone.
GENERIC = {"park", "national park", "area", "people", "visitor", "animal", "plant", "wildlife", "species", "earth", "world",
           "united states", "land", "region", "ecosystem", "history", "nature"}


def words_of(text):
    return re.findall(r"[^\W_]+(?:[.'’&-][^\W_]+)*", text)


class EntityLinker:
    def __init__(self, graph, parks, embedder=None):
        self.graph, self.embedder, self._matrix = graph, embedder, None
        self.names = {}
        for key, n in graph.nodes(data=True):
            for s in [n["name"], *n["aliases"]]:
                self.names.setdefault(normalize_name(s), key)
        self.names.update({k: k for k in graph})
        for a, key in alias_map(parks).items():
            if key in graph:
                self.names[a] = key
        self.lookup = [n for n in self.names if len(n) >= 5]
        self.park_words = {name.removesuffix(" National Park"): normalize_name(name) for name in parks.values()
                           if " " not in name.removesuffix(" National Park") and normalize_name(name) in graph}
        self.keys = [k for k in graph if k not in GENERIC]

    def _embed(self, texts):
        if self.embedder is None:
            # The model is public; do not send a stored Hugging Face login, which may have expired.
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            from fastembed import TextEmbedding
            self.embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(CACHE_DIR / "fastembed"))
        v = np.asarray(list(self.embedder.embed(list(texts))), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def link(self, question):
        """Return seeds as [{"entity", "name", "type", "score", "method", "mention"}], best first."""
        words = words_of(question)
        used, found = [False] * len(words), {}

        def add(key, score, method, mention):
            if key not in GENERIC and score > found.get(key, {"score": 0})["score"]:
                n = self.graph.nodes[key]
                found[key] = {"entity": key, "name": n["name"], "type": n["type"], "score": round(float(score), 3),
                              "method": method, "mention": mention}

        spans = [(i, i + n) for n in range(min(MAX_NGRAM, len(words)), 0, -1) for i in range(len(words) - n + 1)]
        for i, j in spans:  # longest exact match wins; its words are consumed
            norm = normalize_name(" ".join(words[i:j]))
            if any(used[i:j]) or norm not in self.names or (j - i == 1 and words[i].lower() in STOP):
                continue
            key = self.names[norm]
            if i > 0 and j - i == 1 and words[i] in self.park_words:  # "Glacier" inside a sentence is the park
                key = self.park_words[words[i]]
            add(key, 1.0, "exact", " ".join(words[i:j]))
            used[i:j] = [True] * (j - i)
        # Numbers must match exactly, and generic words alone do not anchor retrieval.
        open_spans = [(i, j) for i, j in spans if j - i <= 4 and not any(used[i:j])
                      and not re.search(r"\d", " ".join(words[i:j])) and normalize_name(" ".join(words[i:j])) not in GENERIC
                      and words[i].lower() not in STOP and words[j - 1].lower() not in STOP]
        for i, j in open_spans:
            norm = normalize_name(" ".join(words[i:j]))
            if any(used[i:j]) or len(norm) < 5:
                continue
            hit = process.extractOne(norm, self.lookup, scorer=fuzz.ratio, score_cutoff=FUZZY_THRESHOLD)
            if hit:
                add(self.names[hit[0]], hit[1] / 100, "fuzzy", " ".join(words[i:j]))
                used[i:j] = [True] * (j - i)
        left = [(i, j) for i, j in open_spans if not any(used[i:j]) and j - i <= 3 and len("".join(words[i:j])) > 3]
        if left and self.keys:
            if self._matrix is None:
                self._matrix = self._embed([self.graph.nodes[k]["name"] for k in self.keys])
            mentions = [" ".join(words[i:j]) for i, j in left]
            sims = self._embed(mentions) @ self._matrix.T
            for (i, j), row, m in sorted(zip(left, sims, mentions), key=lambda x: -x[1].max()):
                best = int(row.argmax())
                if row[best] >= EMBED_THRESHOLD and not any(used[i:j]):
                    add(self.keys[best], row[best], "embedding", m)
                    used[i:j] = [True] * (j - i)
        return sorted(found.values(), key=lambda s: (-s["score"], s["entity"]))[:MAX_SEEDS]
