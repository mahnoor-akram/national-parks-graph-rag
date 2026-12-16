# National Parks Graph RAG

A question-answering system over 36 National Park Service pages. It turns the pages into a knowledge graph, finds evidence by walking that graph from the entities in a question, and answers with citations or abstains.

## How it works

```mermaid
flowchart TD
    subgraph Build["Built once"]
        D["36 pages, 169 chunks"] --> X["Extraction: entities and relations with quotes"]
        X --> V["Validation in code: quotes, types, entities"]
        V --> R["Name resolution: aliases, near-identical spellings"]
        R --> G[("Knowledge graph, every edge linked to its chunk")]
    end
    Q[Question] --> L["Entity linking: exact, fuzzy, embedding"]
    L -->|nothing linked| A[Abstain]
    L --> P["Personalized PageRank from the linked entities"]
    G --> P
    P --> E["Two-hop expansion and shortest paths between entities"]
    E --> C["Up to 6 chunks and 20 relations"]
    C --> N["Generate a cited answer"]
    N -->|insufficient or no valid citation| A
    N --> O["Answer with [doc_id#cNN] citations"]
```

**Building the graph**

1. **Chunks.** 169 heading-aware chunks, target 320 words.
2. **Extraction.** `openai/gpt-oss-20b` reads two chunks per call and returns entities of 10 types and relations from 15 predicates. Every relation must carry a quote copied from the chunk.
3. **Validation.** Code drops a relation if the quote is not in the chunk, if the quote does not mention the entities, if an entity is not in the list, or if the entity types do not fit the predicate.
4. **Resolution.** Names are normalized and matched to a short alias list. Near-identical spellings of the same type are merged under strict rules.
5. **Graph.** A NetworkX directed multigraph. Every node and edge keeps the chunks it came from.

**Answering**

1. **Entity linking**, without an LLM: exact name or alias, then fuzzy match (at least 90 of 100), then embedding similarity (at least 0.80, `BAAI/bge-small-en-v1.5`). Numbers and generic words are never matched by similarity. At most 6 entities.
2. **Personalized PageRank** from the linked entities, damping 0.75. Entities found in few chunks get more starting weight.
3. **Expansion and paths.** Two hops, at most 15 neighbours per node, and shortest paths of up to 4 edges between linked entities. The path cost favours strong relations and avoids hubs.
4. **Selection.** Chunks are scored by the PageRank of their entities and by the relations they support. The best chunk per linked entity and up to two path chunks are placed first. At most 6 chunks and 2,300 words.
5. **Generation.** `openai/gpt-oss-120b` answers from these chunks and relations only. Citations to anything it was not shown are removed. Without a valid citation, the system abstains.

There is no vector search over chunks. A chunk can only be reached through the graph.

### Not implemented

Community detection and community summaries, so this is not Microsoft's GraphRAG. There are also no graph embeddings, graph neural networks, graph query language or model-written graph queries. The graph walk is close in spirit to HippoRAG ([arXiv:2405.14831](https://arxiv.org/abs/2405.14831)), but the schema, checks, paths and scoring are this project's own.

## The graph

| Item | Value |
|---|---:|
| Nodes / edges | 1,000 / 666 |
| Relations proposed / kept / dropped | 1,107 / 666 / 441 |
| Entities found in more than one document | 129 |
| Largest connected part | 475 nodes |
| Nodes without any relation | 469 |

Most drops were quotes that do not mention both entities (148), types that do not fit the predicate (145) and quotes not found in the chunk (76). Full figures are in `data/graph/graph_stats.md`, and every dropped relation is in `data/graph/dropped_relations.jsonl`. Extraction took 139 successful calls.

**Relation quality.** In a random sample of 50 kept relations, 37 were supported by their quote, 12 were wrong and 1 was unclear (74% supported). A large language model made this check by reading each quote; no person has reviewed it. The sample and verdicts are in `data/graph/relation_sample.tsv`. Two wrong ones:

- *elk FEEDS_ON coyotes*, from "elk … are an important food for … bald eagles and coyotes" (direction reversed)
- *National Register of Historic Places ESTABLISHED Beatrice Willard Alpine Tundra Research Plots*, from "Listed on the National Register of Historic Places"

## Setup

Python 3.11 or later (developed on 3.13).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use "source .venv/bin/activate" on Linux or macOS
pip install -r requirements.txt
pip install -e .
copy .env.example .env          # then put your Groq key in .env
```

Get a key at <https://console.groq.com/keys>. `.env` is ignored by git. The embedding model (about 65 MB) downloads on first use.

## Commands

```bash
python -m npgraph stats
python -m npgraph ask "What do wolves eat in Yellowstone?"
python -m npgraph ask "..." --no-traversal   # ablation: only chunks that mention a linked entity
python -m npgraph ask "..." --json           # full result
python -m npgraph build-graph                # rebuild from the saved extraction output, no model calls
python -m npgraph build-graph --extract      # call the model for chunks without saved output
python scripts/run_examples.py               # rebuild examples/
```

To extract everything again, delete `data/graph/extractions.jsonl` first. With the limits below this takes several hours or longer.

## Examples

Full results, with linked entities, paths and scores, are in `examples/`, run on 2026-12-17. Every completed demo run is kept, including the failure.

| Question | Result |
|---|---|
| What do wolves eat in Yellowstone? | Cited answer (elk) |
| How did John Muir and Enos Mills each help to create a national park? | Cited answer from two parks' pages |
| What is the entrance fee for Zion National Park? | Abstained; the corpus has no fees |
| Which parks did the Civilian Conservation Corps build trails in, and what species of bear live in Glacier? | **Wrongly abstained.** The corpus holds the answer, but the passages found did not cover both parts. |

## Evaluation

19 questions were run on this system and on the companion project, each also with its distinguishing step switched off.

| | Graph RAG | Corrective RAG |
|---|---:|---:|
| Single-document questions judged correct | 8 of 10 | 10 of 10 |
| Multi-document questions judged correct / partly correct | 2 / 2 of 5 | 2 / 2 of 5 |
| Wrongly abstained | 3 of 15 | 1 of 15 |
| Correctly abstained | 4 of 4 | 4 of 4 |
| Median latency | 1.0 s | 5.0 s |

In this test, switching graph traversal off (`--no-traversal`) made no clear difference: it found the same documents and wrongly abstained on 2 questions instead of 3.

| Wrong abstention | Cause |
|---|---|
| q02 | Linking missed the entity: the question describes the California condor without naming it |
| q09 | Passage selection: "glacier" and the park's name lead to too many chunks, and neither gold passage was chosen |
| q15 | Passage selection: all six places went to one of the two parks in the question |

In all three the answering model refused, correctly given what it was shown. None was caused by a missing path or the score threshold. Latency leaves out waits for rate limits. The questions were drafted and the answers graded by large language models, and the set is small, so small differences mean little. The questions and the scorer are in `eval/`.

## Limitations

- **What is not extracted cannot be found.** Almost half of the entities have no relation, so many facts are reachable only through a park or species node.
- **Some relations are wrong** (see above). The quote is always real, but it can be misread.
- **Parks are hubs.** A question that names only a park gives a weak signal about which of its chunks matters.
- **Linking is literal.** An entity that is described instead of named is often missed.
- **Thresholds** were set on a few development words and questions, not on a labelled set.
- **Corpus gaps.** There is no history page for Olympic, no geology page for Great Smoky Mountains or Rocky Mountain, and Yosemite has an overview page instead of a geology page.

## Request limits

Groq allowed 100 requests per model and 8,000 tokens per minute on the key used; one request returns about every 14 minutes. The client caches replies on disk, keeps under the token limit, retries temporary errors and stops at a local budget of 90 requests per model (`LLM_DAILY_BUDGET`). Extraction saves after every call and resumes where it stopped. If a long reply breaks off, the complete items are recovered.

## Tests

```bash
python -m pytest            # offline, model calls are mocked
python -m pytest -m live    # one real Groq call
```

They cover chunking, quote and type checks, recovery of broken replies, name merging, provenance, linking, traversal, abstention, citation checks and the client.

## Reproducibility

- Corpus files are checked against `data/corpus/CHECKSUMS.sha256`. The extraction output is included, so the graph can be rebuilt exactly without model calls.
- Temperature is 0 and the seed is 42. Hosted models can still vary between runs.
- The evaluation questions and scorer shared with the companion Corrective RAG project are in `eval/`.

## Corpus

36 pages from [nps.gov](https://www.nps.gov) covering the geology, ecology and history of 10 parks. Sources and retrieval dates are in `data/corpus/manifest.csv`, and attribution is in `data/corpus/ATTRIBUTION.md`. This project is not affiliated with or endorsed by the National Park Service.
