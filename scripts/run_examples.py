"""Run the demo questions and save each full result to examples/."""
import json
import sys

from npgraph.config import ROOT
from npgraph.pipeline import GraphRAG

QUESTIONS = {
    "01_single_fact": "What do wolves eat in Yellowstone?",
    "02_two_parts": "Which parks did the Civilian Conservation Corps build trails in, and what species of bear live in Glacier?",
    "04_two_people": "How did John Muir and Enos Mills each help to create a national park?",
    "03_unanswerable": "What is the entrance fee for Zion National Park?",
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rag = GraphRAG()
    for name, question in QUESTIONS.items():
        if sys.argv[1:] and name[:2] not in sys.argv[1:]:
            continue
        out = rag.ask(question)
        (ROOT / "examples" / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
        print(f"\n=== {question}\n{out['answer']}\nCitations: {out['citations']}")
        print("Entities:", [s["name"] for s in out["seed_entities"]])
        for p in out["graph_paths"]:
            print("Path:", " -> ".join(p["nodes"]))
        if out["abstained"]:
            print("Abstained:", out["abstain_reason"])


if __name__ == "__main__":
    main()
