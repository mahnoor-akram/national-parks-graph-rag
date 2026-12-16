from npgraph.chunking import chunk_corpus, chunk_document, is_noise
from npgraph.config import CHUNK_MAX_WORDS, CHUNK_OVERLAP_WORDS
from npgraph.corpus import load_documents


def doc(text):
    return {"doc_id": "yell-geology-01", "park_code": "yell", "park_name": "Yellowstone National Park",
            "title": "T", "url": "u", "text": text}


def test_references_and_link_lines_are_skipped():
    text = "# T\n\nGeysers erupt often here.\n\nLearn more about geysers\n\n## References\n\nSmith, J. 2001. Some book.\n\n## After\n\nGlaciers moved."
    body = " ".join(c["text"] for c in chunk_document(doc(text)))
    assert "Geysers erupt" in body and "Glaciers moved" in body
    assert "Smith" not in body and "Learn more" not in body


def test_citation_line_detection_spares_prose():
    assert is_noise("Alden, W. C. (1914). Glaciers of Glacier National Park. https://doi.org/10.3133/70200436")
    assert not is_noise("In 1914 the survey mapped the glaciers of the park.")


def test_long_text_splits_with_overlap():
    sentences = [f"Sentence number {i} describes the rocks of the canyon in some detail." for i in range(120)]
    chunks = chunk_document(doc("# T\n\n" + " ".join(sentences)))
    assert len(chunks) > 2
    assert chunks[1]["text"].split(". ")[0] in chunks[0]["text"]


def test_corpus_chunks_have_unique_ids_and_bounded_size():
    chunks = chunk_corpus(load_documents())
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert max(len(c["text"].split()) for c in chunks) <= CHUNK_MAX_WORDS + CHUNK_OVERLAP_WORDS + 60
    assert {c["doc_id"] for c in chunks} == {d["doc_id"] for d in load_documents()}
