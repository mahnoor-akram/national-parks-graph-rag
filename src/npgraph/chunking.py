"""Heading-aware chunking. Reference lists and link-only lines are skipped."""
import re

from .config import CHUNK_MAX_WORDS, CHUNK_MIN_WORDS, CHUNK_OVERLAP_WORDS, CHUNK_TARGET_WORDS

SKIP_SECTION = re.compile(
    r"^(references?|resources|bibliography|further reading|more information|additional (information|resources)|"
    r"related (information|links)|learn more|sources|literature cited|meet the managers)\b", re.I)
LINK_LINE = re.compile(
    r"^(learn more|read more|print out|see (a|the) list|return to|visit the|view |click |download|to view|source:|https?://)", re.I)
CITATION = re.compile(
    r"(doi\.org|https?://|\bRetrieved\b|\bpp?\. ?\d+|\d+\s?\(\d+\):\s?\d+|University Press|Open[- ]File Report|"
    r"\bJournal of\b|\bPublishing\b|KB PDF|MB PDF)", re.I)
YEAR = re.compile(r"\(?\b(18|19|20)\d\d[a-z]?\b\)?")


def is_noise(line):
    if LINK_LINE.match(line) and len(line.split()) < 30:
        return True
    return bool(CITATION.search(line) and YEAR.search(line) and len(line.split()) < 70)


def sections(text):
    """Yield (heading, paragraphs). A skipped section ends at the next heading."""
    heading, paras = "", []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Long "headings" in the source are styled paragraphs.
        if line.startswith("#") and len(line.split()) <= 15:
            if paras:
                yield heading, paras
            heading, paras = line.lstrip("# ").strip(), []
        else:
            line = line.lstrip("# ") if line.startswith("#") else line
            if not SKIP_SECTION.match(heading) and not is_noise(line):
                paras.append(line)
    if paras:
        yield heading, paras


def split_long(paragraph):
    """Split a paragraph that exceeds the maximum at sentence boundaries."""
    if len(paragraph.split()) <= CHUNK_MAX_WORDS:
        return [paragraph]
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+", paragraph):
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > CHUNK_TARGET_WORDS:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    return out + [" ".join(cur)]


def overlap_tail(text):
    """Return the trailing whole sentences that fit in the overlap size."""
    tail = []
    for s in reversed(re.split(r"(?<=[.!?])\s+", text)):
        if sum(len(x.split()) for x in tail) + len(s.split()) > CHUNK_OVERLAP_WORDS:
            break
        tail.insert(0, s)
    return " ".join(tail)


def chunk_document(doc):
    """Small neighbouring sections are packed together; their headings stay inline as 'Heading:' lines."""
    units = []
    for heading, paras in sections(doc["text"]):
        for i, p in enumerate(x for para in paras for x in split_long(para)):
            units.append((heading, p, i == 0 and bool(heading) and heading != doc["title"]))
    groups, cur, size = [], [], 0
    for u in units:
        n = len(u[1].split())
        new_section = u[2] and size >= 200
        if cur and (size + n > CHUNK_MAX_WORDS or size >= CHUNK_TARGET_WORDS or new_section):
            groups.append(cur)
            same = cur[-1][0] == u[0]
            tail = overlap_tail(cur[-1][1]) if same else ""
            cur = [(u[0], tail, False)] if tail else []
            size = len(tail.split())
        cur.append(u)
        size += n
    if cur:
        if groups and size < CHUNK_MIN_WORDS:
            groups[-1] += cur
        else:
            groups.append(cur)
    chunks = []
    for i, g in enumerate(groups, 1):
        lines = [x for h, p, first in g for x in ([f"{h}:"] if first else []) + [p]]
        chunks.append({
            "chunk_id": f"{doc['doc_id']}#c{i:02d}", "doc_id": doc["doc_id"], "park_code": doc["park_code"],
            "park_name": doc["park_name"], "title": doc["title"], "url": doc["url"],
            "section": g[0][0] or doc["title"], "text": "\n".join(lines)})
    return chunks


def chunk_corpus(docs):
    return [c for d in docs for c in chunk_document(d)]
