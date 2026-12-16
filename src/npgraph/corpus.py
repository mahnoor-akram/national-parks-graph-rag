"""Load the frozen corpus after checking its SHA-256 checksums."""
import hashlib
import json

from .config import CORPUS_DIR


def verify(folder=CORPUS_DIR):
    for line in (folder / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def load_documents(folder=CORPUS_DIR):
    verify(folder)
    with (folder / "documents.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
