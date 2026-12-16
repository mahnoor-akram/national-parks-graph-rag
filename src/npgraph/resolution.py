"""Entity name normalization, aliases and fuzzy merging."""
import re
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from .extraction import normalize_text

FUZZY_THRESHOLD = 92  # rapidfuzz token_sort_ratio, 0-100
PARK_ALIASES = {
    "yell": ["yellowstone", "yellowstone np", "ynp"],
    "grca": ["grand canyon np"],
    "yose": ["yosemite", "yosemite np"],
    "zion": ["zion", "zion np"],
    "grsm": ["great smoky mountains", "great smokies", "the smokies", "smokies", "smoky mountains", "gsmnp"],
    "ever": ["everglades", "the everglades", "everglades np"],
    "olym": ["olympic np", "olympic park"],
    "acad": ["acadia", "acadia np"],
    "romo": ["rocky mountain np", "rocky", "rmnp"],
    "glac": ["glacier np", "glacier park"],
}
ALIASES = {
    "civilian conservation corps": ["ccc", "civilian conservation corps (ccc)", "c.c.c."],
    "national park service": ["nps", "national park service (nps)", "park service"],
    "franklin d. roosevelt": ["fdr", "franklin delano roosevelt", "president franklin delano roosevelt",
                              "president franklin d. roosevelt", "president franklin roosevelt", "franklin roosevelt"],
    "theodore roosevelt": ["president theodore roosevelt", "teddy roosevelt", "president teddy roosevelt"],
    "john muir": ["muir"],
    "elk": ["cervus elaphus", "cervus canadensis", "wapiti"],
    "black bear": ["american black bear", "ursus americanus"],
    "grizzly bear": ["grizzly", "ursus arctos horribilis"],
    "gray wolf": ["wolf", "grey wolf", "canis lupus"],
    "california condor": ["condor", "gymnogyps californianus"],
    "bison": ["american bison", "buffalo", "bison bison"],
    "volcanism": ["volcanic activity", "volcanic eruption", "vulcanism"],
    "glaciation": ["glacial activity", "glacial erosion"],
}
# Words whose final "s" is not a plural.
KEEP_S = {"grass", "moss", "bus", "pass", "species", "virus", "gneiss", "corps", "canvas", "basis", "bass", "cypress",
          "brucellosis", "fungus", "ess", "texas", "kansas", "arkansas", "massachusetts", "illinois", "united states"}
IRREGULAR = {"wolves": "wolf", "calves": "calf", "geese": "goose", "mice": "mouse", "fungi": "fungus", "leaves": "leaf",
             "people": "people", "series": "series"}


def singular(word):
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word in KEEP_S or len(word) < 4 or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    return word[:-1] if word.endswith("s") else word


def normalize_name(name):
    """Lowercase, drop punctuation and a leading article, and make the last word singular."""
    n = normalize_text(name)
    n = re.sub(r"'s\b", "", n)
    n = re.sub(r"[^\w\s.&-]", " ", n)
    n = re.sub(r"\.(?=\s|$)", "", n).replace("-", " ")
    words = n.split()
    if len(words) > 1 and words[0] in {"the", "a", "an"}:
        words = words[1:]
    if words:
        words[-1] = singular(words[-1])
    return " ".join(words)


def alias_map(parks):
    """Normalized alias -> normalized canonical name. parks maps park_code to park_name."""
    out = {}
    for code, name in parks.items():
        for a in [code, name, *PARK_ALIASES.get(code, [])]:
            out[normalize_name(a)] = normalize_name(name)
    for name, aliases in ALIASES.items():
        for a in [name, *aliases]:
            out[normalize_name(a)] = normalize_name(name)
    return out


def _compatible(a, b):
    """Block merges that a high ratio alone would allow: different numbers, or a swapped whole word."""
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    wa, wb = set(a.split()), set(b.split())
    left, right = sorted(wa - wb), sorted(wb - wa)
    if not left or not right:
        return not left and not right  # same words in another order; extra words may change the meaning
    return len(left) == len(right) and all(len(x) > 4 and len(y) > 4 and fuzz.ratio(x, y) >= 80 and x[0] == y[0]
                                           for x, y in zip(left, right))


def resolve(mentions, parks):
    """mentions: list of (surface name, type). Returns (surface -> key, nodes, merge log).

    nodes maps key -> {"name", "type", "aliases"}; types are chosen by majority vote.
    """
    aliases = alias_map(parks)
    park_keys = {normalize_name(n): n for n in parks.values()}
    count, types, surfaces, log = Counter(), defaultdict(Counter), defaultdict(Counter), []
    first = {}
    for surface, kind in mentions:
        norm = normalize_name(surface)
        key = aliases.get(norm, norm)
        if key != norm:
            log.append(("alias", surface, key))
        first[surface] = key
        count[key] += 1
        types[key][kind] += 1
        surfaces[key][surface] += 1
    major = {k: c.most_common(1)[0][0] for k, c in types.items()}
    parent = {}
    ordered = sorted(count, key=lambda k: (-count[k], k))
    for i, k in enumerate(ordered):
        if len(k) < 6 or k in park_keys:
            continue
        for target in ordered[:i]:
            if target in parent or major[target] != major[k] or len(target) < 6:
                continue
            score = fuzz.token_sort_ratio(k, target)
            if score >= FUZZY_THRESHOLD and _compatible(k, target):
                parent[k] = target
                log.append((f"fuzzy {score:.0f}", k, target))
                break
    final = {s: parent.get(k, k) for s, k in first.items()}
    nodes = {}
    for key in ordered:
        root = parent.get(key, key)
        node = nodes.setdefault(root, {"surfaces": Counter(), "types": Counter()})
        node["surfaces"] += surfaces[key]
        node["types"] += types[key]
    out = {}
    for key, n in nodes.items():
        if key in park_keys:
            name, kind = park_keys[key], "Park"
        else:
            name, kind = n["surfaces"].most_common(1)[0][0], n["types"].most_common(1)[0][0]
        out[key] = {"name": name, "type": kind, "aliases": sorted(set(n["surfaces"]) - {name})}
    for key, name in park_keys.items():
        out.setdefault(key, {"name": name, "type": "Park", "aliases": []})
    return final, out, sorted(set(log))
