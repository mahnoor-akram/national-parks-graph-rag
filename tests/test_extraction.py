from conftest import ent, make_chunk, rel

from npgraph.extraction import quote_supported, validate

TEXT = "Gray wolves were reintroduced to Yellowstone\nin 1995.  The park’s elk declined afterwards."
CHUNK = make_chunk("yell-ecology-01#c01", TEXT)


def run(*relations):
    raw = {"entities": ent(("gray wolf", "Species"), ("Yellowstone", "Park"), ("elk", "Species"), ("decline", "Event")),
           "relations": list(relations)}
    _, kept, dropped = validate(raw, CHUNK)
    return kept, [reason for reason, _ in dropped]


def test_quote_matching_ignores_case_space_and_curly_quotes():
    assert quote_supported("reintroduced to yellowstone in 1995", TEXT)
    assert quote_supported("The park's elk declined", TEXT)
    assert not quote_supported("wolves were removed from Yellowstone", TEXT)
    assert not quote_supported("1995", TEXT)


def test_supported_relation_is_kept():
    kept, dropped = run(rel("gray wolf", "REINTRODUCED_TO", "Yellowstone", "Gray wolves were reintroduced to Yellowstone"))
    assert len(kept) == 1 and not dropped


def test_bad_relations_are_dropped_with_a_reason():
    q = "Gray wolves were reintroduced to Yellowstone"
    _, dropped = run(
        rel("gray wolf", "REINTRODUCED_TO", "Yellowstone", "Wolves came back to the park in winter"),
        rel("gray wolf", "BUILT", "Yellowstone", q),
        rel("gray wolf", "FEEDS_ON", "bison", q),
        rel("gray wolf", "FEEDS_ON", "elk", q),
        rel("elk", "FEEDS_ON", "elk", q))
    assert dropped == ["quote not in passage", "type signature", "endpoint not in entities",
                       "quote does not mention endpoint", "self relation"]
