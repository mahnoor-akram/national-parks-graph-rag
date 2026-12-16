from conftest import ent, make_chunk, rel

from npgraph.extraction import by_passage, quote_supported, salvage, validate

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


def test_salvage_keeps_complete_items_from_a_broken_reply():
    text = ('{"p1":{"entities":[{"name":"elk","type":"Species"}],"relations":[{"subject":"elk"}]},'
            '"p2":{"entities":[{"name":"fire","type":"Event"}],"relations":[{"subject":"fire"},{"subject":"fi...')
    assert salvage(text, 2) == {"p1": {"entities": [{"name": "elk", "type": "Species"}], "relations": [{"subject": "elk"}]},
                                "p2": {"entities": [{"name": "fire", "type": "Event"}], "relations": [{"subject": "fire"}]}}
    assert salvage("", 2) == {}
    assert "p2" not in salvage('{"p1":{"entities":[],"relations":[]},"p2":{"entities":[{"name":"a"', 2)


def test_list_wrapped_replies_are_accepted():
    assert by_passage([{"p1": 1, "p2": 2}]) == by_passage([{"p1": 1}, {"p2": 2}]) == by_passage({"p1": 1, "p2": 2})
    assert by_passage([{"p1": 1}, {"entities": [], "relations": []}]) == {"p1": 1, "p2": {"entities": [], "relations": []}}
    assert by_passage("x") == {}
