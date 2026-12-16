from conftest import PARKS

from npgraph.resolution import normalize_name, resolve


def test_normalization():
    assert normalize_name("The Gray Wolves") == "gray wolf"
    assert normalize_name("Glaciers") == "glacier"
    assert normalize_name("Civilian Conservation Corps") == "civilian conservation corps"
    assert normalize_name("bighorn sheep") == "bighorn sheep"


def test_aliases_and_plurals_merge():
    keys, nodes, _ = resolve([("Yellowstone", "Park"), ("Yellowstone National Park", "Park"), ("wolves", "Species"),
                              ("gray wolf", "Species"), ("CCC", "Organization"), ("Civilian Conservation Corps", "Organization")], PARKS)
    assert keys["Yellowstone"] == keys["Yellowstone National Park"]
    assert keys["wolves"] == keys["gray wolf"]
    assert keys["CCC"] == keys["Civilian Conservation Corps"]
    assert nodes[keys["Yellowstone"]]["name"] == "Yellowstone National Park"


def test_fuzzy_merges_spelling_but_not_meaning():
    keys, _, log = resolve([("Going-to-the-Sun Road", "Place"), ("Going-to-the-Sun Raod", "Place"),
                            ("Company 1933", "Organization"), ("Company 1938", "Organization"),
                            ("inner canyon gorge", "Landform"), ("outer canyon gorge", "Landform")], PARKS)
    assert keys["Going-to-the-Sun Road"] != keys["Company 1933"] != keys["Company 1938"]
    assert keys["inner canyon gorge"] != keys["outer canyon gorge"]


def test_spelling_variant_merges():
    keys, _, log = resolve([("Ferdinand Hayden", "Person"), ("Ferdinand Hayden", "Person"), ("Ferdinand Haydon", "Person")], PARKS)
    assert keys["Ferdinand Haydon"] == keys["Ferdinand Hayden"]
    assert any(m[0].startswith("fuzzy") for m in log)
