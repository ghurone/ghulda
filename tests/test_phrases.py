import pytest

from ghulda import Phrases

DOCS = [["central", "bank", "raise", "rate"]] * 20 + [["central", "station"], ["bank", "holiday"]] * 3


def test_merge_and_append_modes():
    phrases = Phrases(min_count=2, threshold=0.1).fit(DOCS)
    doc = ["the", "central", "bank", "raise"]
    assert phrases.transform_doc(doc, mode="merge") == ["the", "central_bank", "raise"]
    assert phrases.transform_doc(doc, mode="append") == doc + ["central_bank"]


def test_default_mode_is_append_and_input_is_not_mutated():
    phrases = Phrases(min_count=2, threshold=0.1).fit(DOCS)
    docs = [["central", "bank"]]
    out = phrases.transform(docs)
    assert out == [["central", "bank", "central_bank"]]
    assert docs == [["central", "bank"]]


def test_custom_delimiter_is_respected():
    # ghulda 1.x looked for "_" even when another delimiter was used
    phrases = Phrases(min_count=2, threshold=0.1, delimiter="+").fit(DOCS)
    doc = ["already_joined", "central", "bank"]
    assert phrases.transform_doc(doc) == doc + ["central+bank"]


def test_threshold_and_npmi():
    assert Phrases(min_count=2, threshold=1e9).fit(DOCS).export_phrases() == {}
    npmi = Phrases(min_count=2, threshold=0.3, scoring="npmi").fit(DOCS)
    found = npmi.export_phrases()
    assert "central_bank" in found and -1 <= found["central_bank"] <= 1


def test_connector_words():
    docs = [["bank", "of", "england", "report"]] * 10
    phrases = Phrases(min_count=2, threshold=0.1, connector_words={"of"}).fit(docs)
    assert phrases.transform_doc(["bank", "of", "england"], mode="merge") == ["bank_of_england"]


@pytest.mark.parametrize("kwargs", [
    dict(min_count=0), dict(threshold=0), dict(scoring="npmi", threshold=2),
    dict(scoring="other"), dict(mode="replace"),
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        Phrases(**kwargs)


TRIGRAM_DOCS = ([["new", "york", "city"]] * 12
                + [["city", "hall"], ["york", "minster"], ["new", "car"], ["old", "city"]] * 3)


def test_max_words_three_finds_trigrams():
    phrases = Phrases(min_count=3, threshold=0.3, scoring="npmi", max_words=3).fit(TRIGRAM_DOCS)
    doc = ["new", "york", "city"]
    merged = phrases.transform_doc(doc, mode="merge")
    assert any(tok.count("_") == 2 for tok in merged)          # a three-word phrase
    assert all(tok.count("_") <= 2 for tok in merged)
    appended = phrases.transform_doc(doc, mode="append")
    assert appended[:3] == doc
    added = appended[3:]
    assert any(t.count("_") == 1 for t in added) and any(t.count("_") == 2 for t in added)


def test_max_words_two_never_builds_longer_phrases():
    two = Phrases(min_count=3, threshold=0.3, scoring="npmi").fit(TRIGRAM_DOCS)
    assert all(tok.count("_") <= 1 for tok in two.transform_doc(["new", "york", "city"], mode="merge"))
    assert len(two.layers) == 1


def test_max_words_caps_adjacent_phrases():
    docs = [["central", "bank", "interest", "rate"]] * 15 + [["central"], ["bank"], ["interest"], ["rate"]] * 2
    three = Phrases(min_count=3, threshold=0.1, scoring="npmi", max_words=3).fit(docs)
    assert three.transform_doc(docs[0], mode="merge") == ["central_bank", "interest_rate"]
    four = Phrases(min_count=3, threshold=0.1, scoring="npmi", max_words=4).fit(docs)
    assert four.transform_doc(docs[0], mode="merge") == ["central_bank_interest_rate"]


def test_one_threshold_per_pass():
    strict_second = Phrases(min_count=3, threshold=[0.3, 1.0], scoring="npmi", max_words=3).fit(TRIGRAM_DOCS)
    assert all(tok.count("_") <= 1 for tok in strict_second.transform_doc(["new", "york", "city"], mode="merge"))
    with pytest.raises(ValueError, match="one per pass"):
        Phrases(threshold=[10, 5, 2], max_words=3)
    with pytest.raises(ValueError):
        Phrases(threshold=[0.5, 2.0], scoring="npmi", max_words=3)


def test_max_words_equals_stacking_two_phrases_when_nothing_exceeds_the_limit():
    layered = Phrases(min_count=3, threshold=0.3, scoring="npmi", max_words=3).fit(TRIGRAM_DOCS)
    first = Phrases(min_count=3, threshold=0.3, scoring="npmi").fit(TRIGRAM_DOCS)
    merged = first.transform(TRIGRAM_DOCS, mode="merge")
    second = Phrases(min_count=3, threshold=0.3, scoring="npmi").fit(merged)
    stacked = second.transform(merged, mode="merge")
    assert layered.transform(TRIGRAM_DOCS, mode="merge") == stacked


def test_partial_fit_needs_a_single_pass():
    with pytest.raises(ValueError, match="max_words=2"):
        Phrases(max_words=3).partial_fit(TRIGRAM_DOCS)
    one = Phrases(min_count=3, threshold=0.3, scoring="npmi").partial_fit(TRIGRAM_DOCS[:12]).partial_fit(TRIGRAM_DOCS[12:])
    assert one.export_phrases() == Phrases(min_count=3, threshold=0.3, scoring="npmi").fit(TRIGRAM_DOCS).export_phrases()


@pytest.mark.parametrize("max_words", [1, 0, 2.5, True])
def test_invalid_max_words(max_words):
    with pytest.raises(ValueError):
        Phrases(max_words=max_words)


def test_connector_words_do_not_count_towards_max_words():
    docs = [["bank", "of", "england", "governor"]] * 12 + [["bank"], ["england"], ["governor"]] * 2
    two = Phrases(min_count=3, threshold=0.1, scoring="npmi", connector_words={"of"}).fit(docs)
    assert two.transform_doc(["bank", "of", "england"], mode="merge") == ["bank_of_england"]
    three = Phrases(min_count=3, threshold=0.1, scoring="npmi", connector_words={"of"}, max_words=3).fit(docs)
    assert three.transform_doc(docs[0], mode="merge") == ["bank_of_england_governor"]


def test_new_counts_and_settings_reach_transform():
    # transform keeps the accepted phrases of each pass; they must follow the counts and the threshold
    phrases = Phrases(min_count=3, threshold=0.5, scoring="npmi")
    phrases.partial_fit([["red", "car"], ["red"], ["car"]] * 3)
    assert phrases.transform_doc(["red", "car"], mode="merge") == ["red", "car"]
    phrases.partial_fit([["red", "car"]] * 20)
    assert phrases.transform_doc(["red", "car"], mode="merge") == ["red_car"]
    phrases.thresholds = [0.99]
    assert phrases.transform_doc(["red", "car"], mode="merge") == ["red", "car"]


def test_documents_can_be_generators():
    docs = [["central", "bank", "raise"]] * 10
    from_lists = Phrases(min_count=3, threshold=0.1).fit(docs)
    from_iters = Phrases(min_count=3, threshold=0.1).fit(iter(d) for d in docs)
    assert from_iters.export_phrases() == from_lists.export_phrases()
    assert from_iters.transform_doc(iter(docs[0])) == ["central", "bank", "raise", "central_bank"]
