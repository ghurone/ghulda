import numpy as np
import pytest

from ghulda import Corpus, Dictionary

DOCS = [
    ["casa", "rua", "casa", "porta"],
    ["rua", "carro", "porta"],
    ["casa", "carro", "janela", "casa"],
    ["arvore", "rua"],
]


def test_ids_follow_first_appearance_sorted_within_document():
    d = Dictionary(DOCS)
    assert d.id2token == ["casa", "porta", "rua", "carro", "janela", "arvore"]
    assert d.dfs == [2, 2, 3, 2, 1, 1]
    assert d.cfs == [4, 2, 3, 2, 1, 1]
    assert (d.num_docs, d.num_pos, d.num_nnz) == (4, 13, 11)


def test_to_corpus_matches_doc2bow():
    d = Dictionary(DOCS)
    corpus = d.to_corpus(DOCS)
    assert corpus.to_bow() == [[(i, float(c)) for i, c in d.doc2bow(doc)] for doc in DOCS]
    assert corpus.dictionary is d
    assert corpus.num_tokens == 13


def test_unknown_tokens_are_dropped():
    d = Dictionary(DOCS)
    assert d.doc2bow(["casa", "xyz", "casa"]) == [(0, 2)]
    assert d.to_corpus([["xyz"]]).matrix.nnz == 0


def test_filter_extremes():
    d = Dictionary(DOCS).filter_extremes(no_below=2, no_above=0.5)
    # 'rua' is in 3/4 docs (> 0.5), 'janela'/'arvore' in 1 doc (< 2)
    assert sorted(d.id2token) == ["carro", "casa", "porta"]
    assert d.token2id == {t: i for i, t in enumerate(d.id2token)}


def test_filter_extremes_keep_tokens_and_keep_n():
    d = Dictionary(DOCS).filter_extremes(no_below=2, no_above=0.5, keep_tokens=["arvore"])
    assert "arvore" in d
    d = Dictionary(DOCS).filter_extremes(no_below=1, no_above=1.0, keep_n=1)
    assert d.id2token == ["rua"]


def test_no_below_as_fraction():
    # 4 docs: 0.5 -> at least 2 documents, same as no_below=2
    by_count = Dictionary(DOCS).filter_extremes(no_below=2, no_above=0.5)
    by_frac = Dictionary(DOCS).filter_extremes(no_below=0.5, no_above=0.5)
    assert by_frac.id2token == by_count.id2token
    # 0.3 of 4 docs = 1.2 -> at least 2 documents (rounded up)
    assert Dictionary(DOCS).filter_extremes(no_below=0.3, no_above=1.0).id2token == \
        Dictionary(DOCS).filter_extremes(no_below=2, no_above=1.0).id2token


def test_no_below_zero_keeps_everything():
    for zero in (0, 0.0):
        d = Dictionary(DOCS).filter_extremes(no_below=zero, no_above=1.0)
        assert len(d) == 6


def test_no_below_fraction_is_not_hurt_by_float_rounding():
    docs = [["x"]] * 7 + [["y"]] * 93          # 'x' is in exactly 7% of 100 docs
    d = Dictionary(docs).filter_extremes(no_below=0.07, no_above=1.0)
    assert "x" in d                             # 0.07 * 100 = 7.000000000000001


def test_no_above_as_count():
    # 'rua' is in 3 docs: no_above=2 removes it, no_above=3 keeps it
    assert "rua" not in Dictionary(DOCS).filter_extremes(no_below=1, no_above=2)
    assert "rua" in Dictionary(DOCS).filter_extremes(no_below=1, no_above=3)
    # an int is a count, so 1 keeps only tokens seen in a single document
    assert sorted(Dictionary(DOCS).filter_extremes(no_below=1, no_above=1).id2token) == ["arvore", "janela"]
    # the float 0.5 of 4 docs and the int 2 are the same bound
    assert Dictionary(DOCS).filter_extremes(no_below=1, no_above=0.5).id2token == \
        Dictionary(DOCS).filter_extremes(no_below=1, no_above=2).id2token


def test_no_above_one_point_zero_keeps_everything():
    assert len(Dictionary(DOCS).filter_extremes(no_below=0, no_above=1.0)) == 6


@pytest.mark.parametrize("name", ["no_below", "no_above"])
@pytest.mark.parametrize("value", [-1, 1.5, -0.1, "5", True])
def test_bounds_invalid(name, value):
    with pytest.raises((ValueError, TypeError)):
        Dictionary(DOCS).filter_extremes(**{name: value})


def test_remove_tokens_and_save_load(tmp_path):
    d = Dictionary(DOCS).remove_tokens(["casa", "naoexiste"])
    assert "casa" not in d and len(d) == 5
    path = tmp_path / "dict.json"
    d.save(str(path))
    loaded = Dictionary.load(str(path))
    assert loaded.id2token == d.id2token and loaded.dfs == d.dfs and loaded.num_docs == d.num_docs


def test_corpus_indexing_and_from_bow():
    d = Dictionary(DOCS)
    corpus = d.to_corpus(DOCS)
    assert len(corpus[1:3]) == 2 and corpus[0].n_docs == 1
    again = Corpus.from_bow(corpus.to_bow(), d)
    assert (again.matrix != corpus.matrix).nnz == 0
    assert list(iter(corpus)) == corpus.to_bow()
    assert np.isclose(corpus.matrix.sum(), 13)
