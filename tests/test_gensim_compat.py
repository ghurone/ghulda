"""Numerical equivalence with gensim. Skipped when gensim is not installed."""

import logging

import numpy as np
import pytest

gensim = pytest.importorskip("gensim")
from gensim.corpora import Dictionary as GDictionary  # noqa: E402
from gensim.models import CoherenceModel, LdaModel  # noqa: E402
from gensim.models.phrases import Phrases as GPhrases  # noqa: E402

from ghulda import LDA, Corpus, Dictionary, Phrases, coherence  # noqa: E402

logging.getLogger("gensim").setLevel(logging.ERROR)


@pytest.fixture(scope="module")
def bow_corpus(lda_data):
    _, _, dictionary, corpus = lda_data
    id2word = {i: t for i, t in enumerate(dictionary.id2token)}
    return corpus.to_bow(), id2word, corpus


@pytest.mark.parametrize("n_topics", [4, 8])
@pytest.mark.parametrize("alpha", ["symmetric", "asymmetric", "auto", 0.3])
def test_lda_matches_gensim(bow_corpus, n_topics, alpha):
    bow, id2word, corpus = bow_corpus
    common = dict(chunksize=250, passes=4, iterations=50, random_state=11)
    g = LdaModel(bow[:1200], num_topics=n_topics, id2word=id2word, alpha=alpha, eval_every=None,
                 dtype=np.float64, **common)
    m = LDA(n_topics, alpha=alpha, verbose=False, **common).fit(corpus[:1200])
    lam = g.state.get_lambda()
    assert np.abs(lam - m.components_).max() / lam.max() < 1e-9
    assert np.allclose(g.alpha, m.alpha_, rtol=1e-9)


def test_partial_fit_matches_gensim_update(bow_corpus):
    bow, id2word, corpus = bow_corpus
    g = LdaModel(bow[:600], num_topics=6, id2word=id2word, alpha="auto", chunksize=200, passes=2,
                 random_state=5, eval_every=None, dtype=np.float64)
    g.update(bow[600:1000], passes=1)  # partial_fit = one pass
    m = LDA(6, alpha="auto", chunksize=200, passes=2, random_state=5, verbose=False).fit(corpus[:600])
    m.partial_fit(corpus[600:1000])
    lam = g.state.get_lambda()
    assert np.abs(lam - m.components_).max() / lam.max() < 1e-9


def test_dictionary_matches_gensim(lda_data):
    _, texts, _, _ = lda_data
    ours = Dictionary(texts)
    theirs = GDictionary(texts)
    assert ours.token2id == theirs.token2id
    ours.filter_extremes(no_below=20, no_above=0.3, keep_n=150)
    theirs.filter_extremes(no_below=20, no_above=0.3, keep_n=150)
    assert ours.token2id == theirs.token2id
    assert [ours.doc2bow(t) for t in texts[:50]] == [theirs.doc2bow(t) for t in texts[:50]]


@pytest.mark.parametrize("scoring,threshold", [("default", 5.0), ("default", 0.5), ("npmi", 0.1)])
def test_phrases_match_gensim(scoring, threshold):
    rng = np.random.RandomState(0)
    vocab = [f"t{i}" for i in range(40)]
    docs = []
    for _ in range(400):
        doc = list(rng.choice(vocab, rng.randint(3, 15)))
        if rng.rand() < 0.4:
            i = rng.randint(len(doc))
            doc[i:i] = ["bank", "of", "england"] if rng.rand() < 0.5 else ["new", "york"]
        docs.append(doc)
    for connectors in (frozenset(), frozenset({"of"})):
        g = GPhrases(docs, min_count=3, threshold=threshold, scoring=scoring, connector_words=connectors)
        p = Phrases(min_count=3, threshold=threshold, scoring=scoring, connector_words=connectors,
                    mode="merge").fit(docs)
        assert [p[d] for d in docs] == [g[d] for d in docs]
        assert p.export_phrases() == pytest.approx(g.export_phrases())


@pytest.mark.parametrize("measure", ["u_mass", "c_v", "c_npmi", "c_uci"])
def test_coherence_matches_gensim_without_repeated_words(measure):
    """Where gensim's window bug cannot happen (no word repeats in a document),
    every measure must give the same number."""
    rng = np.random.RandomState(1)
    vocab = [f"w{i}" for i in range(60)]
    texts = [list(rng.choice(vocab, rng.randint(5, 50), replace=False)) for _ in range(300)]
    gdict = GDictionary(texts)
    dictionary = Dictionary(texts)
    topics = [list(rng.choice(vocab, 8, replace=False)) for _ in range(5)]
    corpus = [gdict.doc2bow(t) for t in texts]
    ws = 10 if measure != "c_v" else 20
    g = CoherenceModel(topics=topics, texts=texts, corpus=corpus, dictionary=gdict,
                       coherence=measure, window_size=ws if measure != "u_mass" else None, processes=1)
    ours = coherence(topics=topics, dictionary=dictionary, texts=texts,
                     corpus=Corpus.from_bow([dictionary.doc2bow(t) for t in texts], dictionary),
                     measure=measure, window_size=ws if measure != "u_mass" else None, per_topic=True)
    assert np.allclose(ours, g.get_coherence_per_topic(), rtol=1e-9, atol=1e-12)
