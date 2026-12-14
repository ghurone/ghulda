import numpy as np
import pytest

from ghulda import LDA, coherence
from ghulda import _kernels as K


def count_windows(texts, vocab, window):
    rel = {w: i for i, w in enumerate(vocab)}
    tokens = np.array([rel.get(t, -1) for doc in texts for t in doc], dtype=np.int64)
    ptr = np.cumsum([0] + [len(d) for d in texts]).astype(np.int64)
    occ = np.zeros((1, len(vocab)), dtype=np.int64)
    co = np.zeros((1, len(vocab), len(vocab)), dtype=np.int64)
    n = K.window_counts(tokens, ptr, window, len(vocab), 1, occ, co).sum()
    return n, occ[0], co[0] + co[0].T


def brute_force(texts, vocab, window):
    occ = np.zeros(len(vocab), dtype=int)
    co = np.zeros((len(vocab), len(vocab)), dtype=int)
    n = 0
    for doc in texts:
        wins = [doc] if len(doc) <= window else [doc[i:i + window] for i in range(len(doc) - window + 1)]
        for win in wins:
            n += 1
            present = sorted({vocab.index(t) for t in win if t in vocab})
            for a in present:
                occ[a] += 1
                for b in present:
                    if a != b:
                        co[a, b] += 1
    return n, occ, co


def test_repeated_word_inside_window_is_counted():
    # gensim counts 'a' in 1 window and (a, c) in 0; both are wrong
    n, occ, co = count_windows([["a", "b", "a", "c"]], ["a", "b", "c"], 3)
    assert n == 2
    assert occ.tolist() == [2, 2, 1]
    assert co[0, 2] == 1


def test_window_counts_match_brute_force():
    rng = np.random.RandomState(3)
    vocab = list("abcdefg")
    texts = [[rng.choice(list("abcdefghij")) for _ in range(rng.randint(0, 30))] for _ in range(60)]
    for window in (1, 3, 10, 40):
        n, occ, co = count_windows(texts, vocab, window)
        bn, bocc, bco = brute_force(texts, vocab, window)
        assert n == bn
        assert occ.tolist() == bocc.tolist()
        assert co.tolist() == bco.tolist()


@pytest.mark.parametrize("measure", ["c_v", "c_npmi", "c_uci", "c_p", "u_mass"])
def test_measures_run_and_good_topics_score_higher(lda_data, measure):
    beta, texts, dictionary, corpus = lda_data
    model = LDA(8, passes=8, chunksize=300, random_state=1, verbose=False).fit(corpus)
    per_topic = coherence(model, measure=measure, texts=texts, corpus=corpus, topn=10, per_topic=True)
    assert per_topic.shape == (8,) and np.all(np.isfinite(per_topic))
    rng = np.random.RandomState(0)
    seen = sorted({t for text in texts for t in text})
    random_topics = [list(rng.choice(seen, 10, replace=False)) for _ in range(8)]
    rand = coherence(topics=random_topics, dictionary=dictionary, measure=measure, texts=texts, corpus=corpus)
    assert per_topic.mean() > rand
    assert model.coherence(measure, texts=texts, corpus=corpus, topn=10) == pytest.approx(per_topic.mean())


def test_results_do_not_depend_on_threads(lda_data):
    _, texts, _, corpus = lda_data
    model = LDA(8, passes=3, chunksize=300, random_state=1, verbose=False).fit(corpus)
    one = coherence(model, texts=texts, n_jobs=1, per_topic=True)
    many = coherence(model, texts=texts, n_jobs=8, per_topic=True)
    assert np.array_equal(one, many)


def test_words_absent_from_texts_warn(lda_data):
    _, texts, dictionary, _ = lda_data
    absent = [t for t in dictionary.id2token if not any(t in doc for doc in texts[:20])][:2]
    with pytest.warns(RuntimeWarning, match="never appear"):
        coherence(topics=[absent + ["w1"]], dictionary=dictionary, texts=texts[:20], measure="c_npmi")


def test_missing_inputs_raise(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, passes=1, chunksize=300, random_state=1, verbose=False).fit(corpus)
    with pytest.raises(ValueError):
        coherence(model, measure="c_v")
    with pytest.raises(ValueError):
        coherence(model, measure="c_xyz")


def test_fitelson_matches_its_definition():
    from ghulda.coherence import _fitelson
    # p(a)=0.3, p(b)=0.4, p(a,b)=0.2: p(a|b)=0.5, p(a|not b)=0.1/0.6
    assert _fitelson(0.3, 0.4, 0.2) == pytest.approx((0.5 - 1 / 6) / (0.5 + 1 / 6))
    assert _fitelson(0.0, 0.4, 0.0) == 0.0                   # both conditionals are 0
    assert _fitelson(0.3, 0.0, 0.0) == pytest.approx(-1.0)   # condition never seen
    assert -1 <= _fitelson(0.9, 0.1, 0.01) <= 1


def test_c_p_by_brute_force():
    texts = [["a", "b", "x", "c"], ["a", "c"], ["b", "y"], ["a", "b"], ["c", "z", "a"]]
    from ghulda import Dictionary
    from ghulda.coherence import _fitelson
    d = Dictionary(texts)
    # every document is shorter than the window, so a window is a document
    n = len(texts)
    p = {w: sum(w in t for t in texts) / n for w in "abc"}
    pj = lambda u, v: sum(u in t and v in t for t in texts) / n  # noqa: E731
    expected = np.mean([_fitelson(p["b"], p["a"], pj("b", "a")),
                        _fitelson(p["c"], p["a"], pj("c", "a")),
                        _fitelson(p["c"], p["b"], pj("c", "b"))])
    got = coherence(topics=[["a", "b", "c"]], dictionary=d, texts=texts, measure="c_p")
    assert got == pytest.approx(expected)


def test_topic_diversity(lda_data):
    from ghulda import topic_diversity
    assert topic_diversity(topics=[["a", "b"], ["a", "c"]], topn=2) == 0.75
    assert topic_diversity(topics=[["a", "b"], ["a", "b"]], topn=2) == 0.5
    _, _, _, corpus = lda_data
    model = LDA(8, passes=3, chunksize=300, random_state=1, verbose=False).fit(corpus)
    value = model.topic_diversity(topn=10)
    assert 1 / 8 <= value <= 1
    assert value == topic_diversity(model, topn=10)
    with pytest.raises(ValueError):
        topic_diversity()
