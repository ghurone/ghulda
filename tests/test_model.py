import numpy as np
import pytest
import scipy.sparse as sp

from ghulda import LDA, Corpus

FAST = dict(passes=5, chunksize=300, random_state=7, verbose=False)


def best_cosines(true_beta, est):
    t = true_beta / np.linalg.norm(true_beta, axis=1, keepdims=True)
    e = est / np.linalg.norm(est, axis=1, keepdims=True)
    return (t @ e.T).max(axis=1)


@pytest.mark.parametrize("params", [
    dict(),
    dict(alpha="auto"),
    dict(alpha="auto", eta="auto"),
    dict(alpha="asymmetric", learn_alpha=True, eta="auto"),
])
def test_recovers_true_topics(lda_data, params):
    beta, _, _, corpus = lda_data
    model = LDA(8, **{**FAST, "passes": 10}, **params).fit(corpus)
    assert best_cosines(beta, model.get_topics()).min() > 0.98


def test_learned_alpha_is_close_to_truth(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, alpha="auto", **{**FAST, "passes": 10}).fit(corpus)
    assert np.all(np.abs(model.alpha_ - 0.2) < 0.06)


def test_symmetric_alpha_learning_stays_symmetric(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, alpha="auto", learn_alpha="symmetric", **FAST).fit(corpus)
    assert np.allclose(model.alpha_, model.alpha_[0])
    assert model.alpha_[0] != pytest.approx(1 / 8)


def test_learned_eta_is_used_by_the_topics(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, eta="auto", **FAST).fit(corpus)
    assert not np.allclose(model.eta_, model.eta_[0])
    lam = model._sstats_t.T + model.eta_[None, :]
    assert np.array_equal(model.components_, lam)


@pytest.mark.parametrize("params", [dict(), dict(alpha="auto", eta="auto")])
def test_results_do_not_depend_on_threads(lda_data, params):
    _, _, _, corpus = lda_data
    a = LDA(8, n_jobs=1, **FAST, **params).fit(corpus)
    b = LDA(8, n_jobs=4, **FAST, **params).fit(corpus)
    assert np.array_equal(a.components_, b.components_)
    assert np.array_equal(a.alpha_, b.alpha_)
    assert np.array_equal(a.eta_, b.eta_)
    assert np.array_equal(a.transform(corpus), b.transform(corpus))


def test_approx_perplexity_decreases_and_tracks_exact(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, **{**FAST, "passes": 8}).fit(corpus)
    perps = [h["perplexity"] for h in model.history_]
    assert perps[-1] < perps[0]
    assert perps[-1] == pytest.approx(model.perplexity(corpus), rel=0.02)


def test_exact_perplexity_in_history_matches_method(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, eval_perplexity="exact", eval_every=2, **FAST).fit(corpus)
    perps = [h["perplexity"] for h in model.history_]
    assert perps[0] is None and perps[1] is not None and perps[-1] is not None
    assert perps[-1] == pytest.approx(model.perplexity(corpus), rel=1e-12)


def test_transform_is_normalised_and_deterministic(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, **FAST).fit(corpus)
    theta = model.transform(corpus)
    assert theta.shape == (len(corpus), 8)
    assert np.allclose(theta.sum(axis=1), 1)
    assert np.array_equal(theta, model.transform(corpus))


def test_partial_fit_once_equals_fit_one_pass(lda_data):
    _, _, _, corpus = lda_data
    a = LDA(8, **{**FAST, "passes": 1}).fit(corpus)
    b = LDA(8, **{**FAST, "passes": 1}).partial_fit(corpus)
    assert np.array_equal(a.components_, b.components_)
    b.partial_fit(corpus[:500])
    assert not np.array_equal(a.components_, b.components_)


def test_partial_fit_rejects_other_vocabulary(lda_data):
    _, _, _, corpus = lda_data
    model = LDA(8, **FAST).fit(corpus)
    with pytest.raises(ValueError):
        model.partial_fit(sp.csr_matrix((3, corpus.n_words + 1)))


def test_save_load_roundtrip(lda_data, tmp_path):
    _, _, _, corpus = lda_data
    model = LDA(8, alpha="auto", eta="auto", **FAST).fit(corpus)
    path = tmp_path / "model.npz"
    model.save(str(path))
    loaded = LDA.load(str(path))
    assert loaded.get_params() == model.get_params()
    assert np.array_equal(loaded.components_, model.components_)
    assert np.array_equal(loaded.transform(corpus), model.transform(corpus))
    assert loaded.top_words(5) == model.top_words(5)
    # training continues exactly as it would have
    model.partial_fit(corpus[:600])
    loaded.partial_fit(corpus[:600])
    assert np.array_equal(loaded.components_, model.components_)


def test_input_formats_are_equivalent(lda_data):
    _, _, dictionary, corpus = lda_data
    a = LDA(8, **FAST).fit(corpus)
    b = LDA(8, **FAST).fit(corpus.matrix, vocab=dictionary)
    c = LDA(8, **FAST).fit(corpus.to_bow())
    assert np.array_equal(a.components_, b.components_)
    assert np.array_equal(a.components_, c.components_)
    assert a.top_words(3) == b.top_words(3)
    assert isinstance(c.top_words(3)[0][0][0], int)


def test_top_words_and_document_topics(lda_data):
    _, texts, _, corpus = lda_data
    model = LDA(8, **FAST).fit(corpus)
    words = model.top_words(5)
    assert len(words) == 8 and all(len(t) == 5 for t in words)
    assert all(isinstance(w, str) for w, _ in words[0])
    assert model.top_words(5, topic=2) == words[2]
    doc_topics = model.get_document_topics(texts[0])
    assert doc_topics and all(p >= 0.01 for _, p in doc_topics)


def test_float32_matches_float64_without_subnormals(lda_data):
    _, _, _, corpus = lda_data
    single = LDA(8, alpha="auto", dtype=np.float32, **FAST).fit(corpus)
    double = LDA(8, alpha="auto", **FAST).fit(corpus)
    exp_beta = single._expelogbeta_t
    # subnormal float32 values slow the arithmetic down many times; they are stored as zero
    assert not np.any((exp_beta > 0) & (exp_beta < np.finfo(np.float32).tiny))
    # float32 rounding accumulates over the passes; 3.0.0 differed by 0.035 here too
    np.testing.assert_allclose(single.get_topics(), double.get_topics(), atol=2e-3)
    np.testing.assert_allclose(single.transform(corpus), double.transform(corpus), atol=0.05)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_blend_kernel_matches_numpy(dtype):
    from ghulda import _kernels as K
    rng = np.random.RandomState(0)
    sstats = rng.gamma(1.0, 1.0, (50, 6)).astype(dtype)
    words = np.array([1, 4, 5, 30, 49])
    local = rng.rand(5, 6).astype(dtype)
    expected = sstats.copy()
    expected *= dtype(0.7)
    expected[words] += dtype(12.5) * local
    K.blend_sstats(sstats, words, local, dtype(0.7), dtype(12.5))
    assert np.array_equal(sstats, expected)


def test_float32_and_hoffman_schedule(lda_data):
    _, _, _, corpus = lda_data
    a = LDA(8, dtype=np.float32, **FAST).fit(corpus)
    assert a.components_.dtype == np.float32
    b = LDA(8, schedule="hoffman", **FAST).fit(corpus)
    c = LDA(8, **FAST).fit(corpus)
    assert not np.allclose(b.components_, c.components_)


@pytest.mark.parametrize("params", [
    dict(alpha="bogus"),
    dict(alpha=np.ones(3)),
    dict(alpha=0.1, learn_alpha="sometimes"),
    dict(alpha="asymmetric", learn_alpha="symmetric"),
    dict(eta="asymmetric"),
    dict(schedule="nope"),
    dict(eval_perplexity="maybe"),
])
def test_invalid_parameters(lda_data, params):
    _, _, _, corpus = lda_data
    with pytest.raises(ValueError):
        LDA(8, **FAST, **params).fit(corpus)


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        LDA(3).transform(sp.csr_matrix((1, 4)))


def test_repr_and_params():
    model = LDA(10, alpha="auto", passes=3)
    assert repr(model) == "LDA(n_topics=10, alpha='auto', passes=3)"
    model.set_params(passes=4)
    assert model.get_params()["passes"] == 4
