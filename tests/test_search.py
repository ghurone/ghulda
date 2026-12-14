import csv
import json
import os

import numpy as np
import pytest

import ghulda.search as search_module
from ghulda import LDA, Dictionary, coherence, grid_search

FIXED = dict(passes=2, chunksize=100)


@pytest.fixture(scope="module")
def docs(lda_data):
    return lda_data[1][:400]


@pytest.fixture
def count_fits(monkeypatch):
    """Count the models trained by grid_search."""
    calls = []

    class CountingLDA(LDA):
        def fit(self, X, y=None, *, vocab=None):
            calls.append(self.get_params()["n_topics"])
            return super().fit(X, vocab=vocab)

    monkeypatch.setattr(search_module, "LDA", CountingLDA)
    return calls


def test_model_matches_the_manual_pipeline(docs):
    result = grid_search(docs, {"n_topics": [3, 5], "no_below": [5, 20]}, seeds=[7],
                         keep_models="all", as_frame=False, verbose=False, **FIXED)
    row = next(r for r in result.runs if r["n_topics"] == 5 and r["no_below"] == 20)

    dictionary = Dictionary(docs)
    dictionary.filter_extremes(no_below=20, no_above=0.5)
    corpus = dictionary.to_corpus(docs)
    manual = LDA(5, random_state=7, verbose=False, **FIXED).fit(corpus)

    assert row["n_words"] == len(dictionary)
    assert np.array_equal(row["model"].components_, manual.components_)
    assert row["model"].dictionary_.id2token == dictionary.id2token
    assert row["c_npmi"] == pytest.approx(coherence(manual, texts=docs))


def test_repeated_vocabularies_are_trained_once(docs, count_fits):
    # with 400 documents, no_below=0.001 means at least 1 document, like no_below=1
    result = grid_search(docs, {"n_topics": [3, 4], "no_below": [1, 0.001, 30]}, seeds=[1, 2],
                         as_frame=False, verbose=False, **FIXED)
    assert len(count_fits) == 2 * 2 * 2          # 2 vocabularies x 2 n_topics x 2 seeds
    rows = {(r["no_below"], r["n_topics"]): r for r in result.summary}
    assert rows[(1, 3)]["vocab_id"] == rows[(0.001, 3)]["vocab_id"] != rows[(30, 3)]["vocab_id"]
    assert rows[(1, 3)]["c_npmi_mean"] == rows[(0.001, 3)]["c_npmi_mean"]
    assert len(result.runs) == 3 * 2 * 2


def test_perplexity_only_with_a_single_vocabulary(docs):
    one = grid_search(docs, {"n_topics": [3, 4]}, as_frame=False, verbose=False, **FIXED)
    assert all(r["perplexity"] > 0 for r in one.runs)
    assert "perplexity_mean" in one.summary[0]
    many = grid_search(docs, {"n_topics": [3], "no_above": [0.3, 0.5]}, as_frame=False,
                       verbose=False, **FIXED)
    assert "perplexity" not in many.runs[0] and "perplexity_mean" not in many.summary[0]


@pytest.mark.parametrize("best_by", ["mean", "max"])
def test_best_combination_and_seed(docs, best_by):
    result = grid_search(docs, {"n_topics": [2, 3, 4]}, seeds=[1, 2, 3], best_by=best_by,
                         as_frame=False, verbose=False, **FIXED)
    column = "c_npmi_mean" if best_by == "mean" else "c_npmi_max"
    top = max(result.summary, key=lambda r: r[column])
    assert result.best_params == {"n_topics": top["n_topics"]}
    assert result.best_score == pytest.approx(top[column])
    assert result.best_seed == top["best_seed"]
    assert result.best_model.n_topics == top["n_topics"]
    assert result.best_model.random_state == top["best_seed"]
    std = [r["c_npmi_std"] for r in result.summary]
    assert all(s >= 0 for s in std)


def test_keep_models_options(docs):
    all_models = grid_search(docs, {"n_topics": [2, 3]}, keep_models="all", as_frame=False,
                             verbose=False, **FIXED)
    assert all(isinstance(r["model"], LDA) for r in all_models.runs)
    none = grid_search(docs, {"n_topics": [2, 3]}, keep_models="none", as_frame=False,
                       verbose=False, **FIXED)
    assert none.best_model is None and "model" not in none.runs[0]
    assert np.isnan(none.summary[0]["c_npmi_std"])       # a single seed


def test_checkpoint_resumes_after_an_interruption(docs, tmp_path, count_fits):
    folder = str(tmp_path / "busca")
    grid = {"n_topics": [2, 3], "no_below": [5, 20]}
    first = grid_search(docs, grid, seeds=[1, 2], checkpoint=folder, as_frame=False,
                        verbose=False, **FIXED)
    assert len(count_fits) == 8
    assert sorted(os.listdir(folder)) == ["best.json", "best_model.npz", "grid.json", "results.csv"]

    # A second call with the same folder trains nothing and returns the same results.
    count_fits.clear()
    again = grid_search(docs, grid, seeds=[1, 2], checkpoint=folder, as_frame=False,
                        verbose=False, **FIXED)
    assert count_fits == []
    assert again.summary == first.summary
    assert np.array_equal(again.best_model.components_, first.best_model.components_)

    # Simulate a crash: lose the last 3 runs and the best model.
    path = os.path.join(folder, "results.csv")
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines[:-3])
    for name in ("best.json", "best_model.npz"):
        os.remove(os.path.join(folder, name))

    count_fits.clear()
    resumed = grid_search(docs, grid, seeds=[1, 2], checkpoint=folder, as_frame=False,
                          verbose=False, **FIXED)
    assert 3 <= len(count_fits) <= 4             # the 3 lost runs, plus the best one if retrained
    assert resumed.summary == first.summary
    assert resumed.best_params == first.best_params and resumed.best_seed == first.best_seed
    assert np.array_equal(resumed.best_model.components_, first.best_model.components_)

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert json.loads(rows[0]["n_topics"]) == 2


def test_checkpoint_rejects_another_search(docs, tmp_path):
    folder = str(tmp_path / "busca")
    grid_search(docs, {"n_topics": [2]}, checkpoint=folder, verbose=False, **FIXED)
    with pytest.raises(ValueError, match="other settings"):
        grid_search(docs, {"n_topics": [3]}, checkpoint=folder, verbose=False, **FIXED)
    with pytest.raises(ValueError, match="other settings"):
        grid_search(docs[:300], {"n_topics": [2]}, checkpoint=folder, verbose=False, **FIXED)


@pytest.mark.parametrize("grid,kwargs,error", [
    ({"n_topics": [2], "random_state": [1, 2]}, {}, ValueError),
    ({"n_topics": [2], "bogus": [1]}, {}, ValueError),
    ({"n_topics": 2}, {}, ValueError),
    ({"n_topics": [2], "passes": [1]}, {"passes": 2}, ValueError),
    ({"no_below": [2]}, {}, ValueError),
    ({"n_topics": [2], "schedule": ["nope"]}, {}, ValueError),
    ({"n_topics": [2], "no_below": [10_000]}, {}, ValueError),
    ({"n_topics": [2]}, {"seeds": []}, ValueError),
    ({"n_topics": [2]}, {"seeds": [1.5]}, TypeError),
    ({"n_topics": [2]}, {"best_by": "median"}, ValueError),
])
def test_invalid_arguments(docs, count_fits, grid, kwargs, error):
    with pytest.raises(error):
        grid_search(docs, grid, verbose=False, **{**FIXED, **kwargs})
    assert count_fits == []                       # nothing trained before failing


def test_iterator_is_rejected(docs):
    with pytest.raises(ValueError, match="iterator"):
        grid_search(iter(docs), {"n_topics": [2]}, verbose=False, **FIXED)


@pytest.fixture(scope="module")
def ready_corpus(docs):
    dictionary = Dictionary(docs)
    dictionary.filter_extremes(no_below=10, no_above=0.4)
    dictionary.remove_tokens(dictionary.id2token[:5])       # something filters cannot express
    return dictionary.to_corpus(docs)


def test_corpus_input_matches_manual_training(docs, ready_corpus):
    result = grid_search(ready_corpus, {"n_topics": [3, 4]}, texts=docs, seeds=[5],
                         keep_models="all", as_frame=False, verbose=False, **FIXED)
    manual = LDA(4, random_state=5, verbose=False, **FIXED).fit(ready_corpus)
    row = next(r for r in result.runs if r["n_topics"] == 4)
    assert np.array_equal(row["model"].components_, manual.components_)
    assert row["n_words"] == ready_corpus.n_words
    assert row["c_npmi"] == pytest.approx(coherence(manual, texts=docs))
    assert row["perplexity"] == pytest.approx(manual.perplexity(ready_corpus))
    assert "no_below" not in row


def test_corpus_input_with_u_mass_needs_no_texts(ready_corpus):
    result = grid_search(ready_corpus, {"n_topics": [2, 3]}, coherence="u_mass", as_frame=False,
                         verbose=False, **FIXED)
    assert len(result.runs) == 2


@pytest.mark.parametrize("grid,kwargs", [
    ({"n_topics": [2], "no_below": [2, 5]}, {}),
    ({"n_topics": [2]}, {"no_above": 0.3}),
    ({"n_topics": [2]}, {"keep_tokens": ["w1"]}),
    ({"n_topics": [2]}, {"texts": None}),          # c_v without texts
])
def test_corpus_input_rejects_vocabulary_settings(ready_corpus, count_fits, grid, kwargs):
    with pytest.raises(ValueError):
        grid_search(ready_corpus, grid, verbose=False, **{**FIXED, **kwargs})
    assert count_fits == []


def test_checkpoint_detects_another_corpus(docs, ready_corpus, tmp_path):
    folder = str(tmp_path / "busca")
    grid_search(ready_corpus, {"n_topics": [2]}, texts=docs, checkpoint=folder, verbose=False, **FIXED)
    with pytest.raises(ValueError, match="other settings"):
        grid_search(ready_corpus[:300], {"n_topics": [2]}, texts=docs, checkpoint=folder,
                    verbose=False, **FIXED)


def test_several_measures_and_selection(docs):
    result = grid_search(docs, {"n_topics": [2, 3, 4]}, seeds=[1, 2], coherence=["c_npmi", "c_uci", "u_mass"],
                         keep_models="none", as_frame=False, verbose=False, **FIXED)
    row = result.runs[0]
    assert {"c_npmi", "c_uci", "u_mass", "diversity"} <= row.keys()
    assert {"c_uci_mean", "c_uci_std", "c_uci_max", "diversity_mean"} <= result.summary[0].keys()
    assert result.measures == ["c_npmi", "c_uci", "u_mass"]

    for measure in ("c_npmi", "c_uci", "u_mass", "diversity"):
        for best_by in ("mean", "max"):
            choice = result.select(measure, best_by)
            column = f"{measure}_{best_by}" if measure != "diversity" else "diversity_mean"
            if measure != "diversity" or best_by == "mean":
                assert choice["score"] == pytest.approx(max(r[column] for r in result.summary))
            seeds = {r["seed"]: r[measure] for r in result.runs if r["n_topics"] == choice["params"]["n_topics"]}
            assert choice["seed"] == max(seeds, key=seeds.get)

    # the model of a choice is retrained exactly
    choice = result.select("c_uci")
    model = result.best_model_for("c_uci")
    manual = LDA(choice["params"]["n_topics"], random_state=choice["seed"], verbose=False, **FIXED)
    dictionary = Dictionary(docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    manual.fit(dictionary.to_corpus(docs))
    assert np.array_equal(model.components_, manual.components_)
    with pytest.raises(ValueError):
        result.select("c_v")


def test_best_model_for_reuses_models_in_memory(docs, count_fits):
    result = grid_search(docs, {"n_topics": [2, 3]}, seeds=[1, 2], keep_models="all", as_frame=False,
                         verbose=False, **FIXED)
    count_fits.clear()
    assert result.best_model_for() is result.best_model
    result.best_model_for("diversity")
    assert count_fits == []
    model = result.train({"n_topics": 3}, 2)
    assert len(count_fits) == 1
    kept = next(r["model"] for r in result.runs if r["n_topics"] == 3 and r["seed"] == 2)
    assert np.array_equal(model.components_, kept.components_)


def test_train_rejects_unknown_parameters(docs):
    result = grid_search(docs, {"n_topics": [2]}, keep_models="none", as_frame=False, verbose=False, **FIXED)
    with pytest.raises(ValueError, match="not in the grid"):
        result.train({"n_topics": 2, "alpha": "auto"}, 0)


@pytest.mark.parametrize("measures", [[], ["c_npmi", "c_npmi"], ["c_xyz"]])
def test_invalid_measures(docs, measures):
    with pytest.raises(ValueError):
        grid_search(docs, {"n_topics": [2]}, coherence=measures, verbose=False, **FIXED)
