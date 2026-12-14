"""Grid search over vocabulary filters and model settings."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from .coherence import MEASURES
from .coherence import coherence as _coherence
from .dictionary import Corpus, Dictionary
from .diversity import topic_diversity
from .model import LDA

__all__ = ["grid_search", "GridSearchResult"]

_VOCAB_KEYS = ("no_below", "no_above", "keep_n")
_VOCAB_DEFAULTS = {"no_below": 5, "no_above": 0.5, "keep_n": 100_000}
_MODEL_KEYS = tuple(k for k in LDA._param_names if k != "random_state")


class GridSearchResult:
    """Results of ``grid_search``.

    The best combination by the first coherence measure is ready in
    ``best_params``, ``best_seed``, ``best_score`` and ``best_model``. To
    choose by another measure or criterion, use ``select`` and
    ``best_model_for``; any model of the grid can be rebuilt with ``train``.

    Attributes
    ----------
    runs : pandas.DataFrame or list of dict
        One row per trained model (one combination and one seed): the
        parameters, ``seed``, ``vocab_id``, ``n_words``, one column per
        coherence measure, ``diversity``, ``perplexity`` (when computed),
        ``seconds`` and ``model`` (when ``keep_models='all'``).
        Combinations that produced the same vocabulary share a ``vocab_id``
        and their results.
    summary : pandas.DataFrame or list of dict
        One row per combination of parameters, with ``vocab_id``,
        ``n_words``, ``n_seeds``, and, for each measure ``m``, ``m_mean``,
        ``m_std`` (sample standard deviation over seeds, ``nan`` with one
        seed) and ``m_max``; then ``diversity_mean``, ``best_seed`` (by the
        first measure) and, when computed, ``perplexity_mean``.
    measures : list of str
        Coherence measures computed. The first one chose ``best_params``.
    best_by : {'mean', 'max'}
        Criterion used to choose ``best_params``.
    best_params : dict
        Parameters of the best combination, vocabulary filters included.
    best_seed : int
        Seed of the best model within that combination.
    best_score : float
        Score of the best combination: its mean over seeds with
        ``best_by='mean'``, or its best seed with ``best_by='max'``.
    best_model : LDA or None
        The best model. ``None`` with ``keep_models='none'``.
    """

    def __init__(self, runs: Any, summary: Any, measures: list[str], best_by: str, best: dict,
                 best_model: LDA | None, records: list[dict], kept_models: dict[str, LDA],
                 trainer: Callable[[dict, int], LDA]) -> None:
        self.runs = runs
        self.summary = summary
        self.measures = measures
        self.best_by = best_by
        self.best_params = best["params"]
        self.best_seed = best["seed"]
        self.best_score = best["score"]
        self.best_model = best_model
        self._records = records
        self._kept_models = kept_models
        self._trainer = trainer

    def select(self, measure: str | None = None, best_by: str | None = None) -> dict:
        """Choose the best combination by a measure and a criterion.

        Parameters
        ----------
        measure : str, optional
            One of ``measures``, or ``'diversity'``. Defaults to the first
            measure.
        best_by : {'mean', 'max'}, optional
            ``'mean'``: highest mean over seeds; ``'max'``: highest single
            model. Defaults to the criterion of the search.

        Returns
        -------
        choice : dict
            ``params`` (the combination), ``seed`` (its seed with the highest
            value of ``measure``), ``score``, ``measure`` and ``best_by``.

        Raises
        ------
        ValueError
            If ``measure`` was not computed or ``best_by`` is unknown.

        Examples
        --------
        >>> result.select("c_uci")
        >>> result.select("c_npmi", best_by="max")
        """
        measure = measure or self.measures[0]
        best_by = best_by or self.best_by
        if measure not in [*self.measures, "diversity"]:
            raise ValueError(f"measure must be one of {[*self.measures, 'diversity']}, got {measure!r}")
        if best_by not in ("mean", "max"):
            raise ValueError("best_by must be 'mean' or 'max'")
        best = None
        for record in self._records:
            values = {seed: scores[measure] for seed, scores in record["scores"].items()}
            score = _aggregate(list(values.values()), best_by)
            if best is None or score > best["score"]:
                best = {"params": record["params"], "seed": max(values, key=values.get), "score": score,
                        "measure": measure, "best_by": best_by}
        return best

    def best_model_for(self, measure: str | None = None, best_by: str | None = None) -> LDA:
        """Return the best model by a measure and a criterion.

        The model comes from memory when it is ``best_model`` or was kept
        with ``keep_models='all'``; otherwise it is retrained from its seed,
        which gives exactly the model trained during the search.

        Parameters
        ----------
        measure : str, optional
            As in ``select``.
        best_by : {'mean', 'max'}, optional
            As in ``select``.

        Returns
        -------
        model : LDA
            The chosen model.

        Examples
        --------
        >>> by_npmi = result.best_model_for("c_npmi")
        >>> by_uci = result.best_model_for("c_uci")
        """
        choice = self.select(measure, best_by)
        if (self.best_model is not None and choice["params"] == self.best_params
                and choice["seed"] == self.best_seed):
            return self.best_model
        kept = self._kept_models.get(_run_key(choice["params"], {}, choice["seed"]))
        return kept if kept is not None else self.train(choice["params"], choice["seed"])

    def train(self, params: dict, seed: int) -> LDA:
        """Train the model of one row of the grid again.

        Parameters
        ----------
        params : dict
            The parameters of a combination, as in a row of ``summary`` or in
            ``select(...)["params"]``.
        seed : int
            The seed.

        Returns
        -------
        model : LDA
            The same model as the one trained during the search.
        """
        return self._trainer(params, seed)

    def __repr__(self) -> str:
        return (f"GridSearchResult(n_runs={len(self.runs)}, best_params={self.best_params}, "
                f"best_seed={self.best_seed}, best_score={self.best_score:.4f}, "
                f"measure={self.measures[0]!r}, best_by={self.best_by!r})")


def grid_search(data: Sequence[Sequence[str]] | Corpus,
                param_grid: dict,
                *,
                texts: Sequence[Sequence[str]] | None = None,
                seeds: Sequence[int] = (0,),
                coherence: str | Sequence[str] = "c_npmi",
                topn: int = 20,
                window_size: int | None = None,
                diversity_topn: int = 25,
                best_by: str = "mean",
                keep_models: str = "best",
                checkpoint: str | None = None,
                keep_tokens: Sequence[str] | None = None,
                as_frame: bool | None = None,
                verbose: bool = True,
                **fixed) -> GridSearchResult:
    """Train a model for every combination of settings and score each one.

    ``data`` can be tokenised documents or a ready ``Corpus``.

    With tokenised documents, the grid can mix the filters of
    ``Dictionary.filter_extremes`` (``no_below``, ``no_above``, ``keep_n``)
    with any parameter of ``LDA``. The full dictionary and word-count matrix
    are built once; each combination of filters only selects columns of that
    matrix, and combinations that keep exactly the same words are trained
    once and share their results.

    With a ``Corpus``, the vocabulary is the corpus's own and the grid varies
    only ``LDA`` parameters. Use it when you built the dictionary yourself,
    for example after ``remove_tokens``.

    Every combination is trained once per seed and scored by one or more
    coherence measures and by topic diversity. Models are trained one after
    another; each one uses the threads set by ``n_jobs`` (all cores by
    default).

    Parameters
    ----------
    data : list of list of str or Corpus
        Tokenised documents (after ``Phrases`` if you use it), or a corpus
        built with ``Dictionary.to_corpus``. Documents must be a list, since
        they are read more than once.
    param_grid : dict of str to list
        Values to try for each parameter. Keys can be any parameter of
        ``LDA`` except ``random_state`` (use ``seeds``), and, when ``data``
        is a list of documents, ``'no_below'``, ``'no_above'`` and
        ``'keep_n'``. ``'n_topics'`` must be here or in ``**fixed``.
    texts : list of list of str, optional
        Tokenised documents used by the coherence. Defaults to ``data`` when
        ``data`` is a list of documents. With a ``Corpus``, required by every
        measure except ``'u_mass'``; pass the documents the corpus was built
        from.
    seeds : list of int, default=(0,)
        Seeds to train every combination with. Use several to see how stable
        each combination is.
    coherence : str or list of str, default='c_npmi'
        Coherence measure, or several (see ``ghulda.coherence``). Each one
        becomes a column. The first chooses ``best_params``; the others can
        be used afterwards with ``select`` and ``best_model_for``.
    topn : int, default=20
        Number of top words per topic used by the coherence.
    window_size : int, optional
        Sliding-window size of the coherence. Defaults to each measure's
        usual value.
    diversity_topn : int, default=25
        Number of top words per topic used by ``topic_diversity``.
    best_by : {'mean', 'max'}, default='mean'
        How the best combination is chosen.

        - ``'mean'``: highest mean over the seeds. Favours combinations that
          are good with every seed.
        - ``'max'``: highest value of a single model.

        In both cases, the best model is the seed with the highest value
        within the best combination.
    keep_models : {'best', 'all', 'none'}, default='best'
        Which models to keep in memory.

        - ``'best'``: only the best one, in ``result.best_model``.
        - ``'all'``: also every model trained in this call, in the
          ``model`` column of ``result.runs``. Uses a lot of memory with
          large vocabularies.
        - ``'none'``: no models, only the scores.

        Models that are not kept can still be rebuilt exactly with
        ``result.train`` or ``result.best_model_for``.
    checkpoint : str, optional
        Folder where results are saved as the search advances. It holds
        ``results.csv`` (one row per trained model, written as soon as the
        model finishes), ``best_model.npz`` (the best model so far) and
        ``grid.json`` (the settings of the search). If the search stops,
        calling ``grid_search`` again with the same folder and the same
        settings skips the models already trained. A folder created with
        different settings or data raises ``ValueError``.
    keep_tokens : list of str, optional
        Tokens that every vocabulary keeps, whatever their frequency. Passed
        to ``filter_extremes``. Not available with a ``Corpus``.
    as_frame : bool or None, default=None
        ``True`` returns ``runs`` and ``summary`` as pandas DataFrames,
        ``False`` as lists of dicts, ``None`` as DataFrames if pandas is
        installed.
    verbose : bool, default=True
        Show a progress bar over the models.
    **fixed
        Values used in every model: parameters of ``LDA`` (for example
        ``passes=20``) or vocabulary filters that do not vary. With a list of
        documents, vocabulary filters not given anywhere take the defaults of
        ``filter_extremes`` (``no_below=5``, ``no_above=0.5``,
        ``keep_n=100000``).

    Returns
    -------
    result : GridSearchResult
        Tables of all runs and of each combination, and the best model.

    Raises
    ------
    ValueError
        If a parameter or measure is unknown, a parameter appears both in
        ``param_grid`` and in ``**fixed``, ``n_topics`` is missing, ``seeds``
        is empty, a vocabulary filter is used with a ``Corpus``, ``texts`` is
        missing when needed, or the checkpoint folder belongs to another
        search.
    TypeError
        If a seed is not an int.

    See Also
    --------
    Dictionary.filter_extremes : The vocabulary filters.
    ghulda.coherence : The coherence measures.
    ghulda.topic_diversity : The diversity column.

    Notes
    -----
    Perplexity is computed only when every combination uses the same
    vocabulary. Perplexities over different vocabularies are not
    comparable: a smaller vocabulary makes each word easier to predict and
    lowers the perplexity even if the topics are no better.

    Coherence is comparable across vocabularies, since it is always computed
    on the same texts. Removing frequent words tends to raise it, though, so
    part of a gain from a lower ``no_above`` comes from the measure itself.
    Read the topics of the best candidates before deciding.

    The search is deterministic: the same data, grid and seeds give the same
    results, whatever the number of threads. Any model of the grid can
    therefore be retrained exactly from its parameters and seed, which is
    how ``best_model_for`` and resumed searches get their models.

    Examples
    --------
    With the tokenised texts of the tutorial:

    >>> from ghulda import grid_search
    >>> result = grid_search(
    ...     docs,
    ...     param_grid={"n_topics": [3, 4, 5], "no_below": [2, 3], "no_above": [0.3, 0.5]},
    ...     seeds=[1, 2, 3, 4],
    ...     coherence=["c_npmi", "c_uci", "c_v"], topn=10,
    ...     passes=100, chunksize=20, alpha="auto", eta="auto",
    ...     checkpoint="news_search",
    ... )
    >>> result
    GridSearchResult(n_runs=48, best_params={'no_below': 2, 'no_above': 0.3, 'n_topics': 4}, best_seed=1, best_score=0.0417, measure='c_npmi', best_by='mean')
    >>> cols = ["n_topics", "no_below", "no_above", "vocab_id", "n_words",
    ...         "c_npmi_mean", "c_npmi_std", "diversity_mean"]
    >>> result.summary.sort_values("c_npmi_mean", ascending=False)[cols].head(3).round(3)
       n_topics  no_below  no_above  vocab_id  n_words  c_npmi_mean  c_npmi_std  diversity_mean
    1         4         2       0.3         0      265        0.042       0.026           0.898
    4         4         2       0.5         0      265        0.042       0.026           0.898
    2         5         2       0.3         0      265       -0.047       0.050           0.932

    No word appears in more than 30% of these texts, so ``no_above=0.3``
    and ``0.5`` give the same vocabulary (same ``vocab_id``) and were trained
    once: 24 models for 48 rows.

    The best by another measure, and its model:

    >>> result.select("c_uci")["params"]
    {'no_below': 2, 'no_above': 0.3, 'n_topics': 4}
    >>> model = result.best_model_for("c_uci")

    With a corpus you built yourself, only ``LDA`` settings vary:

    >>> result = grid_search(corpus, {"n_topics": [2, 3, 4, 5, 6, 8]}, texts=docs,
    ...                      seeds=[2], topn=10, passes=100, chunksize=20,
    ...                      alpha="auto", eta="auto")
    >>> result.summary[["n_topics", "c_npmi_mean", "perplexity_mean"]].round(3)
       n_topics  c_npmi_mean  perplexity_mean
    0         2       -0.239          221.968
    1         3       -0.130          213.073
    2         4        0.055          198.200
    3         5       -0.013          285.529
    4         6       -0.145          342.138
    5         8       -0.077          349.588
    """
    grid = _check_grid(param_grid, fixed)
    seeds = _check_seeds(seeds)
    measures = _check_measures(coherence)
    if best_by not in ("mean", "max"):
        raise ValueError("best_by must be 'mean' or 'max'")
    if keep_models not in ("best", "all", "none"):
        raise ValueError("keep_models must be 'best', 'all' or 'none'")
    if diversity_topn < 1:
        raise ValueError("diversity_topn must be positive")
    primary = measures[0]

    model_grid = {k: v for k, v in grid.items() if k not in _VOCAB_KEYS}
    fixed_model = {k: v for k, v in fixed.items() if k not in _VOCAB_KEYS}
    fixed_model.setdefault("verbose", False)
    model_keys = list(model_grid)

    if isinstance(data, Corpus):
        # A ready corpus: one fixed vocabulary, used as it is.
        if any(k in grid or k in fixed for k in _VOCAB_KEYS) or keep_tokens is not None:
            raise ValueError("vocabulary filters need tokenised documents; with a Corpus the "
                             "vocabulary is fixed (filter the Dictionary before building it)")
        needs_texts = [m for m in measures if m != "u_mass"]
        if needs_texts and texts is None:
            raise ValueError(f"with a Corpus, coherence={needs_texts} needs texts=...")
        fixed_corpus = data
        shown_vocab_keys: list[str] = []
        vocab_grid = {}
        vocab_combos, vocab_ids, kept_ids = [{}], [0], [({}, list(range(data.n_words)))]
        data_spec = {"n_docs": data.n_docs, "n_tokens": data.num_tokens,
                     "fingerprint": _corpus_fingerprint(data)}
    else:
        if not hasattr(data, "__len__") or iter(data) is data:
            raise ValueError("data must be a Corpus or a list of token lists, not an iterator "
                             "(it is read more than once)")
        data = list(data)
        texts = data if texts is None else texts
        fixed_corpus = None
        shown_vocab_keys = [k for k in _VOCAB_KEYS if k in grid]
        vocab_grid = {k: grid.get(k, [fixed.get(k, _VOCAB_DEFAULTS[k])]) for k in _VOCAB_KEYS}

        # The full vocabulary and matrix, built once.
        full_dict = Dictionary(data)
        full_matrix = full_dict.to_corpus(data).matrix

        # Every vocabulary combination, mapped to the first one with the same words.
        vocab_combos = [dict(zip(_VOCAB_KEYS, values)) for values in itertools.product(*vocab_grid.values())]
        vocab_ids, canonical, kept_ids = [], {}, []
        for combo in vocab_combos:
            ids = full_dict._extreme_ids(combo["no_below"], combo["no_above"], combo["keep_n"], keep_tokens)
            key = hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes(), usedforsecurity=False).hexdigest()
            if key not in canonical:
                canonical[key] = len(kept_ids)
                kept_ids.append((combo, ids))
            vocab_ids.append(canonical[key])
        for combo, ids in kept_ids:
            if not ids:
                raise ValueError(f"the filters {combo} remove every word of the vocabulary")
        data_spec = {"n_docs": full_dict.num_docs, "n_tokens": full_dict.num_pos,
                     "fingerprint": _fingerprint(full_dict)}

    def make_corpus(ids):
        """Return the corpus of a vocabulary: the given Corpus, or the columns ``ids``."""
        return fixed_corpus if fixed_corpus is not None else _vocab_corpus(full_dict, full_matrix, ids)

    def trainer(params: dict, seed: int) -> LDA:
        """Train the model of a combination of the grid with a seed."""
        unknown = set(params) - set(shown_vocab_keys) - set(model_keys)
        if unknown:
            raise ValueError(f"parameters not in the grid: {sorted(unknown)}")
        if fixed_corpus is not None:
            corpus = fixed_corpus
        else:
            combo = {k: params.get(k, vocab_grid[k][0]) for k in _VOCAB_KEYS}
            ids = full_dict._extreme_ids(combo["no_below"], combo["no_above"], combo["keep_n"], keep_tokens)
            corpus = _vocab_corpus(full_dict, full_matrix, ids)
        model_params = {k: params[k] for k in model_keys}
        return LDA(**model_params, **fixed_model, random_state=seed).fit(corpus)

    with_perplexity = len(kept_ids) == 1

    model_combos = [dict(zip(model_keys, values)) for values in itertools.product(*model_grid.values())]
    for model_params in model_combos:          # fail now, not hours into the search
        LDA(**model_params, **fixed_model)._check_params()

    spec = {
        "param_grid": _jsonable(grid), "fixed": _jsonable(fixed), "keep_tokens": _jsonable(keep_tokens),
        "seeds": seeds, "coherence": measures, "topn": topn, "window_size": window_size,
        "diversity_topn": diversity_topn, "data": data_spec,
    }
    run_columns = ["seed", "n_words", *measures, "diversity", "perplexity", "seconds"]
    store = _Checkpoint(checkpoint, spec, shown_vocab_keys + model_keys, run_columns) if checkpoint else None
    done = store.load_runs() if store else {}
    # The best combination is recomputed from all runs, old and new, so it is
    # the same whether the search ran in one session or several.
    best = None
    best_model = None
    kept_models: dict[str, LDA] = {}

    n_runs = len(kept_ids) * len(model_combos) * len(seeds)
    bar = tqdm(total=n_runs, desc="Grid", disable=not verbose)
    bar.update(sum(1 for _ in done))
    try:
        for vocab_combo, ids in kept_ids:
            vocab_params = {k: vocab_combo[k] for k in shown_vocab_keys}
            needs_training = any(_run_key(vocab_params, mc, s) not in done
                                 for mc in model_combos for s in seeds)
            corpus = make_corpus(ids) if needs_training else None
            for model_params in model_combos:
                trained = {}
                for seed in seeds:
                    key = _run_key(vocab_params, model_params, seed)
                    if key in done:
                        continue
                    t0 = time.perf_counter()
                    model = LDA(**model_params, **fixed_model, random_state=seed).fit(corpus)
                    row = {**vocab_params, **model_params, "seed": seed, "n_words": len(ids)}
                    for m in measures:
                        row[m] = _coherence(model, measure=m, texts=texts, corpus=corpus, topn=topn,
                                            window_size=window_size, n_jobs=model.n_jobs)
                    row["diversity"] = topic_diversity(model, topn=diversity_topn)
                    row["perplexity"] = model.perplexity(corpus) if with_perplexity else None
                    row["seconds"] = time.perf_counter() - t0
                    done[key] = row
                    trained[seed] = model
                    if keep_models == "all":
                        kept_models[key] = model
                    if store:
                        store.append_run(row)
                    bar.update(1)

                scores = {s: done[_run_key(vocab_params, model_params, s)][primary] for s in seeds}
                config_score = _aggregate(list(scores.values()), best_by)
                if best is None or config_score > best["score"]:
                    best_seed = max(seeds, key=lambda s: scores[s])
                    best = {"params": {**vocab_params, **model_params}, "seed": best_seed,
                            "score": config_score}
                    # Keep the model if it was trained now; a model from an
                    # earlier session is dealt with once the search ends.
                    best_model = trained.get(best_seed)
                    if store and best_model is not None:
                        store.save_best(best, best_model)
    finally:
        bar.close()

    if best_model is None and (keep_models != "none" or store):
        if store and store.best_matches(best):
            best_model = store.load_best_model()
        else:
            # Trained in an earlier session and not saved: the seed makes the
            # retrained model identical to the original.
            best_model = trainer(best["params"], best["seed"])
            if store:
                store.save_best(best, best_model)
    if keep_models == "none":
        best_model = None

    runs, summary, records = _tables(done, vocab_combos, vocab_ids, kept_ids, shown_vocab_keys,
                                     model_combos, seeds, measures, with_perplexity, kept_models)
    if as_frame is None:
        try:
            import pandas  # noqa: F401
            as_frame = True
        except ImportError:
            as_frame = False
    if as_frame:
        import pandas as pd
        runs, summary = pd.DataFrame(runs), pd.DataFrame(summary)
    return GridSearchResult(runs, summary, measures, best_by, best, best_model, records, kept_models, trainer)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_grid(param_grid: dict, fixed: dict) -> dict:
    """Validate ``param_grid`` and ``fixed``, and return the grid with list values."""
    allowed = set(_MODEL_KEYS) | set(_VOCAB_KEYS)
    grid = {}
    for name, values in param_grid.items():
        if name == "random_state":
            raise ValueError("vary the seed with seeds=[...], not with random_state")
        if name not in allowed:
            raise ValueError(f"unknown parameter in param_grid: {name!r}")
        if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
            raise ValueError(f"param_grid[{name!r}] must be a list of values; "
                             f"pass a single value as {name}=... instead")
        values = list(values)
        if not values:
            raise ValueError(f"param_grid[{name!r}] is empty")
        grid[name] = values
    for name in fixed:
        if name == "random_state":
            raise ValueError("set the seeds with seeds=[...], not with random_state")
        if name not in allowed:
            raise ValueError(f"unknown parameter: {name!r}")
        if name in grid:
            raise ValueError(f"{name!r} is both in param_grid and fixed")
    if "n_topics" not in grid and "n_topics" not in fixed:
        raise ValueError("n_topics must be given, in param_grid or as n_topics=...")
    return grid


def _check_seeds(seeds) -> list[int]:
    """Validate the seeds and return them as a list of ints."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must not be empty")
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, Integral):
            raise TypeError(f"seeds must be ints, got {s!r}")
    return [int(s) for s in seeds]


def _check_measures(coherence) -> list[str]:
    """Validate the coherence measures and return them as a list."""
    measures = [coherence] if isinstance(coherence, str) else list(coherence)
    if not measures:
        raise ValueError("coherence must name at least one measure")
    for m in measures:
        if m not in MEASURES:
            raise ValueError(f"coherence measures must be in {sorted(MEASURES)}, got {m!r}")
    if len(set(measures)) != len(measures):
        raise ValueError("coherence measures must not repeat")
    return measures


def _aggregate(scores: list[float], best_by: str) -> float:
    """Score of a combination from the values of its seeds."""
    return float(np.mean(scores)) if best_by == "mean" else float(np.max(scores))


def _vocab_corpus(full_dict: Dictionary, full_matrix, ids: list[int]) -> Corpus:
    """Return the corpus restricted to the words ``ids``, with its own dictionary."""
    return Corpus(full_matrix[:, ids], full_dict._subset(ids))


def _jsonable(value):
    """Convert numpy values and arrays into plain JSON types."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, type) or isinstance(value, np.dtype):
        return np.dtype(value).name
    return value


def _run_key(vocab_params: dict, model_params: dict, seed: int) -> str:
    """Identify one trained model in a way that survives a round trip through CSV."""
    return json.dumps(_jsonable({**vocab_params, **model_params, "seed": seed}), sort_keys=True)


def _fingerprint(dictionary: Dictionary) -> str:
    """Hash of the full vocabulary and its document frequencies."""
    h = hashlib.sha1(usedforsecurity=False)
    h.update("\n".join(dictionary.id2token).encode("utf-8"))
    h.update(np.asarray(dictionary.dfs, dtype=np.int64).tobytes())
    return h.hexdigest()


def _corpus_fingerprint(corpus: Corpus) -> str:
    """Hash of a corpus: its vocabulary and its word counts."""
    h = hashlib.sha1(usedforsecurity=False)
    if corpus.dictionary is not None:
        h.update("\n".join(corpus.dictionary.id2token).encode("utf-8"))
    X = corpus.matrix
    for array in (X.indptr, X.indices, X.data):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(str(X.shape).encode())
    return h.hexdigest()


def _tables(done, vocab_combos, vocab_ids, kept_ids, shown_vocab_keys, model_combos, seeds,
            measures, with_perplexity, kept_models):
    """Build the ``runs`` and ``summary`` tables, expanding repeated vocabularies.

    Also returns one record per combination, with the scores of each seed,
    used by ``GridSearchResult.select``.
    """
    runs, summary, records = [], [], []
    score_names = [*measures, "diversity"]
    for combo, vid in zip(vocab_combos, vocab_ids):
        shown = {k: combo[k] for k in shown_vocab_keys}
        canonical = {k: kept_ids[vid][0][k] for k in shown_vocab_keys}
        for model_params in model_combos:
            rows = []
            for seed in seeds:
                key = _run_key(canonical, model_params, seed)
                source = done[key]
                row = {**shown, **model_params, "seed": seed, "vocab_id": vid, "n_words": source["n_words"]}
                for name in score_names:
                    row[name] = source[name]
                if with_perplexity:
                    row["perplexity"] = source["perplexity"]
                row["seconds"] = source["seconds"]
                if kept_models:
                    row["model"] = kept_models.get(key)
                rows.append(row)
            runs.extend(rows)

            entry = {**shown, **model_params, "vocab_id": vid, "n_words": rows[0]["n_words"],
                     "n_seeds": len(rows)}
            for m in measures:
                values = [r[m] for r in rows]
                entry[f"{m}_mean"] = float(np.mean(values))
                entry[f"{m}_std"] = float(np.std(values, ddof=1)) if len(rows) > 1 else math.nan
                entry[f"{m}_max"] = float(np.max(values))
            entry["diversity_mean"] = float(np.mean([r["diversity"] for r in rows]))
            entry["best_seed"] = rows[int(np.argmax([r[measures[0]] for r in rows]))]["seed"]
            if with_perplexity:
                entry["perplexity_mean"] = float(np.mean([r["perplexity"] for r in rows]))
            summary.append(entry)
            records.append({"params": {**shown, **model_params},
                            "scores": {r["seed"]: {n: r[n] for n in score_names} for r in rows}})
    return runs, summary, records


class _Checkpoint:
    """Folder that stores the progress of a grid search.

    Parameters
    ----------
    folder : str
        Path of the folder. It is created if it does not exist.
    spec : dict
        Settings of the search. Stored in ``grid.json`` on the first call and
        compared on later ones.
    param_columns : list of str
        Parameter columns of ``results.csv``.
    run_columns : list of str
        Result columns of ``results.csv``.
    """

    def __init__(self, folder: str, spec: dict, param_columns: list[str], run_columns: list[str]) -> None:
        self.folder = folder
        self.param_columns = list(param_columns)
        self.columns = self.param_columns + list(run_columns)
        os.makedirs(folder, exist_ok=True)
        spec_path = os.path.join(folder, "grid.json")
        if os.path.exists(spec_path):
            with open(spec_path, encoding="utf-8") as f:
                saved = json.load(f)
            if saved != json.loads(json.dumps(spec)):
                raise ValueError(f"the checkpoint folder {folder!r} belongs to a search with other "
                                 "settings or data; use a new folder")
        else:
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(spec, f, ensure_ascii=False, indent=2)
        self.results_path = os.path.join(folder, "results.csv")
        self.best_path = os.path.join(folder, "best.json")
        self.model_path = os.path.join(folder, "best_model.npz")

    def load_runs(self) -> dict:
        """Return the runs saved so far, keyed by run."""
        done = {}
        if not os.path.exists(self.results_path):
            return done
        with open(self.results_path, newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                row = {k: json.loads(v) for k, v in raw.items()}
                params = {k: row[k] for k in self.param_columns}
                done[_run_key(params, {}, row["seed"])] = row
        return done

    def append_run(self, row: dict) -> None:
        """Append one run to ``results.csv`` and flush it to disk."""
        new = not os.path.exists(self.results_path)
        with open(self.results_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if new:
                writer.writeheader()
            writer.writerow({k: json.dumps(_jsonable(row.get(k)), ensure_ascii=False) for k in self.columns})
            f.flush()
            os.fsync(f.fileno())

    def best_matches(self, best: dict) -> bool:
        """Return True if the saved best model is the one described by ``best``."""
        if not (os.path.exists(self.best_path) and os.path.exists(self.model_path)):
            return False
        with open(self.best_path, encoding="utf-8") as f:
            saved = json.load(f)
        wanted = json.loads(json.dumps(_jsonable({"params": best["params"], "seed": best["seed"]})))
        return {"params": saved.get("params"), "seed": saved.get("seed")} == wanted

    def save_best(self, best: dict, model: LDA) -> None:
        """Save the best model, then the description of its combination.

        Both files are written to a temporary name and then renamed, so an
        interruption never leaves a half-written file.
        """
        tmp = self.model_path[:-len(".npz")] + ".tmp.npz"
        model.save(tmp)
        os.replace(tmp, self.model_path)
        info = {"params": best["params"], "seed": best["seed"], "score": best["score"]}
        tmp = self.best_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_jsonable(info), f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.best_path)

    def load_best_model(self) -> LDA | None:
        """Load the best model saved so far, if any."""
        return LDA.load(self.model_path) if os.path.exists(self.model_path) else None
