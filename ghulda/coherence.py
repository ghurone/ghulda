"""Topic coherence measures: ``c_npmi``, ``c_uci``, ``c_p``, ``u_mass`` and ``c_v``.

The formulas follow Röder, Both & Hinneburg (2015). The sliding-window
measures count a word in every window that contains it, including windows
where it occurs more than once.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from . import _kernels as K
from .dictionary import Corpus, CorpusLike, Dictionary

if TYPE_CHECKING:
    from .model import LDA

__all__ = ["coherence", "MEASURES"]

EPSILON = 1e-12
"""Small constant added to joint probabilities before taking logarithms."""

MEASURES = {"c_npmi": 10, "c_uci": 10, "c_p": 70, "u_mass": None, "c_v": 110}
"""Default sliding-window size of each measure (``None``: whole documents)."""

_MAX_COUNT_BYTES = 512 * 1024**2


def coherence(model: LDA | None = None, *,
              topics: Sequence[Sequence] | None = None,
              measure: str = "c_npmi",
              texts: Sequence[Sequence[str]] | None = None,
              corpus: CorpusLike | None = None,
              dictionary: Dictionary | None = None,
              topn: int = 20,
              window_size: int | None = None,
              per_topic: bool = False,
              n_jobs: int = -1) -> float | np.ndarray:
    """Measure how often the top words of each topic appear together.

    A topic whose top words often co-occur in the texts tends to make sense
    to a human reader. Higher values are better. Values from different
    measures are on different scales and cannot be compared with each other.

    Parameters
    ----------
    model : LDA, optional
        Trained model. Its ``topn`` most probable words per topic are scored.
    topics : list of list of str or list of list of int, optional
        Topics to score, given as words or as ids. Use instead of ``model``,
        for example to score topics from another tool.
    measure : {'c_npmi', 'c_uci', 'c_p', 'u_mass', 'c_v'}, default='c_npmi'
        Coherence measure.

        - ``'c_npmi'``: mean NPMI over pairs of top words, with windows of
          10 words. In [-1, 1]; 0 means the words co-occur as often as chance
          predicts. The recommended default.
        - ``'c_uci'``: mean PMI over pairs of top words, with windows of
          10 words (Newman et al., 2010). Unbounded.
        - ``'c_p'``: mean of Fitelson's confirmation measure over ordered
          pairs of top words, with windows of 70 words (Röder et al., 2015).
          In [-1, 1].
        - ``'u_mass'``: mean log conditional probability over ordered pairs
          of top words, counting co-occurrence in whole documents (Mimno et
          al., 2011). Negative, closer to 0 is better. Needs only the corpus.
        - ``'c_v'``: for each top word, the cosine similarity between its
          NPMI vector and the summed NPMI vector of the topic, with windows
          of 110 words. Usually between 0 and 1. It can give high scores to
          words that never appear together (see Notes), so do not use it
          alone.
    texts : list of list of str, optional
        Tokenised documents. Required by every measure except ``'u_mass'``.
        Use the same preprocessing as for training.
    corpus : Corpus, sparse matrix or list, optional
        Word counts, used by ``'u_mass'``. If missing, it is built from
        ``texts`` and ``dictionary``.
    dictionary : Dictionary, optional
        Vocabulary that links words in ``texts`` to the ids in the topics.
        Defaults to the model's vocabulary, then to the corpus's.
    topn : int, default=20
        Number of top words per topic to score.
    window_size : int, optional
        Number of words in each sliding window. Defaults to the value in
        ``MEASURES``. A document shorter than the window counts as one
        window.
    per_topic : bool, default=False
        Return one value per topic instead of their mean.
    n_jobs : int, default=-1
        Threads used to count windows. The result is the same for any value.

    Returns
    -------
    coherence : float or ndarray of shape (n_topics,)
        Mean coherence over topics, or one value per topic.

    Raises
    ------
    ValueError
        If ``measure`` is unknown, a required input is missing, or neither
        ``model`` nor ``topics`` is given.

    Warns
    -----
    RuntimeWarning
        If some top words never appear in ``texts`` (or ``corpus``). Their
        probability is zero, so the coherence of their topics becomes
        ``inf`` or ``nan``. This usually means the texts are not the ones
        the model was trained on.

    See Also
    --------
    LDA.coherence : The same, called from a model.
    grid_search : Coherence for many combinations of settings.

    Notes
    -----
    With ``N`` windows (or documents, for ``'u_mass'``), ``p(w)`` is the
    fraction of windows that contain ``w`` and ``p(w1, w2)`` the fraction that
    contain both. Then ``PMI = log((p(w1, w2) + eps) / (p(w1) * p(w2)))`` and
    ``NPMI = PMI / -log(p(w1, w2) + eps)``, with ``eps = 1e-12``.

    ``'c_p'`` pairs each top word ``w_j`` with every word ``w_i`` ranked above
    it and computes ``(p(w_j | w_i) - p(w_j | not w_i)) / (p(w_j | w_i) +
    p(w_j | not w_i))``, or 0 when both probabilities are 0, as in the
    reference implementation (Palmetto).

    ``'c_v'`` compares vectors of NPMI values by their direction (cosine).
    When the top words never co-occur, every pairwise NPMI is strongly
    negative and about the same, the vectors point the same way, and the
    score is high: in the limit of NPMI = -1, ten such words score 0.8. On
    the tutorial corpus, random sets of ten words scored higher than the
    model's topics with ``'c_v'`` and lower with ``'c_npmi'`` and
    ``'c_uci'``. The author of the measure discussed this in issues 13, 76
    and 81 of the Palmetto repository (github.com/dice-group/Palmetto).
    Prefer ``'c_npmi'`` to choose models.

    References
    ----------
    Röder, M., Both, A. and Hinneburg, A. (2015). Exploring the Space of Topic
    Coherence Measures. In Proceedings of the Eighth ACM International
    Conference on Web Search and Data Mining, 399-408.
    doi:10.1145/2684822.2685324.

    Newman, D., Lau, J. H., Grieser, K. and Baldwin, T. (2010). Automatic
    Evaluation of Topic Coherence. In Human Language Technologies: The 2010
    Annual Conference of the North American Chapter of the Association for
    Computational Linguistics, 100-108.

    Mimno, D., Wallach, H., Talley, E., Leenders, M. and McCallum, A. (2011).
    Optimizing Semantic Coherence in Topic Models. In Proceedings of the 2011
    Conference on Empirical Methods in Natural Language Processing, 262-272.

    Examples
    --------
    With the model and texts of the tutorial:

    >>> from ghulda import coherence
    >>> round(coherence(lda, texts=docs, topn=10), 3)
    0.055
    >>> coherence(lda, measure="u_mass", corpus=corpus, per_topic=True).round(2)
    array([-10.93, -10.35,  -9.65, -10.5 ])

    Scoring topics written by hand:

    >>> round(coherence(topics=[["team", "goal", "league"], ["interest_rate", "inflation", "bank"]],
    ...                 dictionary=dictionary, texts=docs), 3)
    0.428
    """
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {sorted(MEASURES)}, got {measure!r}")
    if dictionary is None:
        dictionary = getattr(model, "dictionary_", None)
    if dictionary is None and isinstance(corpus, Corpus):
        dictionary = corpus.dictionary

    topic_ids = _topic_ids(model, topics, topn, dictionary)

    if measure == "u_mass":
        X = _corpus_matrix(corpus, texts, dictionary)
        values = _u_mass(topic_ids, X)
    else:
        if texts is None:
            raise ValueError(f"{measure!r} needs the tokenised texts (texts=...)")
        if dictionary is None:
            raise ValueError("a dictionary is needed to match texts with topic words")
        window = window_size or MEASURES[measure]
        values = _windowed(topic_ids, texts, dictionary, window, measure, n_jobs)

    values = np.asarray(values, dtype=np.float64)
    return values if per_topic else float(values.mean())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _topic_ids(model, topics, topn, dictionary) -> list[np.ndarray]:
    """Return the ids of the top ``topn`` words of each topic, from a model or from ``topics``."""
    if topics is None:
        if model is None:
            raise ValueError("pass a fitted model or topics=")
        return list(model.top_word_ids(topn))
    out = []
    for topic in topics:
        topic = list(topic)[:topn]
        if topic and isinstance(topic[0], str):
            if dictionary is None:
                raise ValueError("topics given as words need a dictionary")
            topic = [dictionary.token2id[w] for w in topic]
        out.append(np.asarray(topic, dtype=np.int64))
    return out


def _corpus_matrix(corpus, texts, dictionary) -> sp.csr_matrix:
    """Return the word counts used by ``u_mass`` as a CSR matrix."""
    if corpus is None:
        if texts is None or dictionary is None:
            raise ValueError("'u_mass' needs corpus=... (or texts and a dictionary)")
        return dictionary.to_corpus(texts).matrix
    if isinstance(corpus, Corpus):
        return corpus.matrix
    if isinstance(corpus, list):
        return Corpus.from_bow(corpus, dictionary).matrix
    return sp.csr_matrix(corpus)


def _u_mass(topic_ids, X: sp.csr_matrix) -> list[float]:
    """Compute ``u_mass`` for each topic.

    For each topic, the mean over pairs ``(w_i, w_j)`` with ``j < i`` of
    ``log((D(w_i, w_j) / N + eps) / (D(w_j) / N))``, where ``D`` counts
    documents and ``N`` is the number of documents.
    """
    relevant = np.unique(np.concatenate(topic_ids))
    pos = {w: i for i, w in enumerate(relevant)}
    B = (X[:, relevant] > 0).astype(np.int64)
    occ = np.asarray(B.sum(axis=0)).ravel()
    _warn_absent(occ, relevant, None, "corpus")
    co = (B.T @ B).toarray()
    n = float(X.shape[0])
    values = []
    for ids in topic_ids:
        idx = [pos[w] for w in ids]
        sims = []
        for i in range(1, len(idx)):
            for j in range(i):
                star = occ[idx[j]]
                if star == 0:
                    sims.append(0.0)
                else:
                    sims.append(np.log((co[idx[i], idx[j]] / n + EPSILON) / (star / n)))
        values.append(np.mean(sims) if sims else np.nan)
    return values


def _fitelson(p_segment: float, p_condition: float, p_joint: float) -> float:
    """Fitelson's confirmation measure of a word given another (Röder et al., 2015).

    ``(p(a | b) - p(a | not b)) / (p(a | b) + p(a | not b))``, where ``a`` is
    the segment word and ``b`` the condition word; 0 when both conditional
    probabilities are 0.
    """
    given = p_joint / p_condition if p_condition > 0 else 0.0
    given_not = (p_segment - p_joint) / (1.0 - p_condition) if p_condition < 1 else 0.0
    if given > 0 or given_not > 0:
        return (given - given_not) / (given + given_not)
    return 0.0


def _warn_absent(occ, relevant, dictionary, where: str) -> None:
    """Warn if some topic words have zero occurrences in ``where``."""
    missing = relevant[occ == 0]
    if missing.size:
        names = [dictionary.id2token[i] if dictionary is not None else int(i) for i in missing[:5]]
        more = "..." if missing.size > 5 else ""
        warnings.warn(f"{missing.size} topic words never appear in the {where} ({names}{more}); "
                      "the coherence of their topics will be inf/nan", RuntimeWarning, stacklevel=3)


def _windowed(topic_ids, texts, dictionary: Dictionary, window: int, measure: str, n_jobs) -> list[float]:
    """Compute a sliding-window measure (``c_npmi``, ``c_uci``, ``c_p`` or ``c_v``) for each topic."""
    from .model import _numba_threads, _resolve_n_jobs

    relevant = np.unique(np.concatenate(topic_ids))
    token2rel = {dictionary.id2token[w]: r for r, w in enumerate(relevant)}
    n_rel = len(relevant)

    lengths = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
    doc_ptr = np.zeros(len(texts) + 1, dtype=np.int64)
    np.cumsum(lengths, out=doc_ptr[1:])
    get = token2rel.get
    tokens = np.fromiter((get(tok, -1) for text in texts for tok in text),
                         dtype=np.int64, count=int(doc_ptr[-1]))

    # One count matrix per block of documents; cap the memory they use.
    n_threads = _resolve_n_jobs(n_jobs)
    per_block = 8 * n_rel * (n_rel + 1)
    n_blocks = int(max(1, min(n_threads, len(texts), _MAX_COUNT_BYTES // max(per_block, 1))))
    occ_b = np.zeros((n_blocks, n_rel), dtype=np.int64)
    co_b = np.zeros((n_blocks, n_rel, n_rel), dtype=np.int64)
    with _numba_threads(n_jobs):
        n_windows = int(K.window_counts(tokens, doc_ptr, window, n_rel, n_blocks, occ_b, co_b).sum())
    occ = occ_b.sum(axis=0)
    upper = co_b.sum(axis=0)
    co = upper + upper.T
    np.fill_diagonal(co, occ)

    _warn_absent(occ, relevant, dictionary, "texts")
    n = float(n_windows)
    p = occ / n
    with np.errstate(divide="ignore", invalid="ignore"):
        p_joint = co / n + EPSILON
        log_ratio = np.log(p_joint / np.outer(p, p))
        npmi = log_ratio / -np.log(p_joint)

    pos = {w: i for i, w in enumerate(relevant)}
    values = []
    for ids in topic_ids:
        idx = np.array([pos[w] for w in ids])
        if measure == "c_p":
            sims = []
            for j in range(1, len(idx)):
                for i in range(j):
                    sims.append(_fitelson(p[idx[j]], p[idx[i]], co[idx[j], idx[i]] / n))
            values.append(np.mean(sims) if sims else np.nan)
        elif measure == "c_v":
            M = npmi[np.ix_(idx, idx)]
            total = M.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cos = (M @ total) / (np.linalg.norm(M, axis=1) * np.linalg.norm(total))
            values.append(cos.mean())
        else:
            M = (npmi if measure == "c_npmi" else log_ratio)[np.ix_(idx, idx)]
            off = ~np.eye(len(idx), dtype=bool)
            values.append(M[off].mean())
    return values
