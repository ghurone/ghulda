"""Latent Dirichlet Allocation trained with online variational Bayes.

The model follows Hoffman, Blei & Bach (2010). Documents are processed in
chunks; the inference step for the documents of a chunk runs in parallel
threads (numba), and the priors ``alpha`` and ``eta`` can be learned during
training. Results do not depend on the number of threads.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from numbers import Integral, Real

import numba
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.special import gammaln, polygamma, psi
from tqdm.auto import tqdm

from . import _kernels as K
from .dictionary import Corpus, CorpusLike, Dictionary

__all__ = ["LDA"]

_FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_n_jobs(n_jobs: int | None) -> int:
    """Convert an ``n_jobs`` value into a number of threads.

    Parameters
    ----------
    n_jobs : int or None
        ``-1`` means all threads, ``-2`` all but one, and so on. ``None`` and
        ``0`` mean one thread. Positive values are capped at the number of
        threads numba can use.

    Returns
    -------
    n_threads : int
        Number of threads, at least 1.
    """
    max_threads = numba.config.NUMBA_NUM_THREADS
    if n_jobs is None or n_jobs == 0:
        return 1
    if n_jobs < 0:
        return max(1, max_threads + 1 + n_jobs)
    return min(int(n_jobs), max_threads)


@contextmanager
def _numba_threads(n_jobs: int | None):
    """Set the number of numba threads inside a ``with`` block, then restore it."""
    previous = numba.get_num_threads()
    numba.set_num_threads(_resolve_n_jobs(n_jobs))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _random_state(seed) -> np.random.RandomState:
    """Return a ``RandomState`` for an int seed, ``None`` or an existing ``RandomState``."""
    if seed is None or isinstance(seed, Integral):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise TypeError("random_state must be None, an int or a numpy RandomState")


def _newton_dirichlet(prior: np.ndarray, n: float, logphat: np.ndarray, rho: float) -> np.ndarray:
    """Take one damped Newton step on the parameters of a Dirichlet prior.

    Uses the fixed-point form of Minka (2000) as written by Huang (2005),
    which inverts the Hessian in linear time.

    Parameters
    ----------
    prior : ndarray of shape (dim,)
        Current Dirichlet parameters.
    n : float
        Number of observations the statistics come from.
    logphat : ndarray of shape (dim,)
        Mean of ``E[log p]`` over the observations.
    rho : float
        Step size, between 0 and 1.

    Returns
    -------
    prior : ndarray of shape (dim,)
        Updated parameters, or the input unchanged if any of them would
        become zero or negative.

    Warns
    -----
    RuntimeWarning
        When the step is skipped.
    """
    prior = prior.astype(np.float64)
    gradf = n * (psi(prior.sum()) - psi(prior) + logphat)
    c = n * polygamma(1, prior.sum())
    q = -n * polygamma(1, prior)
    b = np.sum(gradf / q) / (1.0 / c + np.sum(1.0 / q))
    updated = prior + rho * (-(gradf - b) / q)
    if np.all(updated > 0):
        return updated
    warnings.warn("Dirichlet prior update skipped: it would not be positive", RuntimeWarning, stacklevel=3)
    return prior


def _newton_symmetric(value: float, dim: int, n: float, sum_logphat: float, rho: float) -> float:
    """Take one damped Newton step on a symmetric Dirichlet with one scalar parameter.

    Parameters
    ----------
    value : float
        Current parameter, shared by all ``dim`` components.
    dim : int
        Dimension of the Dirichlet (the number of topics).
    n : float
        Number of observations the statistics come from.
    sum_logphat : float
        Sum over components of the mean ``E[log p]``.
    rho : float
        Step size, between 0 and 1.

    Returns
    -------
    value : float
        Updated parameter, or the input unchanged if it would not be positive.

    Warns
    -----
    RuntimeWarning
        When the step is skipped.
    """
    grad = n * (dim * psi(dim * value) - dim * psi(value) + sum_logphat)
    hess = n * (dim * dim * polygamma(1, dim * value) - dim * polygamma(1, value))
    updated = value - rho * grad / hess
    if updated > 0:
        return float(updated)
    warnings.warn("Dirichlet prior update skipped: it would not be positive", RuntimeWarning, stacklevel=3)
    return float(value)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LDA:
    """Latent Dirichlet Allocation trained with online variational Bayes.

    The model reads the corpus in chunks of ``chunksize`` documents. For each
    chunk it estimates the topic mixture of every document (in parallel
    threads), then moves the topics a step towards what that chunk suggests.
    One pass over all chunks is a *pass*; ``fit`` makes ``passes`` of them.

    Parameters
    ----------
    n_topics : int, default=100
        Number of topics.
    alpha : {'symmetric', 'asymmetric', 'auto'}, float or array-like, default='symmetric'
        Initial value of the document-topic prior. Small values make each
        document concentrate on few topics.

        - ``'symmetric'``: ``1 / n_topics`` for every topic.
        - ``'asymmetric'``: ``1 / (i + sqrt(n_topics))`` for topic ``i``,
          normalised to sum to 1, so lower-numbered topics start with more
          weight.
        - ``'auto'``: same as ``'symmetric'`` with ``learn_alpha=True``.
        - a float: that value for every topic.
        - an array of shape ``(n_topics,)``: one value per topic.
    learn_alpha : bool or {'asymmetric', 'symmetric'}, default=False
        Whether to learn alpha from the data, and how.

        - ``False``: alpha stays at its initial value.
        - ``True`` or ``'asymmetric'``: one value per topic, so some topics
          can become more common than others.
        - ``'symmetric'``: one value shared by all topics. Requires a
          symmetric initial alpha.
    eta : {'symmetric', 'auto'}, float or array-like, default='symmetric'
        Initial value of the topic-word prior. Small values make each topic
        concentrate on few words.

        - ``'symmetric'``: ``1 / n_topics`` for every word.
        - ``'auto'``: same as ``'symmetric'`` with ``learn_eta=True``.
        - a float: that value for every word.
        - an array of shape ``(n_words,)``: one value per word.
    learn_eta : bool, default=False
        Whether to learn eta from the data. The learned eta has one value per
        word, shared by all topics, and it feeds back into the topics.
    chunksize : int, default=2000
        Number of documents per update. The documents of a chunk are processed
        in parallel, so larger chunks keep more threads busy. If the corpus is
        smaller, the whole corpus is one chunk.
    passes : int, default=1
        Number of passes over the corpus in ``fit``.
    iterations : int, default=50
        Maximum number of inference iterations per document.
    gamma_threshold : float, default=0.001
        Inference for a document stops when the mean absolute change of its
        topic weights between two iterations falls below this value.
    decay : float, default=0.5
        Exponent of the learning rate ``rho = (offset + t) ** -decay``
        (kappa in Hoffman et al., 2010). Values in (0.5, 1] guarantee
        convergence; larger values forget old chunks faster at the start.
    offset : float, default=1.0
        Delay term of the learning rate (tau_0 in Hoffman et al., 2010).
        Larger values make the first updates smaller.
    schedule : {'per_pass', 'hoffman'}, default='per_pass'
        How ``t`` in the learning rate is counted.

        - ``'per_pass'``: ``t = pass + docs_seen_in_first_pass / chunksize``.
          During the first pass ``t`` grows with every chunk; after that it
          grows by one per pass. This is the behaviour of ghulda 1.x and 2.0.x.
        - ``'hoffman'``: ``t`` is the number of updates made so far, as in the
          original paper.
    eval_perplexity : {'approx', 'exact'} or None, default='approx'
        Perplexity shown in the progress bar and stored in ``history_``.

        - ``'approx'``: computed from the values the pass already produced,
          so it costs almost nothing. Each chunk is scored before the topics
          learn from it, so the value lags slightly behind the exact one.
        - ``'exact'``: runs inference over the whole corpus every
          ``eval_every`` passes and on the last pass.
        - ``None``: no perplexity.
    eval_every : int, default=1
        Passes between two exact evaluations. Used only with
        ``eval_perplexity='exact'``.
    n_jobs : int, default=-1
        Number of threads. ``-1`` uses all of them, ``-2`` all but one, and so
        on. The result is the same for any value.
    random_state : int, numpy.random.RandomState or None, default=None
        Seed for the random initialisation. Use an int to get the same model
        every time. The same seed and parameters give the same model as
        ghulda 1.x, and as 2.0.x when it runs with ``dtype=numpy.float64``.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Floating point type of the model. ``float32`` halves the memory.
    verbose : bool, default=True
        Show a progress bar during training.

    Attributes
    ----------
    components_ : ndarray of shape (n_topics, n_words)
        Variational parameters of the topics (lambda). Each row, normalised,
        is a topic's distribution over words (see ``get_topics``).
    alpha_ : ndarray of shape (n_topics,)
        Current alpha, learned or fixed.
    eta_ : ndarray of shape (n_words,)
        Current eta, learned or fixed.
    dictionary_ : Dictionary or None
        Vocabulary of the training corpus, used to show words instead of ids.
    history_ : list of dict
        One entry per pass with keys ``'pass'``, ``'perplexity'``,
        ``'topic_diff'`` (mean change of the topics in the last update),
        ``'rho'`` and ``'seconds'``.
    n_features_in_ : int
        Number of words in the vocabulary.

    See Also
    --------
    Dictionary.to_corpus : Build the input of ``fit``.
    ghulda.coherence : Score the topics.
    ghulda.grid_search : Compare numbers of topics and other settings.

    Notes
    -----
    The same instance can be trained again with ``fit``, which starts from
    scratch, or continued with ``partial_fit``.

    The inference step writes each document's result to its own memory and
    never splits a floating point sum between threads, so ``n_jobs`` changes
    the speed of training but not its result.

    References
    ----------
    Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
    Allocation. Journal of Machine Learning Research, 3, 993-1022.

    Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
    Dirichlet Allocation. In Advances in Neural Information Processing Systems
    23.

    Examples
    --------
    The examples in this class use the 120 news texts of the tutorial,
    already tokenised into ``docs``.

    >>> from ghulda import Dictionary, LDA
    >>> dictionary = Dictionary(docs)
    >>> dictionary.filter_extremes(no_below=2, no_above=0.5)
    >>> corpus = dictionary.to_corpus(docs)
    >>> lda = LDA(n_topics=4, alpha="auto", eta="auto", passes=100, chunksize=20,
    ...           random_state=2)
    >>> lda.fit(corpus)
    >>> lda.top_words(3, topic=2)
    [('team', 0.04869246402263495), ('league', 0.029944040469878377), ('fan', 0.029287050416610432)]
    >>> lda.transform(corpus).shape
    (120, 4)
    """

    _param_names = ("n_topics", "alpha", "learn_alpha", "eta", "learn_eta", "chunksize", "passes",
                    "iterations", "gamma_threshold", "decay", "offset", "schedule", "eval_perplexity",
                    "eval_every", "n_jobs", "random_state", "dtype", "verbose")

    def __init__(self,
                 n_topics: int = 100,
                 *,
                 alpha: str | float | npt.ArrayLike = "symmetric",
                 learn_alpha: bool | str = False,
                 eta: str | float | npt.ArrayLike = "symmetric",
                 learn_eta: bool = False,
                 chunksize: int = 2000,
                 passes: int = 1,
                 iterations: int = 50,
                 gamma_threshold: float = 1e-3,
                 decay: float = 0.5,
                 offset: float = 1.0,
                 schedule: str = "per_pass",
                 eval_perplexity: str | None = "approx",
                 eval_every: int = 1,
                 n_jobs: int = -1,
                 random_state: int | np.random.RandomState | None = None,
                 dtype: npt.DTypeLike = np.float64,
                 verbose: bool = True) -> None:
        self.n_topics = n_topics
        self.alpha = alpha
        self.learn_alpha = learn_alpha
        self.eta = eta
        self.learn_eta = learn_eta
        self.chunksize = chunksize
        self.passes = passes
        self.iterations = iterations
        self.gamma_threshold = gamma_threshold
        self.decay = decay
        self.offset = offset
        self.schedule = schedule
        self.eval_perplexity = eval_perplexity
        self.eval_every = eval_every
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.dtype = dtype
        self.verbose = verbose

    # -- Parameters (scikit-learn style) -----------------------------------

    def get_params(self, deep: bool = True) -> dict:
        """Return the constructor parameters.

        Parameters
        ----------
        deep : bool, default=True
            Ignored. Present for compatibility with scikit-learn.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {name: getattr(self, name) for name in self._param_names}

    def set_params(self, **params) -> LDA:
        """Change constructor parameters.

        The new values take effect on the next call to ``fit``.

        Parameters
        ----------
        **params
            Parameter names and their new values.

        Returns
        -------
        self : LDA
            The same instance.

        Raises
        ------
        ValueError
            If a name is not a constructor parameter.
        """
        for name, value in params.items():
            if name not in self._param_names:
                raise ValueError(f"invalid parameter {name!r}")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = LDA().get_params()
        changed = [f"{k}={v!r}" for k, v in self.get_params().items()
                   if k != "dtype" and not _same(v, defaults[k])]
        if np.dtype(self.dtype) != np.float64:
            changed.append(f"dtype={np.dtype(self.dtype).name}")
        return f"LDA({', '.join(changed)})"

    # -- Validation and initialisation -------------------------------------

    def _check_params(self) -> None:
        """Raise ``ValueError`` if a constructor parameter is invalid."""
        if not isinstance(self.n_topics, Integral) or self.n_topics < 1:
            raise ValueError("n_topics must be a positive integer")
        for name in ("chunksize", "passes", "iterations", "eval_every"):
            v = getattr(self, name)
            if not isinstance(v, Integral) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.schedule not in ("per_pass", "hoffman"):
            raise ValueError("schedule must be 'per_pass' or 'hoffman'")
        if self.eval_perplexity not in ("approx", "exact", None):
            raise ValueError("eval_perplexity must be 'approx', 'exact' or None")
        if np.dtype(self.dtype) not in (np.float32, np.float64):
            raise ValueError("dtype must be np.float32 or np.float64")
        if self.learn_alpha not in (False, True, "asymmetric", "symmetric"):
            raise ValueError("learn_alpha must be False, True, 'asymmetric' or 'symmetric'")

    def _init_alpha(self, n_topics: int) -> tuple[np.ndarray, str | None]:
        """Return the initial alpha and the learning mode (``None``, ``'asymmetric'`` or ``'symmetric'``)."""
        alpha, learn = self.alpha, self.learn_alpha
        if isinstance(alpha, str):
            if alpha == "auto":
                alpha, learn = "symmetric", learn or True
            if alpha == "symmetric":
                values = np.full(n_topics, 1.0 / n_topics)
            elif alpha == "asymmetric":
                values = 1.0 / (np.arange(n_topics) + np.sqrt(n_topics))
                values /= values.sum()
            else:
                raise ValueError(f"unknown alpha {alpha!r}")
        elif isinstance(alpha, Real):
            values = np.full(n_topics, float(alpha))
        else:
            values = np.asarray(alpha, dtype=np.float64)
            if values.shape != (n_topics,):
                raise ValueError(f"alpha must have shape ({n_topics},), got {values.shape}")
        if np.any(values <= 0):
            raise ValueError("alpha must be positive")
        mode = {False: None, True: "asymmetric"}.get(learn, learn)
        if mode == "symmetric" and not np.allclose(values, values[0]):
            raise ValueError("learn_alpha='symmetric' needs a symmetric initial alpha")
        return values, mode

    def _init_eta(self, n_topics: int, n_words: int) -> tuple[np.ndarray, bool]:
        """Return the initial eta and whether it is learned."""
        eta, learn = self.eta, bool(self.learn_eta)
        if isinstance(eta, str):
            if eta == "auto":
                eta, learn = "symmetric", True
            if eta != "symmetric":
                raise ValueError(f"unknown eta {eta!r}")
            values = np.full(n_words, 1.0 / n_topics)
        elif isinstance(eta, Real):
            values = np.full(n_words, float(eta))
        else:
            values = np.asarray(eta, dtype=np.float64)
            if values.shape != (n_words,):
                raise ValueError(f"eta must have shape ({n_words},), got {values.shape}")
        if np.any(values <= 0):
            raise ValueError("eta must be positive")
        return values, learn

    def _init_state(self, n_words: int, dictionary: Dictionary | None) -> None:
        """Validate the parameters and create a fresh, randomly initialised model."""
        self._check_params()
        dtype = np.dtype(self.dtype)
        k = int(self.n_topics)
        alpha, self._learn_alpha = self._init_alpha(k)
        eta, self._learn_eta = self._init_eta(k, n_words)
        self.alpha_ = alpha.astype(dtype)
        self.eta_ = eta.astype(dtype)
        self.n_features_in_ = n_words
        self.dictionary_ = dictionary

        self._rng = _random_state(self.random_state)
        if isinstance(self.random_state, Integral):
            self._infer_seed = (int(self.random_state) + 1) % 2**32
        else:
            self._infer_seed = int(np.random.SeedSequence().entropy % 2**32)

        # Random initial topics: sstats ~ Gamma(100, 1/100), drawn as (K, V).
        sstats = self._rng.gamma(100.0, 1.0 / 100.0, (k, n_words))
        self._sstats_t = np.ascontiguousarray(sstats.T, dtype=dtype)
        self._elogbeta_t = np.zeros((n_words, k), dtype=dtype)
        self._expelogbeta_t = np.empty((n_words, k), dtype=dtype)
        # The first E[log beta] is computed without eta (as in 1.x and 2.0.x).
        self._refresh_beta(np.zeros(n_words, dtype=dtype))

        self._numdocs = 0
        self._num_updates = 0
        self._n_mstep = 0
        self.history_: list[dict] = []

    def _check_input(self, X, vocab=None) -> tuple[sp.csr_matrix, Dictionary | None]:
        """Convert any accepted input into a CSR matrix of the model's dtype and its vocabulary."""
        dictionary = None
        if isinstance(X, Corpus):
            dictionary, X = X.dictionary, X.matrix
        elif isinstance(X, list) and (not X or isinstance(X[0], (list, tuple))):
            X = Corpus.from_bow(X, n_words=getattr(self, "n_features_in_", None)).matrix
        if vocab is not None:
            dictionary = vocab if isinstance(vocab, Dictionary) else Dictionary.from_tokens(list(vocab))
        X = sp.csr_matrix(X)
        if not X.has_canonical_format:
            X = X.copy()
            X.sum_duplicates()
        if X.nnz and X.data.min() < 0:
            raise ValueError("word counts must be non-negative")
        if dictionary is not None and len(dictionary) != X.shape[1]:
            raise ValueError(f"corpus has {X.shape[1]} words but the vocabulary has {len(dictionary)}")
        dtype = np.dtype(self.dtype)
        if X.dtype != dtype:
            X = X.astype(dtype)
        return X, dictionary

    def _check_fitted(self) -> None:
        """Raise ``RuntimeError`` if the model has not been trained."""
        if not hasattr(self, "_sstats_t"):
            raise RuntimeError("this LDA instance is not fitted yet; call fit() first")

    def _check_width(self, X: sp.csr_matrix) -> None:
        """Raise ``ValueError`` if ``X`` has a different number of words than the model."""
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} words, the model was trained with {self.n_features_in_}")

    # -- Training -----------------------------------------------------------

    def fit(self, X: CorpusLike, y: None = None, *, vocab: Dictionary | Sequence[str] | None = None) -> LDA:
        """Train the model from scratch.

        Any previous training is discarded. The model makes ``passes`` passes
        over ``X``.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts. A ``Corpus`` brings its vocabulary along. A list must
            be a bag of words: one ``[(word_id, count), ...]`` per document.
        y : None
            Ignored. Present for compatibility with scikit-learn.
        vocab : Dictionary or list of str, optional
            Vocabulary of the columns of ``X``, when ``X`` does not carry one.
            Without a vocabulary, methods such as ``top_words`` show ids.

        Returns
        -------
        self : LDA
            The trained model.

        Raises
        ------
        ValueError
            If a parameter is invalid, the vocabulary is empty, a count is
            negative, or ``vocab`` does not match the columns of ``X``.

        Warns
        -----
        RuntimeWarning
            If training makes fewer than 10 updates in total (passes times
            chunks), which is usually too few to converge.

        Examples
        --------
        >>> lda = LDA(n_topics=4, passes=100, chunksize=20, alpha="auto", eta="auto",
        ...           random_state=2).fit(corpus)
        >>> round(lda.history_[-1]["perplexity"], 1)
        212.5
        """
        X, dictionary = self._check_input(X, vocab)
        if X.shape[1] == 0:
            raise ValueError("cannot fit LDA on an empty vocabulary")
        self._init_state(X.shape[1], dictionary)
        with _numba_threads(self.n_jobs):
            self._train(X, self.passes, warn_few_updates=True)
        return self

    def partial_fit(self, X: CorpusLike, y: None = None, *, vocab: Dictionary | Sequence[str] | None = None) -> LDA:
        """Make one more pass over ``X``, continuing from the current state.

        Use it to train on new documents without starting over, or to train
        on a corpus too large to hold in memory, one piece at a time. On an
        untrained model the first call initialises it.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts. Must use the same vocabulary (the same columns) as
            the earlier training data.
        y : None
            Ignored. Present for compatibility with scikit-learn.
        vocab : Dictionary or list of str, optional
            Vocabulary of the columns of ``X``. Used only if the model has
            none yet.

        Returns
        -------
        self : LDA
            The updated model.

        Raises
        ------
        ValueError
            If ``X`` has a different number of words than the model.

        Examples
        --------
        >>> lda = LDA(n_topics=10, random_state=42)
        >>> for part in (corpus[:5000], corpus[5000:10000], corpus[10000:]):
        ...     lda.partial_fit(part)
        """
        X, dictionary = self._check_input(X, vocab)
        if not hasattr(self, "_sstats_t"):
            self._init_state(X.shape[1], dictionary)
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} words, the model was trained with {self.n_features_in_}")
        elif dictionary is not None and self.dictionary_ is None:
            self.dictionary_ = dictionary
        with _numba_threads(self.n_jobs):
            self._train(X, 1)
        return self

    def fit_transform(self, X: CorpusLike, y: None = None, *, vocab: Dictionary | Sequence[str] | None = None) -> np.ndarray:
        """Train the model and return the topic mixture of each training document.

        Same as ``fit(X).transform(X)``.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts.
        y : None
            Ignored. Present for compatibility with scikit-learn.
        vocab : Dictionary or list of str, optional
            Vocabulary of the columns of ``X``.

        Returns
        -------
        theta : ndarray of shape (n_docs, n_topics)
            Topic proportions. Each row sums to 1.
        """
        return self.fit(X, vocab=vocab).transform(X)

    def _rho(self, pass_: int, chunksize: int) -> float:
        """Learning rate of the next update."""
        if self.schedule == "per_pass":
            t = pass_ + self._num_updates / chunksize
        else:
            t = self._n_mstep
        return (self.offset + t) ** (-self.decay)

    def _train(self, X: sp.csr_matrix, passes: int, warn_few_updates: bool = False) -> None:
        """Run ``passes`` passes of online variational Bayes over ``X``.

        Each chunk goes through: inference (parallel), approximate bound,
        alpha update, sufficient statistics (parallel) and topic update.
        """
        n_docs, n_words = X.shape
        if n_docs == 0:
            warnings.warn("training called with an empty corpus", RuntimeWarning, stacklevel=3)
            return
        k = self.alpha_.shape[0]
        dtype = self._sstats_t.dtype
        eps = float(np.finfo(dtype).eps)
        chunksize = min(n_docs, self.chunksize)
        self._numdocs += n_docs
        n_tokens = float(X.data.sum())
        bounds = [(a, min(a + chunksize, n_docs)) for a in range(0, n_docs, chunksize)]

        if warn_few_updates and passes * len(bounds) < 10:
            warnings.warn("fewer than 10 updates in total; the model may not converge. "
                          "Consider more passes or a smaller chunksize.", RuntimeWarning, stacklevel=3)

        bar = tqdm(total=passes, desc="Passes", leave=False, disable=not self.verbose)
        try:
            for pass_ in range(passes):
                t0 = time.perf_counter()
                doc_score = 0.0
                diffs = []
                rho = float("nan")
                for a, b in bounds:
                    p0, p1 = X.indptr[a], X.indptr[b]
                    indptr = X.indptr[a:b + 1] - p0
                    indices = X.indices[p0:p1]
                    data = X.data[p0:p1]
                    rho = self._rho(pass_, chunksize)

                    # Inference (E-step), parallel over documents.
                    gamma = self._rng.gamma(100.0, 1.0 / 100.0, (b - a, k)).astype(dtype, copy=False)
                    exp_elogtheta = np.empty(gamma.shape, dtype=np.float64)
                    ctsphi = np.empty(p1 - p0, dtype=np.float64)
                    K.e_step(indptr, indices, data, gamma, self._expelogbeta_t, self.alpha_,
                             self.iterations, self.gamma_threshold, eps, exp_elogtheta, ctsphi)

                    if self.eval_perplexity == "approx":
                        scores = np.empty(b - a, dtype=np.float64)
                        K.doc_bound(indptr, indices, data, gamma, self._elogbeta_t, self.alpha_, scores)
                        doc_score += scores.sum()

                    if self._learn_alpha:
                        self._update_alpha(gamma, rho)

                    # Sufficient statistics for the words of this chunk.
                    words, word_ptr, order, doc_of = K.word_groups(indptr, indices, n_words)
                    local = np.empty((words.shape[0], k), dtype=dtype)
                    K.accumulate_sstats(words, word_ptr, order, doc_of, ctsphi, exp_elogtheta,
                                        self._expelogbeta_t, local)

                    diffs.append(self._m_step(rho, words, local, b - a, extra_pass=pass_ > 0))

                entry = {"pass": len(self.history_) + 1, "topic_diff": diffs[-1], "rho": rho}
                perp = None
                if self.eval_perplexity == "approx":
                    perp = math.exp(-(doc_score + self._topic_bound()) / n_tokens)
                elif self.eval_perplexity == "exact" and ((pass_ + 1) % self.eval_every == 0 or pass_ == passes - 1):
                    perp = math.exp(-self._bound(X) / n_tokens)
                entry["perplexity"] = perp
                entry["seconds"] = time.perf_counter() - t0
                self.history_.append(entry)

                postfix = {"Δ": f"{entry['topic_diff']:.2e}"}
                if perp is not None:
                    postfix = {"perp": f"{perp:.1f}", **postfix}
                bar.set_postfix(postfix, refresh=False)
                bar.update(1)
        finally:
            bar.close()

    def _update_alpha(self, gamma: np.ndarray, rho: float) -> None:
        """Move alpha one Newton step towards the topic weights ``gamma`` of a chunk."""
        n = float(gamma.shape[0])
        g = gamma.astype(np.float64)
        logphat = (psi(g) - psi(g.sum(axis=1))[:, None]).sum(axis=0) / n
        if self._learn_alpha == "symmetric":
            value = _newton_symmetric(float(self.alpha_[0]), g.shape[1], n, float(logphat.sum()), rho)
            self.alpha_ = np.full_like(self.alpha_, value)
        else:
            self.alpha_ = _newton_dirichlet(self.alpha_, n, logphat, rho).astype(self.alpha_.dtype)

    def _refresh_beta(self, eta: np.ndarray) -> float:
        """Recompute ``E[log beta]`` and its exponential from the sufficient statistics and ``eta``.

        Parameters
        ----------
        eta : ndarray of shape (n_words,)
            Prior added to the sufficient statistics to form lambda.

        Returns
        -------
        diff : float
            Mean absolute change of ``E[log beta]``.
        """
        col_sums = self._sstats_t.sum(axis=0, dtype=np.float64) + float(eta.sum(dtype=np.float64))
        row_diff = np.empty(self._sstats_t.shape[0], dtype=np.float64)
        # Flush float32 subnormals to zero (see the kernel); float64 is left as is.
        tiny = float(np.finfo(np.float32).tiny) if self._sstats_t.dtype == np.float32 else 0.0
        K.dirichlet_expectation_rows(self._sstats_t, eta, col_sums, self._elogbeta_t,
                                     self._expelogbeta_t, row_diff, tiny)
        return float(row_diff.sum() / self._sstats_t.size)

    def _m_step(self, rho: float, words: np.ndarray, local: np.ndarray, n_chunk: int, extra_pass: bool) -> float:
        """Blend the statistics of one chunk into the topics, then update eta.

        Parameters
        ----------
        rho : float
            Learning rate of this update.
        words : ndarray of shape (n_unique,)
            Ids of the words that occur in the chunk.
        local : ndarray of shape (n_unique, n_topics)
            Sufficient statistics of the chunk for those words.
        n_chunk : int
            Number of documents in the chunk.
        extra_pass : bool
            True after the first pass; such updates do not advance the
            ``'per_pass'`` schedule.

        Returns
        -------
        diff : float
            Mean absolute change of ``E[log beta]``.
        """
        # Stretch the chunk to the corpus size (Hoffman et al., 2010, eq. 5 and 9).
        # Same as sstats *= 1 - rho; sstats[words] += rho * scale * local, in parallel.
        scale = self._numdocs / n_chunk
        cast = self._sstats_t.dtype.type
        K.blend_sstats(self._sstats_t, words, local, cast(1.0 - rho), cast(rho * scale))
        diff = self._refresh_beta(self.eta_)

        if self._learn_eta:
            # E[log beta] averaged over topics is the sufficient statistic for eta.
            logphat = self._elogbeta_t.mean(axis=1, dtype=np.float64)
            self.eta_ = _newton_dirichlet(self.eta_, float(self.alpha_.shape[0]), logphat, rho
                                          ).astype(self.eta_.dtype)
        if not extra_pass:
            self._num_updates += n_chunk
        self._n_mstep += 1

        # ghulda 1.x and 2.0.x drew rand(n_topics) from the training stream after every
        # update when n_topics > 5. The values are unused, but drawing them keeps
        # the random stream aligned, so the same seed gives the same model as 1.x and 2.0.x.
        k = self.alpha_.shape[0]
        if k > 5:
            self._rng.rand(k)
        return diff

    # -- Inference and evaluation -------------------------------------------

    def _inference(self, X: sp.csr_matrix) -> np.ndarray:
        """Return the unnormalised topic weights (gamma) of the documents of ``X``.

        Uses a fixed seed, so the same input always gives the same output.
        """
        dtype = self._sstats_t.dtype
        rng = np.random.RandomState(self._infer_seed)
        gamma = rng.gamma(100.0, 1.0 / 100.0, (X.shape[0], self.alpha_.shape[0])).astype(dtype, copy=False)
        K.infer(X.indptr, X.indices, X.data, gamma, self._expelogbeta_t, self.alpha_,
                self.iterations, self.gamma_threshold, float(np.finfo(dtype).eps))
        return gamma

    def _lambda_t(self) -> np.ndarray:
        """Return lambda transposed, shape (n_words, n_topics)."""
        return self._sstats_t + self.eta_[:, None]

    def _topic_bound(self) -> float:
        """Return the topic part of the bound, ``E[log p(beta | eta)] - E[log q(beta | lambda)]``."""
        lam = self._lambda_t().astype(np.float64)
        elogbeta = psi(lam) - psi(lam.sum(axis=0))[None, :]
        eta = self.eta_.astype(np.float64)[:, None]
        score = np.sum((eta - lam) * elogbeta)
        score += np.sum(gammaln(lam) - gammaln(eta))
        score += np.sum(gammaln(eta.sum()) - gammaln(lam.sum(axis=0)))
        return float(score)

    def _bound(self, X: sp.csr_matrix) -> float:
        """Return the full variational bound of ``X`` (document part plus topic part)."""
        gamma = self._inference(X)
        lam = self._lambda_t().astype(np.float64)
        elogbeta_t = psi(lam) - psi(lam.sum(axis=0))[None, :]
        scores = np.empty(X.shape[0], dtype=np.float64)
        K.doc_bound(X.indptr, X.indices, X.data, gamma, elogbeta_t, self.alpha_, scores)
        return float(scores.sum()) + self._topic_bound()

    def transform(self, X: CorpusLike, *, vocab: Dictionary | Sequence[str] | None = None) -> np.ndarray:
        """Estimate the topic mixture of each document.

        The documents do not need to be the training documents, but they must
        use the same vocabulary. The result is deterministic: the same input
        always gives the same output.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts.
        vocab : Dictionary or list of str, optional
            Ignored; accepted so that ``X`` can be passed like in ``fit``.

        Returns
        -------
        theta : ndarray of shape (n_docs, n_topics)
            Topic proportions. Each row sums to 1.

        Raises
        ------
        RuntimeError
            If the model is not trained.
        ValueError
            If ``X`` has a different number of words than the model.

        See Also
        --------
        get_document_topics : The same for a single document, as a list.

        Examples
        --------
        >>> theta = lda.transform(corpus)
        >>> theta[0].round(2)
        array([0., 0., 1., 0.])
        >>> theta[0].argmax()        # main topic of the first document
        2
        """
        self._check_fitted()
        X, _ = self._check_input(X, vocab)
        self._check_width(X)
        with _numba_threads(self.n_jobs):
            gamma = self._inference(X)
        return gamma / gamma.sum(axis=1, keepdims=True)

    def score(self, X: CorpusLike, y: None = None) -> float:
        """Return the variational lower bound of the log-likelihood of ``X``.

        Higher is better. The value grows with the size of ``X``; use
        ``perplexity`` to compare corpora of different sizes.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts.
        y : None
            Ignored. Present for compatibility with scikit-learn.

        Returns
        -------
        bound : float
            Lower bound of ``log p(X)``, in nats.

        Raises
        ------
        RuntimeError
            If the model is not trained.
        ValueError
            If ``X`` has a different number of words than the model.
        """
        self._check_fitted()
        X, _ = self._check_input(X)
        self._check_width(X)
        with _numba_threads(self.n_jobs):
            return self._bound(X)

    def perplexity(self, X: CorpusLike) -> float:
        """Return the perplexity of ``X`` under the model.

        Perplexity is ``exp(-bound / n_tokens)``, where ``bound`` is the value
        of ``score(X)`` and ``n_tokens`` the total word count of ``X``. Lower
        is better. Roughly, it is the number of words the model hesitates
        between when it predicts each word.

        Parameters
        ----------
        X : Corpus, sparse matrix of shape (n_docs, n_words) or list
            Word counts.

        Returns
        -------
        perplexity : float
            A positive number. Lower is better.

        Raises
        ------
        RuntimeError
            If the model is not trained.
        ValueError
            If ``X`` has a different number of words than the model.

        See Also
        --------
        score : The bound itself.

        Examples
        --------
        >>> round(lda.perplexity(corpus), 1)
        198.2
        """
        self._check_fitted()
        X, _ = self._check_input(X)
        return math.exp(-self.score(X) / float(X.data.sum()))

    # -- Topics -------------------------------------------------------------

    @property
    def components_(self) -> np.ndarray:
        """Variational topic-word parameters (lambda), shape (n_topics, n_words)."""
        self._check_fitted()
        return self._lambda_t().T

    def get_topics(self) -> np.ndarray:
        """Return the word distribution of each topic.

        Returns
        -------
        topics : ndarray of shape (n_topics, n_words)
            Row ``k`` is the probability of each word in topic ``k``. Each row
            sums to 1.
        """
        lam = self.components_
        return lam / lam.sum(axis=1, keepdims=True)

    def _word(self, i: int):
        """Return the token of id ``i``, or the id itself when there is no vocabulary."""
        return self.dictionary_[i] if self.dictionary_ is not None else int(i)

    def top_word_ids(self, n: int = 10) -> np.ndarray:
        """Return the ids of the most probable words of each topic.

        Parameters
        ----------
        n : int, default=10
            Number of words per topic.

        Returns
        -------
        ids : ndarray of shape (n_topics, n)
            Word ids, most probable first.
        """
        return np.argsort(-self.components_, axis=1, kind="stable")[:, :n]

    def top_words(self, n: int = 10, topic: int | None = None) -> list:
        """Return the most probable words of each topic, with their probabilities.

        Parameters
        ----------
        n : int, default=10
            Number of words per topic.
        topic : int, optional
            Return only this topic.

        Returns
        -------
        words : list
            For each topic, a list of ``(word, probability)`` pairs, most
            probable first. With ``topic``, only that topic's list. Words are
            tokens when the model has a vocabulary and ids otherwise.

        Examples
        --------
        >>> lda.top_words(3)[:2]
        [[('inflation', 0.02967676948002876), ('fall', 0.027798343645350707), ('interest_rate', 0.024801770422076777)],
         [('hospital', 0.03861769506148703), ('open', 0.026896942762600122), ('patient', 0.02664631905693914)]]
        >>> lda.top_words(3, topic=2)
        [('team', 0.04869246402263495), ('league', 0.029944040469878377), ('fan', 0.029287050416610432)]
        """
        topics = self.get_topics()
        ids = np.argsort(-topics, axis=1, kind="stable")[:, :n]
        out = [[(self._word(i), float(topics[t, i])) for i in ids[t]] for t in range(topics.shape[0])]
        return out if topic is None else out[topic]

    def print_topics(self, n: int = 10) -> None:
        """Print the most probable words of each topic, one topic per line.

        Parameters
        ----------
        n : int, default=10
            Number of words per topic.

        Examples
        --------
        >>> lda.print_topics(3)
          0: 0.030*inflation + 0.028*fall + 0.025*interest_rate
          1: 0.039*hospital + 0.027*open + 0.027*patient
          2: 0.049*team + 0.030*league + 0.029*fan
          3: 0.065*student + 0.054*school + 0.049*teacher
        """
        for t, words in enumerate(self.top_words(n)):
            print(f"{t:>3}: " + " + ".join(f"{p:.3f}*{w}" for w, p in words))

    def get_document_topics(self, doc: Sequence[str] | Sequence[tuple[int, float]],
                            minimum_probability: float = 0.01) -> list[tuple[int, float]]:
        """Estimate the topic mixture of a single document.

        Parameters
        ----------
        doc : list of str or list of (int, float)
            The document, as tokens (the model needs a vocabulary) or as a bag
            of words ``[(word_id, count), ...]``. Unknown tokens are ignored.
        minimum_probability : float, default=0.01
            Topics below this probability are left out.

        Returns
        -------
        topics : list of (int, float)
            ``(topic, probability)`` pairs in topic order.

        Raises
        ------
        ValueError
            If ``doc`` is a list of tokens and the model has no vocabulary.

        See Also
        --------
        transform : The same for many documents, as a matrix.

        Examples
        --------
        >>> lda.get_document_topics(["hospital", "open", "place", "doctor", "nurse"])
        [(1, 0.9950134430578753)]
        """
        self._check_fitted()
        if doc and isinstance(doc[0], str):
            if self.dictionary_ is None:
                raise ValueError("the model has no vocabulary; pass a bag of words instead")
            doc = self.dictionary_.doc2bow(doc)
        X = Corpus.from_bow([doc], n_words=self.n_features_in_).matrix
        theta = self.transform(X)[0]
        return [(t, float(p)) for t, p in enumerate(theta) if p >= minimum_probability]

    def coherence(self, measure: str = "c_npmi", *, texts: Sequence[Sequence[str]] | None = None,
                  corpus: CorpusLike | None = None, topn: int = 20,
                  window_size: int | None = None, per_topic: bool = False) -> float | np.ndarray:
        """Score the topics with a coherence measure.

        Shortcut for ``ghulda.coherence(self, ...)``, using the model's
        ``n_jobs``. See that function for a description of each measure.

        Parameters
        ----------
        measure : {'c_npmi', 'c_uci', 'c_p', 'u_mass', 'c_v'}, default='c_npmi'
            Coherence measure.
        texts : list of list of str, optional
            Tokenised documents. Required by every measure except
            ``'u_mass'``.
        corpus : Corpus or sparse matrix, optional
            Word counts. Used by ``'u_mass'``.
        topn : int, default=20
            Number of top words per topic to score.
        window_size : int, optional
            Size of the sliding window. Defaults to 10 for ``'c_npmi'`` and
            ``'c_uci'``, 70 for ``'c_p'`` and 110 for ``'c_v'``.
        per_topic : bool, default=False
            Return one value per topic instead of their mean.

        Returns
        -------
        coherence : float or ndarray of shape (n_topics,)
            Mean coherence, or one value per topic. Higher is better.

        Examples
        --------
        >>> round(lda.coherence(texts=docs, topn=10), 3)
        0.055
        >>> lda.coherence("u_mass", corpus=corpus, per_topic=True).round(2)
        array([-10.93, -10.35,  -9.65, -10.5 ])
        """
        from .coherence import coherence
        return coherence(self, measure=measure, texts=texts, corpus=corpus, topn=topn,
                         window_size=window_size, per_topic=per_topic, n_jobs=self.n_jobs)

    def topic_diversity(self, topn: int = 25) -> float:
        """Return the fraction of distinct words among the top words of all topics.

        Shortcut for ``ghulda.topic_diversity(self, topn=topn)``.

        Parameters
        ----------
        topn : int, default=25
            Number of top words per topic.

        Returns
        -------
        diversity : float
            Between ``1 / n_topics`` (every topic has the same top words) and
            1 (no word is shared).
        """
        from .diversity import topic_diversity
        return topic_diversity(self, topn=topn)

    # -- Persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the trained model to a ``.npz`` file.

        The file holds numpy arrays and JSON metadata (parameters, vocabulary,
        history and the state of the random generator). It uses no pickle, so
        it is safe to open files from other people. ``partial_fit`` after
        ``load`` continues exactly as the original model would have.

        Parameters
        ----------
        path : str
            Destination file. numpy adds ``.npz`` if the name lacks it.

        Raises
        ------
        RuntimeError
            If the model is not trained.

        See Also
        --------
        load : Read the file back.

        Examples
        --------
        >>> lda.save("model.npz")
        >>> lda = LDA.load("model.npz")
        """
        self._check_fitted()
        params = self.get_params()
        params["dtype"] = np.dtype(self.dtype).name
        rs = params["random_state"]
        params["random_state"] = int(rs) if isinstance(rs, Integral) else None
        for name in ("alpha", "eta"):
            if not isinstance(params[name], (str, Real)):
                params[name] = np.asarray(params[name], dtype=np.float64).tolist()
            elif isinstance(params[name], Real):
                params[name] = float(params[name])
        rng_state = self._rng.get_state()
        meta = {
            "format": _FORMAT_VERSION,
            "params": params,
            "learn_alpha": self._learn_alpha,
            "learn_eta": self._learn_eta,
            "numdocs": self._numdocs,
            "num_updates": self._num_updates,
            "n_mstep": self._n_mstep,
            "infer_seed": self._infer_seed,
            "rng": [rng_state[0], int(rng_state[2]), int(rng_state[3]), float(rng_state[4])],
            "history": self.history_,
            "vocab": self.dictionary_.id2token if self.dictionary_ is not None else None,
        }
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(meta, ensure_ascii=False)),
            sstats_t=self._sstats_t,
            elogbeta_t=self._elogbeta_t,
            expelogbeta_t=self._expelogbeta_t,
            alpha=self.alpha_,
            eta=self.eta_,
            rng_keys=rng_state[1],
        )

    @classmethod
    def load(cls, path: str) -> LDA:
        """Load a model saved with ``save``.

        Parameters
        ----------
        path : str
            File written by ``save``.

        Returns
        -------
        model : LDA
            The model, ready for ``transform`` or more training.

        Raises
        ------
        ValueError
            If the file was written by an incompatible version of ghulda.
        """
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            if meta.get("format") != _FORMAT_VERSION:
                raise ValueError(f"unsupported file format {meta.get('format')}")
            params = meta["params"]
            params["dtype"] = np.dtype(params["dtype"])
            model = cls(**params)
            model._sstats_t = np.ascontiguousarray(f["sstats_t"])
            model._elogbeta_t = np.ascontiguousarray(f["elogbeta_t"])
            # Stored rather than recomputed: np.exp and the exp of the numba
            # kernels can differ in the last bit on some platforms.
            model._expelogbeta_t = np.ascontiguousarray(f["expelogbeta_t"])
            model.alpha_ = f["alpha"]
            model.eta_ = f["eta"]
            rng_keys = f["rng_keys"]
        model._learn_alpha = meta["learn_alpha"]
        model._learn_eta = meta["learn_eta"]
        model._numdocs = meta["numdocs"]
        model._num_updates = meta["num_updates"]
        model._n_mstep = meta["n_mstep"]
        model._infer_seed = meta["infer_seed"]
        name, pos, has_gauss, cached = meta["rng"]
        model._rng = np.random.RandomState()
        model._rng.set_state((name, rng_keys, pos, has_gauss, cached))
        model.history_ = meta["history"]
        model.n_features_in_ = model._sstats_t.shape[0]
        model.dictionary_ = Dictionary.from_tokens(meta["vocab"]) if meta["vocab"] is not None else None
        return model


def _same(a, b) -> bool:
    """Return True if two parameter values are equal and of the same type."""
    try:
        return bool(a == b) and type(a) is type(b)
    except Exception:
        return False
