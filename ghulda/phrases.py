"""Detection of multi-word expressions (collocations) such as ``central_bank``."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import pairwise
from numbers import Integral, Real

from tqdm.auto import tqdm

__all__ = ["Phrases"]


def _default_score(count_a, count_b, count_ab, len_vocab, min_count, corpus_word_count):
    """Score a pair with the formula of Mikolov et al. (2013), scaled by the vocabulary size.

    Mikolov et al. define ``(count_ab - delta) / (count_a * count_b)``, where
    ``delta`` discounts rare pairs; here ``delta = min_count``, and the result
    is multiplied by ``len_vocab`` (distinct words plus distinct pairs) to
    bring thresholds to a convenient scale. The scale still grows with the
    corpus, so thresholds depend on it.
    """
    denom = count_a * count_b
    if denom == 0:
        return -math.inf
    return (count_ab - min_count) / denom * len_vocab


def _npmi_score(count_a, count_b, count_ab, len_vocab, min_count, corpus_word_count):
    """Score a pair with normalised pointwise mutual information (Bouma, 2009).

    The result is in [-1, 1] whatever the corpus size. Pairs seen fewer than
    ``min_count`` times score ``-inf``.
    """
    if count_ab < min_count:
        return -math.inf
    n = float(corpus_word_count)
    pab = count_ab / n
    if pab >= 1.0:
        return -math.inf
    return math.log(pab / ((count_a / n) * (count_b / n))) / -math.log(pab)


_SCORERS = {"default": _default_score, "npmi": _npmi_score}


def _as_list(doc: Sequence[str]) -> list[str] | tuple[str, ...]:
    """Return ``doc`` as a list or tuple, so it can be sliced and read twice."""
    return doc if isinstance(doc, (list, tuple)) else list(doc)


class _Layer:
    """Counts of one pass of ``Phrases``.

    Attributes
    ----------
    word_counts : collections.Counter
        Occurrences of each token seen in this pass.
    phrase_counts : collections.Counter
        Occurrences of each candidate phrase, keyed by a tuple of its tokens.
    corpus_word_count : int
        Total number of tokens counted, connector words included.
    """

    def __init__(self) -> None:
        self.word_counts: Counter = Counter()
        self.phrase_counts: Counter = Counter()
        self.corpus_word_count = 0


class Phrases:
    """Detector of frequent multi-word expressions.

    ``fit`` counts every word and every pair of consecutive words. A pair
    becomes a phrase when its score is above ``threshold``. ``transform``
    then joins the words of each phrase with ``delimiter``, so that
    ``central bank`` can be treated as a single token, ``central_bank``.

    Expressions longer than two words come from more passes, as described by
    Mikolov et al. (2013): "we run 2-4 passes over the training data with
    decreasing threshold value, allowing longer phrases that consists of
    several words to be formed". With ``max_words=3``, a second pass counts
    pairs in the output of the first, so ``gross_domestic`` and ``product``
    can become ``gross_domestic_product``.

    Parameters
    ----------
    min_count : int, default=5
        Pairs seen fewer times than this are never phrases.
    threshold : float or list of float, default=10.0
        Minimum score for a pair to become a phrase. Higher values give fewer
        phrases. A single number is used in every pass; a list gives one
        value per pass (``max_words - 1`` values), for example decreasing
        ones as in Mikolov et al. (2013). The useful range depends on
        ``scoring``.
    scoring : {'default', 'npmi'}, default='default'
        Score formula.

        - ``'default'``: the score of Mikolov et al. (2013),
          ``(count(a, b) - delta) / (count(a) * count(b))``, with
          ``delta = min_count``, multiplied by the vocabulary size (distinct
          words plus distinct pairs) to bring it to a convenient scale. The
          scale grows with the corpus, so a good threshold depends on it.
          Must be positive.
        - ``'npmi'``: normalised pointwise mutual information (Bouma, 2009),
          always in [-1, 1]. A threshold between 0.3 and 0.5 is a good start.
    max_words : int, default=2
        Maximum number of words in a phrase, not counting connector words
        (``bank_of_england`` has two).
        ``2`` gives bigrams in one pass; ``3`` adds a second pass for
        trigrams, and so on. A phrase never grows beyond this size, even when
        two phrases stand side by side.
    delimiter : str, default='_'
        String placed between the words of a phrase.
    connector_words : iterable of str, default=()
        Words that may sit inside a phrase but never start or end one. With
        ``{'of'}``, ``bank of england`` can become ``bank_of_england``, while
        ``of`` alone is never joined to its neighbours.
    mode : {'append', 'merge'}, default='append'
        What ``transform`` does with the phrases it finds.

        - ``'append'``: keep every original token and add the phrases at the
          end of the document, so ``['central', 'bank', 'raise']`` becomes
          ``['central', 'bank', 'raise', 'central_bank']``. With more than
          one pass, the phrases of every pass are added.
        - ``'merge'``: replace the words with the phrase, giving
          ``['central_bank', 'raise']``.
    verbose : bool, default=False
        Show a progress bar while counting.

    Attributes
    ----------
    layers : list
        The counts of each pass. Each item has ``word_counts``,
        ``phrase_counts`` and ``corpus_word_count``.
    word_counts : collections.Counter
        Occurrences of each word (first pass).
    phrase_counts : collections.Counter
        Occurrences of each candidate pair, keyed by a tuple of its words
        (first pass).
    corpus_word_count : int
        Total number of words counted, connector words included (first pass).

    Raises
    ------
    ValueError
        If ``min_count`` is less than 1, ``max_words`` is less than 2, a
        threshold is out of range for ``scoring``, a list of thresholds does
        not have ``max_words - 1`` values, or ``scoring`` or ``mode`` is
        unknown.

    References
    ----------
    Mikolov, T., Sutskever, I., Chen, K., Corrado, G. and Dean, J. (2013).
    Distributed Representations of Words and Phrases and their
    Compositionality. In Advances in Neural Information Processing Systems 26.

    Bouma, G. (2009). Normalized (pointwise) mutual information in collocation
    extraction. In From Form to Meaning: Processing Texts Automatically,
    Proceedings of the Biennial GSCL Conference 2009, 31-40.

    Examples
    --------
    With the tokenised texts of the tutorial:

    >>> phrases = Phrases(min_count=3, threshold=0.6, scoring="npmi").fit(docs)
    >>> phrases.transform([["central", "bank", "raise"]])
    [['central', 'bank', 'raise', 'central_bank']]
    >>> phrases.transform([["central", "bank", "raise"]], mode="merge")
    [['central_bank', 'raise']]

    Up to three words, with a second pass:

    >>> phrases = Phrases(min_count=3, threshold=0.6, scoring="npmi", max_words=3).fit(docs)
    >>> phrases.transform_doc(["gross", "domestic", "product", "grow"], mode="merge")
    ['gross_domestic_product', 'grow']
    >>> phrases.transform_doc(["gross", "domestic", "product", "grow"])
    ['gross', 'domestic', 'product', 'grow', 'gross_domestic', 'gross_domestic_product']
    """

    def __init__(self,
                 min_count: int = 5,
                 threshold: float | Sequence[float] = 10.0,
                 scoring: str = "default",
                 max_words: int = 2,
                 delimiter: str = "_",
                 connector_words: Iterable[str] = (),
                 mode: str = "append",
                 verbose: bool = False) -> None:
        if min_count <= 0:
            raise ValueError("min_count must be at least 1")
        if scoring not in _SCORERS:
            raise ValueError(f"scoring must be one of {sorted(_SCORERS)}, got {scoring!r}")
        if isinstance(max_words, bool) or not isinstance(max_words, Integral) or max_words < 2:
            raise ValueError("max_words must be an integer of at least 2")
        if mode not in ("append", "merge"):
            raise ValueError(f"mode must be 'append' or 'merge', got {mode!r}")
        self.min_count = min_count
        self.threshold = threshold
        self.scoring = scoring
        self.max_words = int(max_words)
        self.thresholds = self._check_thresholds(threshold, scoring, self.max_words - 1)
        self.delimiter = delimiter
        self.connector_words = frozenset(connector_words)
        self.mode = mode
        self.verbose = verbose
        self.layers: list[_Layer] = []
        self._tables: dict = {}

    @staticmethod
    def _check_thresholds(threshold, scoring: str, n_passes: int) -> list[float]:
        """Return one threshold per pass, validated for ``scoring``."""
        if isinstance(threshold, Real):
            values = [float(threshold)] * n_passes
        else:
            values = [float(t) for t in threshold]
            if len(values) != n_passes:
                raise ValueError(f"threshold has {len(values)} values; max_words={n_passes + 1} "
                                 f"needs {n_passes} (one per pass)")
        for t in values:
            if scoring == "default" and t <= 0:
                raise ValueError("threshold must be positive for scoring='default'")
            if scoring == "npmi" and not -1 <= t <= 1:
                raise ValueError("threshold must be in [-1, 1] for scoring='npmi'")
        return values

    # -- First-pass counts, kept as attributes for convenience -----------------

    @property
    def word_counts(self) -> Counter:
        """Occurrences of each word in the first pass."""
        return self.layers[0].word_counts if self.layers else Counter()

    @property
    def phrase_counts(self) -> Counter:
        """Occurrences of each candidate pair in the first pass."""
        return self.layers[0].phrase_counts if self.layers else Counter()

    @property
    def corpus_word_count(self) -> int:
        """Number of words counted in the first pass."""
        return self.layers[0].corpus_word_count if self.layers else 0

    # -- Counting -------------------------------------------------------------

    def fit(self, documents: Iterable[Sequence[str]]) -> Phrases:
        """Count words and candidate phrases, pass by pass.

        Previous counts are discarded. Each pass after the first counts the
        output of the previous one.

        Parameters
        ----------
        documents : iterable of list of str
            Tokenised documents. With ``max_words`` above 2 they are read
            once per pass, so a generator is turned into a list first.

        Returns
        -------
        self : Phrases
            The same instance, so calls can be chained.
        """
        n_passes = self.max_words - 1
        if n_passes > 1:
            documents = list(documents)
        self.layers = []
        self._tables = {}
        current = None
        for level in range(n_passes):
            layer = _Layer()
            source = ((_as_list(doc), None) for doc in documents) if level == 0 else current
            desc = "Phrases" if n_passes == 1 else f"Phrases (pass {level + 1}/{n_passes})"
            it = tqdm(source, desc=desc, total=len(documents) if n_passes > 1 else None) \
                if self.verbose else source
            kept = [] if level < n_passes - 1 else None
            for tokens, sizes in it:
                self._count(layer, tokens, sizes)
                if kept is not None:
                    kept.append((tokens, sizes))
            self.layers.append(layer)
            if level < n_passes - 1:
                current = [self._analyze(level, tokens, sizes)[:2] for tokens, sizes in kept]
        return self

    def partial_fit(self, documents: Iterable[Sequence[str]]) -> Phrases:
        """Add the counts of more documents to the current ones.

        Only available with ``max_words=2``. With more passes, the counts of
        a later pass depend on the phrases found by the earlier ones, which
        change as documents are added, so the result would differ from
        ``fit`` on all documents at once.

        Parameters
        ----------
        documents : iterable of list of str
            Tokenised documents.

        Returns
        -------
        self : Phrases
            The same instance.

        Raises
        ------
        ValueError
            If ``max_words`` is greater than 2.
        """
        if self.max_words > 2:
            raise ValueError("partial_fit is only available with max_words=2; "
                             "use fit on all the documents")
        if not self.layers:
            self.layers = [_Layer()]
        self._tables = {}
        layer = self.layers[0]
        it = tqdm(documents, desc="Phrases") if self.verbose else documents
        for doc in it:
            self._count(layer, _as_list(doc))
        return self

    def _count(self, layer: _Layer, tokens: Sequence[str], sizes: Sequence[int] | None = None) -> None:
        """Add the tokens and candidate phrases of one document to ``layer``.

        Parameters
        ----------
        layer : _Layer
            Counts to add to.
        tokens : list of str
            Tokens of the document.
        sizes : list of int, optional
            Number of words in each token, connector words not counted;
            ``None`` means one word each, as in the first pass. Candidates
            longer than ``max_words`` words are not counted.
        """
        layer.corpus_word_count += len(tokens)
        words, phrases = layer.word_counts, layer.phrase_counts
        connectors = self.connector_words
        max_words = self.max_words
        if not connectors:
            # Counter.update loops in C, several times faster than a Python loop.
            words.update(tokens)
            if sizes is None:
                phrases.update(pairwise(tokens))     # two single words always fit
            else:
                phrases.update((a, b) for a, b, na, nb in zip(tokens, tokens[1:], sizes, sizes[1:])
                               if na + nb <= max_words)
            return
        start = None
        start_size = 0
        between: list[str] = []
        for i, tok in enumerate(tokens):
            n = 1 if sizes is None else sizes[i]
            if tok not in connectors:
                words[tok] += 1
                if start is not None and start_size + n <= max_words:    # connector words do not count
                    phrases[(start, *between, tok)] += 1
                start, start_size, between = tok, n, []
            elif start is not None:
                between.append(tok)

    # -- Scoring --------------------------------------------------------------

    def score(self, *tokens: str, layer: int = 0) -> float | None:
        """Return the score of the phrase made of ``tokens`` in one pass.

        Parameters
        ----------
        *tokens : str
            The tokens of the phrase, in order, connector words included. In
            later passes a token can itself be a phrase, such as
            ``'gross_domestic'``.
        layer : int, default=0
            The pass: 0 for the first one.

        Returns
        -------
        score : float or None
            The score, or ``None`` if the phrase or one of its edge tokens was
            never seen in that pass.

        Examples
        --------
        >>> round(phrases.score("central", "bank"), 2)
        0.86
        >>> phrases.score("central", "airplane") is None     # never seen together
        True
        """
        if layer >= len(self.layers):
            return None
        counts = self.layers[layer]
        count_a = counts.word_counts.get(tokens[0], 0)
        count_b = counts.word_counts.get(tokens[-1], 0)
        count_ab = counts.phrase_counts.get(tuple(tokens), 0)
        if count_a <= 0 or count_b <= 0 or count_ab <= 0:
            return None
        return _SCORERS[self.scoring](
            count_a, count_b, count_ab,
            len(counts.word_counts) + len(counts.phrase_counts),
            self.min_count, counts.corpus_word_count,
        )

    def _accepted(self, level: int) -> dict[tuple[str, ...], str]:
        """Return the phrases of one pass that score above its threshold.

        Scores depend only on the counts, so they are computed once per pass
        and kept until the counts or the scoring settings change.

        Returns
        -------
        accepted : dict of tuple of str to str
            Tokens of each phrase mapped to the phrase joined with
            ``delimiter``.
        """
        key = (self.thresholds[level], self.scoring, self.min_count, self.delimiter)
        cached = self._tables.get(level)
        if cached is not None and cached[0] == key:
            return cached[1]
        counts = self.layers[level]
        word_counts = counts.word_counts
        scorer = _SCORERS[self.scoring]
        len_vocab = len(word_counts) + len(counts.phrase_counts)
        threshold = self.thresholds[level]
        accepted = {}
        for tokens, count_ab in counts.phrase_counts.items():
            count_a = word_counts.get(tokens[0], 0)
            count_b = word_counts.get(tokens[-1], 0)
            if count_a <= 0 or count_b <= 0 or count_ab <= 0:
                continue
            if scorer(count_a, count_b, count_ab, len_vocab, self.min_count,
                      counts.corpus_word_count) > threshold:
                accepted[tokens] = self.delimiter.join(tokens)
        self._tables[level] = (key, accepted)
        return accepted

    def _analyze(self, level: int, tokens: Sequence[str], sizes: Sequence[int] | None = None
                 ) -> tuple[list[str], list[int], list[str]]:
        """Join the phrases of one pass in a document, greedily from left to right.

        Parameters
        ----------
        level : int
            The pass.
        tokens : list of str
            Tokens of the document.
        sizes : list of int, optional
            Number of words in each token, connector words not counted;
            ``None`` means one word each.

        Returns
        -------
        tokens : list of str
            Tokens after joining.
        sizes : list of int
            Number of words in each of them.
        found : list of str
            The phrases formed in this pass, in order.
        """
        accepted = self._accepted(level)
        connectors = self.connector_words
        max_words = self.max_words
        out: list[str] = []
        out_sizes: list[int] = []
        found: list[str] = []
        if not connectors:
            i, n_tokens = 0, len(tokens)
            while i < n_tokens:
                if i + 1 < n_tokens:
                    size = 2 if sizes is None else sizes[i] + sizes[i + 1]
                    joined = accepted.get((tokens[i], tokens[i + 1])) if size <= max_words else None
                    if joined is not None:
                        out.append(joined)
                        out_sizes.append(size)
                        found.append(joined)
                        i += 2
                        continue
                out.append(tokens[i])
                out_sizes.append(1 if sizes is None else sizes[i])
                i += 1
            return out, out_sizes, found

        start = None
        start_size = 0
        between: list[str] = []
        between_sizes: list[int] = []
        for i, tok in enumerate(tokens):
            n = 1 if sizes is None else sizes[i]
            if tok not in connectors:
                if start is not None:
                    size = start_size + n                   # connector words do not count
                    joined = accepted.get((start, *between, tok)) if size <= max_words else None
                    if joined is not None:
                        out.append(joined)
                        out_sizes.append(size)
                        found.append(joined)
                        start, between, between_sizes = None, [], []
                        continue
                    out.append(start)
                    out_sizes.append(start_size)
                    out.extend(between)
                    out_sizes.extend(between_sizes)
                start, start_size, between, between_sizes = tok, n, [], []
            elif start is not None:
                between.append(tok)
                between_sizes.append(n)
            else:
                out.append(tok)
                out_sizes.append(n)
        if start is not None:
            out.append(start)
            out_sizes.append(start_size)
            out.extend(between)
            out_sizes.extend(between_sizes)
        return out, out_sizes, found

    def export_phrases(self) -> dict[str, float]:
        """Return every phrase above the threshold of its pass, with its score.

        Returns
        -------
        phrases : dict of str to float
            Joined phrase mapped to its score, for every pass.

        Examples
        --------
        >>> found = phrases.export_phrases()
        >>> [(p, round(s, 2)) for p, s in sorted(found.items(), key=lambda x: -x[1])[:3]]
        [('football_association', 1.0), ('finance_minister', 1.0), ('gross_domestic', 1.0)]
        """
        out = {}
        for level, counts in enumerate(self.layers):
            for key in counts.phrase_counts:
                s = self.score(*key, layer=level)
                if s is not None and s > self.thresholds[level]:
                    out[self.delimiter.join(key)] = s
        return out

    # -- Applying -------------------------------------------------------------

    def transform_doc(self, doc: Sequence[str], mode: str | None = None) -> list[str]:
        """Apply the phrases to a single document.

        Parameters
        ----------
        doc : list of str
            Tokenised document. It is not modified.
        mode : {'append', 'merge'}, optional
            Overrides the ``mode`` given to the constructor.

        Returns
        -------
        tokens : list of str
            New list of tokens.

        Raises
        ------
        ValueError
            If ``mode`` is unknown.
        """
        mode = mode or self.mode
        if mode not in ("append", "merge"):
            raise ValueError(f"mode must be 'append' or 'merge', got {mode!r}")
        original = list(doc)
        tokens: Sequence[str] = original
        sizes = None
        found: list[str] = []
        for level in range(len(self.layers)):
            tokens, sizes, new = self._analyze(level, tokens, sizes)
            found.extend(new)
        if mode == "merge":
            return list(tokens)
        return original + found

    def transform(self, documents: Iterable[Sequence[str]], mode: str | None = None) -> list[list[str]]:
        """Apply the phrases to every document.

        Parameters
        ----------
        documents : iterable of list of str
            Tokenised documents. They are not modified.
        mode : {'append', 'merge'}, optional
            Overrides the ``mode`` given to the constructor.

        Returns
        -------
        documents : list of list of str
            New lists of tokens.
        """
        return [self.transform_doc(doc, mode) for doc in documents]

    def fit_transform(self, documents: Sequence[Sequence[str]], mode: str | None = None) -> list[list[str]]:
        """Count phrases in ``documents`` and apply them to the same documents.

        Same as ``fit(documents).transform(documents)``. ``documents`` is read
        more than once, so it must be a list, not a generator.

        Parameters
        ----------
        documents : list of list of str
            Tokenised documents. They are not modified.
        mode : {'append', 'merge'}, optional
            Overrides the ``mode`` given to the constructor.

        Returns
        -------
        documents : list of list of str
            New lists of tokens.
        """
        return self.fit(documents).transform(documents, mode)

    def __getitem__(self, doc: Sequence[str]) -> list[str]:
        return self.transform_doc(doc)

    def __repr__(self) -> str:
        return (f"Phrases(min_count={self.min_count}, threshold={self.threshold}, "
                f"scoring={self.scoring!r}, max_words={self.max_words}, mode={self.mode!r}, "
                f"n_words={len(self.word_counts)}, n_candidates={len(self.phrase_counts)})")
