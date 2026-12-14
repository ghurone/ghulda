"""Vocabulary (``Dictionary``) and document-term matrix (``Corpus``)."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from numbers import Integral, Real
from typing import Union

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from tqdm.auto import tqdm

__all__ = ["Dictionary", "Corpus", "CorpusLike"]


class Dictionary:
    """Vocabulary that maps each token to an integer id.

    Besides the mapping, the dictionary counts in how many documents each
    token appears (``dfs``) and how many times it appears in total (``cfs``).
    Those counts drive ``filter_extremes``.

    Ids follow the order in which tokens first appear. Within one document,
    new tokens are numbered in alphabetical order. The same documents
    therefore always produce the same ids.

    Parameters
    ----------
    documents : iterable of list of str, optional
        Tokenised documents to build the vocabulary from. More can be added
        later with ``add_documents``.

    Attributes
    ----------
    token2id : dict of str to int
        Id of each token.
    id2token : list of str
        Token of each id.
    dfs : list of int
        Document frequency: number of documents that contain each token.
    cfs : list of int
        Collection frequency: total number of occurrences of each token.
    num_docs : int
        Number of documents processed.
    num_pos : int
        Number of tokens processed, repeated ones included.
    num_nnz : int
        Sum over documents of the number of distinct tokens in each one.

    See Also
    --------
    Corpus : The matrix produced by ``to_corpus``.

    Examples
    --------
    >>> docs = [["house", "street", "house"], ["street", "car"]]
    >>> dictionary = Dictionary(docs)
    >>> dictionary.token2id
    {'house': 0, 'street': 1, 'car': 2}
    >>> dictionary.dfs
    [1, 2, 1]
    >>> dictionary.doc2bow(["street", "street", "airplane"])
    [(1, 2)]
    """

    def __init__(self, documents: Iterable[Sequence[str]] | None = None) -> None:
        self.token2id: dict[str, int] = {}
        self.id2token: list[str] = []
        self.dfs: list[int] = []
        self.cfs: list[int] = []
        self.num_docs = 0
        self.num_pos = 0
        self.num_nnz = 0
        if documents is not None:
            self.add_documents(documents)

    # -- Building -------------------------------------------------------------

    def add_documents(self, documents: Iterable[Sequence[str]]) -> Dictionary:
        """Add documents to the vocabulary and update the frequencies.

        New tokens get the next free ids. Tokens already known keep theirs.

        Parameters
        ----------
        documents : iterable of list of str
            Tokenised documents.

        Returns
        -------
        self : Dictionary
            The same dictionary, so calls can be chained.
        """
        token2id = self.token2id
        for doc in documents:
            counts = Counter(doc)
            for token in sorted(t for t in counts if t not in token2id):
                token2id[token] = len(self.id2token)
                self.id2token.append(token)
                self.dfs.append(0)
                self.cfs.append(0)
            for token, n in counts.items():
                i = token2id[token]
                self.dfs[i] += 1
                self.cfs[i] += n
            self.num_docs += 1
            self.num_pos += len(doc)
            self.num_nnz += len(counts)
        return self

    def filter_extremes(self,
                        no_below: int | float = 5,
                        no_above: int | float = 0.5,
                        keep_n: int | None = 100_000,
                        keep_tokens: Iterable[str] | None = None) -> Dictionary:
        """Remove tokens that are too rare or too common.

        A token is kept when its document frequency is at least ``no_below``
        and at most ``no_above``. Of those, only the ``keep_n`` most frequent
        stay. Ids are then renumbered from 0, and the surviving tokens keep
        their relative order.

        Both bounds accept two kinds of value. An ``int`` is a number of
        documents; a ``float`` between 0 and 1 is a fraction of the documents.

        Parameters
        ----------
        no_below : int or float, default=5
            Minimum document frequency.

            - ``5``: the token must appear in at least 5 documents.
            - ``0.01``: in at least 1% of the documents (rounded up).
            - ``0``: no minimum.

            Watch the type: ``1.0`` means every document, not one.
        no_above : int or float, default=0.5
            Maximum document frequency.

            - ``0.5``: the token may appear in at most 50% of the documents
              (rounded down).
            - ``1000``: in at most 1000 documents.
            - ``1.0``: no maximum.

            Watch the type: ``1`` means one document, not 100%.
        keep_n : int or None, default=100000
            Keep at most this many tokens, the most frequent first. ``None``
            keeps all tokens that pass the two bounds.
        keep_tokens : iterable of str, optional
            Tokens that are always kept, whatever their frequency.

        Returns
        -------
        self : Dictionary
            The same dictionary, filtered.

        Raises
        ------
        TypeError
            If a bound is not a number (``bool`` is rejected too).
        ValueError
            If a bound is negative, or a float bound is greater than 1.

        Notes
        -----
        A corpus built before filtering still uses the old ids. Call
        ``to_corpus`` again after filtering.

        Examples
        --------
        Keep words that appear in 1% to 50% of the documents:

        >>> dictionary.filter_extremes(no_below=0.01, no_above=0.5)

        Keep words that appear in 5 to 1000 documents, but never drop "covid":

        >>> dictionary.filter_extremes(no_below=5, no_above=1000, keep_tokens=["covid"])
        """
        return self.filter_tokens(good_ids=self._extreme_ids(no_below, no_above, keep_n, keep_tokens))

    def _extreme_ids(self, no_below, no_above, keep_n, keep_tokens) -> list[int]:
        """Return, in increasing order, the ids that ``filter_extremes`` would keep.

        Takes the same parameters as ``filter_extremes`` and leaves the
        dictionary unchanged.
        """
        min_df = self._doc_count(no_below, "no_below", math.ceil)
        max_df = self._doc_count(no_above, "no_above", math.floor)

        keep = {self.token2id[t] for t in (keep_tokens or ()) if t in self.token2id}
        good = [i for i, df in enumerate(self.dfs) if min_df <= df <= max_df or i in keep]
        good.sort(key=lambda i: self.num_docs if i in keep else self.dfs[i], reverse=True)
        if keep_n is not None:
            good = good[:keep_n]
        return sorted(good)

    def _subset(self, ids: Sequence[int]) -> Dictionary:
        """Return a new dictionary with only the tokens ``ids``, renumbered in that order."""
        return Dictionary.from_tokens([self.id2token[i] for i in ids],
                                      dfs=[self.dfs[i] for i in ids],
                                      cfs=[self.cfs[i] for i in ids],
                                      num_docs=self.num_docs, num_pos=self.num_pos,
                                      num_nnz=self.num_nnz)

    def _doc_count(self, value, name: str, rounding) -> int:
        """Convert a bound of ``filter_extremes`` into a number of documents.

        Parameters
        ----------
        value : int or float
            An ``int`` is already a number of documents; a ``float`` in [0, 1]
            is a fraction of ``num_docs``.
        name : str
            Parameter name, used in error messages.
        rounding : callable
            ``math.ceil`` for a lower bound, ``math.floor`` for an upper one.

        Returns
        -------
        count : int
            Number of documents.
        """
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be an int (documents) or a float (fraction)")
        if isinstance(value, Integral):
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
            return int(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"a float {name} is a fraction and must be in [0, 1]; "
                             "use an int for a number of documents")
        # Round first, so that 0.07 * 100 = 7.000000000000001 still means 7.
        return rounding(round(value * self.num_docs, 9))

    def filter_tokens(self,
                      bad_ids: Iterable[int] | None = None,
                      good_ids: Iterable[int] | None = None) -> Dictionary:
        """Remove tokens by id, or keep only some of them.

        Ids are renumbered from 0 afterwards, and the surviving tokens keep
        their relative order.

        Parameters
        ----------
        bad_ids : iterable of int, optional
            Ids to remove.
        good_ids : iterable of int, optional
            Ids to keep; every other id is removed. Applied before
            ``bad_ids`` when both are given.

        Returns
        -------
        self : Dictionary
            The same dictionary, filtered.

        See Also
        --------
        remove_tokens : Remove tokens by name.
        """
        mask = np.ones(len(self), dtype=bool)
        if good_ids is not None:
            mask[:] = False
            mask[list(good_ids)] = True
        if bad_ids is not None:
            mask[list(bad_ids)] = False
        kept = np.flatnonzero(mask)
        self.id2token = [self.id2token[i] for i in kept]
        self.dfs = [self.dfs[i] for i in kept]
        self.cfs = [self.cfs[i] for i in kept]
        self.token2id = {t: i for i, t in enumerate(self.id2token)}
        return self

    def remove_tokens(self, tokens: Iterable[str]) -> Dictionary:
        """Remove tokens by name.

        Tokens that are not in the dictionary are ignored.

        Parameters
        ----------
        tokens : iterable of str
            Tokens to remove.

        Returns
        -------
        self : Dictionary
            The same dictionary, without those tokens.

        Examples
        --------
        >>> dictionary.remove_tokens(["year", "day", "time"])
        """
        return self.filter_tokens(bad_ids=[self.token2id[t] for t in tokens if t in self.token2id])

    # -- Conversion -----------------------------------------------------------

    def doc2idx(self, document: Sequence[str]) -> list[int]:
        """Convert a document into the ids of its tokens, in order.

        Parameters
        ----------
        document : list of str
            Tokenised document.

        Returns
        -------
        ids : list of int
            One id per known token. Unknown tokens are dropped.
        """
        t2i = self.token2id
        return [t2i[t] for t in document if t in t2i]

    def doc2bow(self, document: Sequence[str]) -> list[tuple[int, int]]:
        """Convert a document into a bag of words.

        Parameters
        ----------
        document : list of str
            Tokenised document.

        Returns
        -------
        bow : list of (int, int)
            ``(id, count)`` pairs sorted by id. Unknown tokens are dropped.

        Examples
        --------
        >>> dictionary.doc2bow(["street", "house", "street"])
        [(0, 1), (1, 2)]
        """
        return sorted(Counter(self.doc2idx(document)).items())

    def to_corpus(self, documents: Iterable[Sequence[str]], verbose: bool = False) -> Corpus:
        """Convert tokenised documents into a ``Corpus``.

        This is the usual way to build the input of ``LDA.fit``.

        Parameters
        ----------
        documents : iterable of list of str
            Tokenised documents. Tokens missing from the dictionary are
            dropped.
        verbose : bool, default=False
            Show a progress bar.

        Returns
        -------
        corpus : Corpus
            Word counts, one row per document and one column per token id,
            linked to this dictionary.

        Examples
        --------
        >>> corpus = dictionary.to_corpus(docs)
        >>> corpus
        Corpus(n_docs=120, n_words=265, nnz=1038)
        """
        t2i = self.token2id
        rows: list[int] = []
        cols: list[int] = []
        n_docs = 0
        it = tqdm(documents, desc="Corpus") if verbose else documents
        for d, doc in enumerate(it):
            ids = [t2i[t] for t in doc if t in t2i]
            cols.extend(ids)
            rows.extend([d] * len(ids))
            n_docs = d + 1
        cols_a = np.asarray(cols, dtype=np.int32)
        rows_a = np.asarray(rows, dtype=np.int32)
        X = sp.csr_matrix((np.ones(len(cols_a), dtype=np.float64), (rows_a, cols_a)),
                          shape=(n_docs, len(self)))
        X.sum_duplicates()
        return Corpus(X, self)

    # -- Container protocol ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.id2token)

    def __getitem__(self, token_id: int) -> str:
        return self.id2token[token_id]

    def __contains__(self, token: str) -> bool:
        return token in self.token2id

    def __iter__(self):
        return iter(self.id2token)

    def __repr__(self) -> str:
        return f"Dictionary(n_tokens={len(self)}, num_docs={self.num_docs})"

    # -- Persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the dictionary to a JSON file.

        Parameters
        ----------
        path : str
            Destination file.

        See Also
        --------
        load : Read the file back.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "tokens": self.id2token, "dfs": self.dfs, "cfs": self.cfs,
                "num_docs": self.num_docs, "num_pos": self.num_pos, "num_nnz": self.num_nnz,
            }, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> Dictionary:
        """Load a dictionary saved with ``save``.

        Parameters
        ----------
        path : str
            File written by ``save``.

        Returns
        -------
        dictionary : Dictionary
            The dictionary, with its frequencies.
        """
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        return cls.from_tokens(state["tokens"], dfs=state["dfs"], cfs=state["cfs"],
                               num_docs=state["num_docs"], num_pos=state["num_pos"],
                               num_nnz=state["num_nnz"])

    @classmethod
    def from_tokens(cls, tokens: Sequence[str], **stats) -> Dictionary:
        """Build a dictionary from a list of tokens, where each token's id is its position.

        Parameters
        ----------
        tokens : list of str
            Tokens in id order.
        **stats
            Optional frequencies: ``dfs``, ``cfs``, ``num_docs``, ``num_pos``
            and ``num_nnz``. Missing ones are set to zero.

        Returns
        -------
        dictionary : Dictionary
            The new dictionary.

        Examples
        --------
        >>> Dictionary.from_tokens(["house", "street"]).token2id
        {'house': 0, 'street': 1}
        """
        self = cls()
        self.id2token = list(tokens)
        self.token2id = {t: i for i, t in enumerate(self.id2token)}
        self.dfs = list(stats.get("dfs") or [0] * len(self.id2token))
        self.cfs = list(stats.get("cfs") or [0] * len(self.id2token))
        self.num_docs = stats.get("num_docs", 0)
        self.num_pos = stats.get("num_pos", 0)
        self.num_nnz = stats.get("num_nnz", 0)
        return self


class Corpus:
    """Word counts of a set of documents, together with their vocabulary.

    A ``Corpus`` wraps a ``scipy.sparse`` CSR matrix with one row per
    document and one column per token id. ``LDA`` works on this format
    directly, so nothing is converted during training. Usually you get one
    from ``Dictionary.to_corpus``.

    Parameters
    ----------
    matrix : sparse matrix or array-like of shape (n_docs, n_words)
        Word counts. It is converted to CSR, and duplicate entries are summed.
    dictionary : Dictionary, optional
        Vocabulary of the columns. Its length must equal the number of
        columns.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix of shape (n_docs, n_words)
        The word counts.
    dictionary : Dictionary or None
        The vocabulary.

    Raises
    ------
    ValueError
        If the dictionary and the matrix have different numbers of words.

    Examples
    --------
    With the tokenised texts of the tutorial:

    >>> corpus = dictionary.to_corpus(docs)
    >>> len(corpus), corpus.n_words
    (120, 265)
    >>> corpus[:100]             # first 100 documents, as another Corpus
    Corpus(n_docs=100, n_words=265, nnz=874)
    >>> corpus.matrix            # the underlying sparse matrix
    <Compressed Sparse Row sparse matrix of dtype 'float64'
        with 1038 stored elements and shape (120, 265)>
    """

    def __init__(self, matrix: sp.spmatrix | npt.ArrayLike, dictionary: Dictionary | None = None) -> None:
        X = sp.csr_matrix(matrix)
        if not X.has_canonical_format:
            X = X.copy()
            X.sum_duplicates()
        if dictionary is not None and X.shape[1] != len(dictionary):
            raise ValueError(f"matrix has {X.shape[1]} columns but the dictionary has "
                             f"{len(dictionary)} tokens")
        self.matrix = X
        self.dictionary = dictionary

    @classmethod
    def from_bow(cls, bow: Iterable[Sequence[tuple[int, float]]],
                 dictionary: Dictionary | None = None,
                 n_words: int | None = None) -> Corpus:
        """Build a corpus from a bag of words.

        Parameters
        ----------
        bow : iterable of list of (int, float)
            One list of ``(word_id, count)`` pairs per document.
        dictionary : Dictionary, optional
            Vocabulary of the ids.
        n_words : int, optional
            Number of columns. Defaults to the size of ``dictionary``, or to
            the largest id plus one.

        Returns
        -------
        corpus : Corpus
            The corpus.

        Examples
        --------
        >>> Corpus.from_bow([[(0, 2), (3, 1)], [(1, 1)]])
        Corpus(n_docs=2, n_words=4, nnz=3)
        """
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for doc in bow:
            for i, c in doc:
                indices.append(int(i))
                data.append(float(c))
            indptr.append(len(indices))
        if n_words is None:
            n_words = len(dictionary) if dictionary is not None else (max(indices) + 1 if indices else 0)
        X = sp.csr_matrix((np.asarray(data, dtype=np.float64),
                           np.asarray(indices, dtype=np.int32),
                           np.asarray(indptr, dtype=np.int64)),
                          shape=(len(indptr) - 1, n_words))
        return cls(X, dictionary)

    def to_bow(self) -> list[list[tuple[int, float]]]:
        """Convert the corpus into a bag of words.

        Returns
        -------
        bow : list of list of (int, float)
            One list of ``(word_id, count)`` pairs per document.
        """
        X = self.matrix
        return [list(zip(X.indices[a:b].tolist(), X.data[a:b].tolist()))
                for a, b in zip(X.indptr[:-1], X.indptr[1:])]

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix, ``(n_docs, n_words)``."""
        return self.matrix.shape

    @property
    def n_docs(self) -> int:
        """Number of documents (rows)."""
        return self.matrix.shape[0]

    @property
    def n_words(self) -> int:
        """Number of words in the vocabulary (columns)."""
        return self.matrix.shape[1]

    @property
    def num_tokens(self) -> float:
        """Total number of tokens, the sum of all counts."""
        return float(self.matrix.data.sum())

    def __len__(self) -> int:
        return self.matrix.shape[0]

    def __getitem__(self, idx) -> Corpus:
        if isinstance(idx, (int, np.integer)):
            idx = slice(idx, idx + 1) if idx != -1 else slice(idx, None)
        return Corpus(self.matrix[idx], self.dictionary)

    def __iter__(self):
        X = self.matrix
        for a, b in zip(X.indptr[:-1], X.indptr[1:]):
            yield list(zip(X.indices[a:b].tolist(), X.data[a:b].tolist()))

    def __repr__(self) -> str:
        return (f"Corpus(n_docs={self.n_docs}, n_words={self.n_words}, "
                f"nnz={self.matrix.nnz})")


CorpusLike = Union[Corpus, sp.spmatrix, Sequence[Sequence[tuple[int, float]]]]
"""Word counts in any form accepted by ``LDA``: a ``Corpus``, a sparse matrix
of shape (n_docs, n_words) or a bag of words."""
