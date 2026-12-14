"""Topic diversity: how different the topics are from each other."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import LDA

__all__ = ["topic_diversity"]


def topic_diversity(model: LDA | None = None, *, topics: Sequence[Sequence] | None = None, topn: int = 25) -> float:
    """Return the fraction of distinct words among the top words of all topics.

    Coherence looks at each topic alone and cannot see that two topics are
    the same. Diversity looks at all of them together: with ``K`` topics and
    ``topn`` words each, it is the number of distinct words divided by
    ``K * topn`` (Dieng, Ruiz & Blei, 2020).

    Parameters
    ----------
    model : LDA, optional
        Trained model. Its ``topn`` most probable words per topic are used.
    topics : list of list of str or list of list of int, optional
        Topics given as words or ids, instead of ``model``.
    topn : int, default=25
        Number of top words per topic.

    Returns
    -------
    diversity : float
        Between ``1 / K`` (every topic has the same top words) and 1 (no word
        appears in two topics). Higher means less redundant topics.

    Raises
    ------
    ValueError
        If neither ``model`` nor ``topics`` is given, or ``topn`` is not
        positive.

    See Also
    --------
    ghulda.coherence : Quality of each topic on its own.

    Notes
    -----
    A low diversity usually means too many topics for the corpus: some of
    them repeat the same words. Look at it together with coherence, which
    can favour models with many similar, coherent topics.

    References
    ----------
    Dieng, A. B., Ruiz, F. J. R. and Blei, D. M. (2020). Topic Modeling in
    Embedding Spaces. Transactions of the Association for Computational
    Linguistics, 8, 439-453. doi:10.1162/tacl_a_00325.

    Examples
    --------
    >>> from ghulda import topic_diversity
    >>> topic_diversity(topics=[["team", "goal"], ["team", "inflation"]], topn=2)
    0.75
    """
    if topn < 1:
        raise ValueError("topn must be positive")
    if topics is None:
        if model is None:
            raise ValueError("pass a fitted model or topics=")
        topics = model.top_word_ids(topn)
    topics = [list(t)[:topn] for t in topics]
    total = sum(len(t) for t in topics)
    if total == 0:
        raise ValueError("the topics have no words")
    return len({w for t in topics for w in t}) / total
