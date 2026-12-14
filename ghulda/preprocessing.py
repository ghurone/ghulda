"""Tokenisation of raw texts with spaCy: lemmas filtered by part of speech."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

from tqdm.auto import tqdm

__all__ = ["Tokenizer", "strip_accents"]

_DEFAULT_CLASSES = ("PROPN", "NOUN", "ADJ", "VERB")
_DEFAULT_EXCLUDE = ("parser", "ner")


def strip_accents(text: str) -> str:
    """Remove accents and other diacritics from a string.

    Parameters
    ----------
    text : str
        Any string.

    Returns
    -------
    text : str
        The same string without diacritics.

    Examples
    --------
    >>> strip_accents("café naïve résumé")
    'cafe naive resume'
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


class Tokenizer:
    """Tokenizer that turns raw texts into lists of lemmas.

    Each text goes through a spaCy pipeline. A token is kept when its part of
    speech is in ``classes``, it has at least ``min_len`` characters, and it
    contains only letters (hyphens allowed). The kept token is the lemma (or
    the word as written, with ``lemma=False``) in lower case.

    Requires spaCy and a spaCy model, for example
    ``python -m spacy download pt_core_news_lg`` (the default) or
    ``python -m spacy download en_core_web_lg``.

    Parameters
    ----------
    lang : str, default='pt_core_news_lg'
        Name of the spaCy model to load.
    exclude : list of str, optional
        Pipeline components that are not loaded at all, which saves memory
        and time. Defaults to ``['parser', 'ner']``. The lemmatizer is added
        automatically when ``lemma=False``. Do not exclude the components
        that assign parts of speech: ``morphologizer`` in the Portuguese
        models, ``tagger`` and ``attribute_ruler`` in the English ones.
    classes : tuple of str, optional
        Universal POS tags to keep. Defaults to
        ``('PROPN', 'NOUN', 'ADJ', 'VERB')``: proper nouns, nouns, adjectives
        and verbs. Add ``'ADV'`` to keep adverbs, for example.
    lemma : bool, default=True
        Keep the lemma (``studying`` becomes ``study``). With ``False``,
        keep the word as written.
    min_len : int, default=2
        Minimum length of a token, in characters, checked on the word as
        written.
    stopwords : bool, default=False
        Also drop the words spaCy marks as stop words. Most of them are
        already dropped by ``classes``; this mostly removes frequent verbs
        such as ``be``, ``have`` and ``do``.
    extra_stopwords : iterable of str, optional
        Your own words to drop. They are compared with the final token, after
        lemmatisation, lower-casing and accent stripping, and are normalised
        the same way, so ``{'Café'}`` removes ``café``, and also ``cafe``
        when ``strip_accents=True``.
    strip_accents : bool, default=False
        Remove accents from the tokens (``café`` becomes ``cafe``). Useful
        when some texts were typed without accents.
    batch_size : int, default=32
        Number of texts spaCy processes at a time.
    n_process : int, default=-1
        Number of processes spaCy uses. ``-1`` uses all cores. Each process
        loads its own copy of the model.
    verbose : bool, default=True
        Show a progress bar.

    Attributes
    ----------
    nlp : spacy.language.Language
        The loaded spaCy pipeline.

    Raises
    ------
    ValueError
        If the loaded pipeline assigns no part of speech, which would make
        every text come out empty. This happens when ``exclude`` removes
        the components that assign them.

    Examples
    --------
    >>> from ghulda import Tokenizer
    >>> tok = Tokenizer("en_core_web_sm")
    >>> tok.tokenize("The children were studying at the public school in New York.")
    ['child', 'study', 'public', 'school', 'new', 'york']

    Without lemmas, and dropping a word you do not want:

    >>> tok = Tokenizer("en_core_web_sm", lemma=False, extra_stopwords={"school"})
    >>> tok.tokenize("The children were studying at the public school.")
    ['children', 'studying', 'public']

    The lemmas depend on the spaCy model; a larger model may give slightly
    different ones.
    """

    def __init__(
        self,
        lang: str = "pt_core_news_lg",
        exclude: list[str] | None = None,
        classes: tuple[str, ...] | None = None,
        lemma: bool = True,
        min_len: int = 2,
        stopwords: bool = False,
        extra_stopwords: Iterable[str] | None = None,
        strip_accents: bool = False,
        batch_size: int = 32,
        n_process: int = -1,
        verbose: bool = True,
    ) -> None:
        import spacy

        exclude = list(_DEFAULT_EXCLUDE if exclude is None else exclude)
        if not lemma and "lemmatizer" not in exclude:
            exclude.append("lemmatizer")
        self.nlp = spacy.load(lang, exclude=exclude)
        if not any(token.pos_ for token in self.nlp("The house is big. A casa é grande.")):
            raise ValueError(f"the pipeline of {lang!r} assigns no part of speech with "
                             f"exclude={exclude}; keep the components that set them "
                             "(morphologizer, or tagger and attribute_ruler)")

        self.classes = classes or _DEFAULT_CLASSES
        self.lemma = lemma
        self.min_len = min_len
        self.stopwords = stopwords
        self.strip_accents = strip_accents
        self.extra_stopwords = frozenset(self._normalize(w) for w in (extra_stopwords or ()))
        self.batch_size = batch_size
        self.n_process = n_process
        self.verbose = verbose

    def _normalize(self, word: str) -> str:
        """Lower-case a word and, if enabled, strip its accents."""
        word = word.lower()
        return strip_accents(word) if self.strip_accents else word

    def _tokenize_text(self, doc) -> list[str]:
        """Return the tokens kept from a processed spaCy ``Doc``."""
        tokens = []

        for token in doc:
            if (
                token.pos_ in self.classes
                and len(token.orth_) >= self.min_len
                and token.orth_.replace("-", "").isalpha()
                and not (self.stopwords and token.is_stop)
            ):
                word = self._normalize(token.lemma_ if self.lemma else token.orth_)
                if word not in self.extra_stopwords:
                    tokens.append(word)

        return tokens

    def tokenize_texts(self, texts: Iterable[str]) -> list[list[str]]:
        """Tokenise many texts.

        Parameters
        ----------
        texts : iterable of str
            Raw texts. Any iterable works, including a generator that reads a
            large file line by line; the progress bar shows a total only when
            ``texts`` has a length.

        Returns
        -------
        docs : list of list of str
            One list of tokens per text, in the same order.

        Examples
        --------
        >>> docs = tok.tokenize_texts(df["text"])

        Reading a large file without loading it into memory:

        >>> with open("news.txt", encoding="utf-8") as f:
        ...     docs = tok.tokenize_texts(line.strip() for line in f)
        """
        total = len(texts) if hasattr(texts, "__len__") else None
        docs = self.nlp.pipe(texts, batch_size=self.batch_size, n_process=self.n_process)
        return [
            self._tokenize_text(doc)
            for doc in tqdm(docs, total=total, desc="Tokens", disable=not self.verbose)
        ]

    def tokenize(self, text: str) -> list[str]:
        """Tokenise a single text.

        Parameters
        ----------
        text : str
            Raw text.

        Returns
        -------
        tokens : list of str
            The kept tokens, in order.
        """
        return self._tokenize_text(self.nlp(text))
