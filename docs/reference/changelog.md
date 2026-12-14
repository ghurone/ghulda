# Changelog

## 2.0.0 (unreleased)

A rewrite of the library with no dependency on gensim. The reasons for the
main changes are in [Design decisions](../explanation/design-decisions.md).

### New

- `LDA`: online variational Bayes trained in parallel threads with numba,
  with an API in the style of scikit-learn (`fit`, `partial_fit`,
  `transform`, `score`, `perplexity`, `save`, `load`). The priors can be
  learned (`alpha="auto"`, `eta="auto"`, `learn_alpha="symmetric"`), and
  the result does not depend on the number of threads.
- `Dictionary` and `Corpus`: vocabulary and sparse word-count matrix.
  `filter_extremes` accepts both numbers of documents and fractions.
- `Phrases`: phrase detection with `scoring="default"` or `"npmi"`,
  connector words, and phrases longer than two words (`max_words`).
- `coherence`: `c_npmi` (the default), `c_uci`, `c_p`, `u_mass` and `c_v`.
- `topic_diversity`.
- `grid_search`: search over vocabulary filters and model settings, with
  several seeds and coherence measures, choice of the best model by any
  measure afterwards, and a checkpoint folder to resume interrupted searches.
- Documentation site, built with Zensical.

### Changed

- `Tokenizer`: `disables` became `exclude` (components are not loaded at
  all), `n_min_len` became `min_len` (inclusive; `min_len=2` keeps the old
  behaviour), and new options `stopwords`, `extra_stopwords`,
  `strip_accents` and `verbose`. `tokenize_texts` accepts any iterable,
  and `tokenize` handles a single text. The `attribute_ruler` is no longer
  excluded by default, which makes English models work.
- A learned `eta` now changes the topics.
- Perplexity uses base e.

### Removed

- `ModelLDA`, `add_bigram`, `create_dictionary`, `create_corpus` and
  `calc_coherence`, replaced by the classes and functions above.
- The dependency on gensim.

## 1.1.1 (2025-04-03)

- `Tokenizer` accepts `disables`, the spaCy components to disable.

## 1.1.0 (2025-04-03)

- `TextTokenizer` replaced by `Tokenizer`, which processes texts in batches
  with spaCy's `nlp.pipe`.
- The `requests` module was removed.

## 1.0.1 (2024-03-21)

- Code reorganisation of the model, preprocessing and request modules.

## 1.0.0 (2024-02-12)

- First release: `ModelLDA`, `add_bigram`, `create_dictionary`,
  `create_corpus` and `calc_coherence`, built on gensim, the
  `TextTokenizer`, and a `requests` module with an HTTP client that retries
  failed requests.
