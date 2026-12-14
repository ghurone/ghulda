# Changelog

## 3.0.2 (2026-12-14)

- Requires Python 3.11 or later. Python 3.10 reached its end of life on
  2026-10-01; on it, pip keeps installing 3.0.1.
- Tested on Python 3.11 to 3.15.

## 3.0.1 (2026-12-14)

### Fixed

- `LDA` with `dtype=np.float32` trained about 5 times slower than with
  float64, because of subnormal numbers. Inference now computes in float64
  and stores the topics in float32; see
  [Implementation notes](../explanation/implementation.md#single-precision).
  float32 models differ slightly from those of 3.0.0. float64 models are
  identical.

### Changed

- `Phrases`: `fit` is 1.5 to 4 times faster and `transform` 3.5 to 7 times
  faster, with the same output. Phrases above the threshold are found once
  per pass instead of being scored again in every document.
- `LDA`: the topic update of each chunk runs in parallel threads. The result
  is identical.

## 3.0.0 (2026-12-14)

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

## 2.0.2 (2026-06-23)

- README rewritten in Portuguese. No changes to the code.

## 2.0.1 (2026-06-23)

- Requires gensim 4.4.0 and spaCy 3.8.14.
- `add_bigram` finds the phrases by the `delimiter` it was given, instead
  of always looking for `_`, and freezes the phrase model before using it.
- `create_dictionary` no longer removes frequent words (`n_acima=1.0`)
  when only `n_abaixo` is given; before, it removed words in more than half
  of the documents.
- `ModelLDA` trains in `float32` by default.
- `Tokenizer` stores the classes it keeps as a frozenset.

## 1.1.1 (2025-04-04)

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
