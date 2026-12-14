# Design decisions

Each entry records a decision about ghulda 3.0 in the format of an
architecture decision record: context, decision, alternatives considered and
consequences.

All entries were accepted between 2026-12-13 and 2026-12-14, during the work
on version 3.0. Versions 1.x and 2.0.x, the ones built on gensim, are
called the earlier versions below.

## 1. Implement LDA instead of depending on gensim

Context
:   The earlier versions trained their models with gensim. Its multicore trainer
    refuses to learn the document-topic prior: in gensim 4.4.0,
    `LdaMulticore(alpha="auto")` raises `NotImplementedError("auto-tuning alpha
    not implemented in LdaMulticore; use plain LdaModel.")`
    (`gensim/models/ldamulticore.py`, lines 183-184). Learning the priors and
    training in parallel were both wanted.

Decision
:   Implement the dictionary, corpus, phrase detection, LDA and
    coherence measures in ghulda, with no dependency on gensim.

Alternatives
:   Keep gensim and accept single-core training with learned
    priors; keep gensim for everything except the model.

Consequences
:   ghulda owns the numerical code and its tests. A test suite
    checks numerical equivalence with gensim when it is installed
    ([Implementation notes](implementation.md#tests)).

## 2. Online variational Bayes as the inference algorithm

Context
:   LDA can be trained by batch variational Bayes (Blei, Ng &
    Jordan, 2003), online variational Bayes (Hoffman, Blei & Bach, 2010) or
    Gibbs sampling, among others.

Decision
:   Online variational Bayes, processing the corpus in chunks.

Alternatives
:   Batch variational Bayes; collapsed Gibbs sampling.

Consequences
:   Large corpora can be trained in pieces (`partial_fit`), and
    the priors can be learned with a Newton step after each chunk (Minka, 2000;
    Huang, 2005). Results of models from the earlier versions remain comparable,
    since they used the same algorithm.

## 3. Parallel inference with numba threads, deterministic by construction

Context
:   The inference step of each document is independent of the
    others and dominates the training time.

Decision
:   Run the inference of the documents of a chunk in parallel
    threads compiled with numba. No floating point sum is split between threads,
    and random numbers are drawn on the main thread
    ([Implementation notes](implementation.md#parallelism-and-determinism)).

Alternatives
:   Worker processes that each handle a chunk; vectorised numpy
    without explicit parallelism.

Consequences
:   The result is identical for any number of threads, which a
    test checks. Processes were not used: on Windows each one starts a new
    interpreter and needs its own copy of the data.

## 4. Keep the random stream and learning-rate schedule of the earlier versions

Context
:   Users of the earlier versions have models trained with fixed seeds.
    Their learning rate counts \(t\) per pass after the first one, which differs from
    the schedule in Hoffman et al. (2010), where \(t\) counts every update.

Decision
:   By default, reproduce the random stream and schedule of the earlier versions
    (`schedule='per_pass'`), so the same seed and settings give the same model.
    Offer the schedule of the paper as `schedule='hoffman'`.

Alternatives
:   Use only the schedule of the paper.

Consequences
:   One unused draw of random numbers per update is kept to
    align the stream; the code documents why.

## 5. A learned eta changes the topics

Context
:   When eta is learned, it can be stored as a separate value or fed
    back into the topic parameters (lambda). In the earlier versions, models trained with
    `eta="auto"` came out identical to models with a fixed symmetric eta.

Decision
:   The learned eta is added to the sufficient statistics to form
    lambda, so it affects the topics.

Alternatives
:   Learn eta but keep it out of lambda, as the earlier versions did.

Consequences
:   Models trained with `eta="auto"` differ from those of the earlier versions.

## 6. Count every window that contains a word

Context
:   Sliding-window coherence needs, for each window, which words it
    contains. An implementation that removes a word when it leaves the window by
    the left edge undercounts words that occur more than once inside the window.

Decision
:   Keep a count of each word in the window and remove it only when
    its count reaches zero.

Alternatives
:   Remove a word as soon as it leaves the window by the left edge.

Consequences
:   Coherence values differ from implementations with the
    undercount when words repeat inside a window, and are equal otherwise (a test
    checks both cases).

## 7. c_npmi as the default coherence measure

Context
:   `c_v` was the usual choice and the default of the earlier versions. On the
    tutorial corpus, random sets of ten words got a higher `c_v` than the model's
    topics, and the author of the measure advised against it in the Palmetto
    issue tracker ([Coherence measures](coherence.md#the-problem-with-c_v)).

Decision
:   Use `c_npmi` by default; keep `c_v` available with a warning in
    the documentation. Add `c_p` and topic diversity (Dieng, Ruiz & Blei, 2020).

Alternatives
:   Keep `c_v`; make the measure a required argument.

Consequences
:   NPMI separated real topics from random word sets in the
    same experiment, and Lau, Newman & Baldwin (2014) found it agrees well with
    human ratings.

## 8. Perplexity in base e

Context
:   The variational bound is computed in nats.

Decision
:   `perplexity = exp(-bound / n_tokens)`.

Alternatives
:   \(2^{-\text{bound}/n}\), which mixes base 2 with a bound
    in nats.

Consequences
:   Perplexity values are not comparable with tools that use
    base 2.

## 9. Sequential grid search with parallel models

Context
:   A grid search could also train several models at the same
    time. In a test with 8 models on 20,000 documents, four simultaneous models
    of 5 threads each took 4.2 s against 5.3 s for one model of 20 threads at a
    time, about 25% faster.

Decision
:   Train the models of a grid one after another, each using all
    threads.

Alternatives
:   Simultaneous models with threads or processes.

Consequences
:   Memory stays at one model, the checkpoint is written in
    order, and the search does not depend on the threading layer numba was
    installed with: numba guarantees thread safety only with its TBB layer, and
    states that its default selection "provides no specific safety guarantee"
    ([numba threading layers](https://numba.readthedocs.io/en/stable/user/threading-layer.html)).

## 10. No perplexity across vocabularies in a grid search

Context
:   Perplexity measures how hard each word is to predict, and a
    smaller vocabulary makes that easier.

Decision
:   `grid_search` reports perplexity only when every combination
    uses the same vocabulary.

Alternatives
:   Report perplexity for every combination; report it on held-out
    documents only.

Consequences
:   Comparisons across vocabulary filters rely on coherence and
    diversity.

## 11. Longer phrases by repeated passes

Context
:   Mikolov et al. (2013) form longer phrases by running "2-4
    passes over the training data with decreasing threshold value".

Decision
:   `Phrases(max_words=n)` makes `n - 1` passes, with one
    threshold or one per pass, and never forms a phrase longer than `n` words
    (connector words not counted).

Alternatives
:   Ask users to apply `Phrases` several times by hand.

Consequences
:   `partial_fit` is limited to `max_words=2`, since later
    passes depend on the phrases found by earlier ones.

## 12. Do not exclude spaCy's attribute ruler by default

Context
:   The earlier versions disabled the `attribute_ruler` of spaCy. In English
    models this component assigns the parts of speech, so every text came out
    empty; in Portuguese models the parts of speech come from the
    `morphologizer`, and the output on the 120 Portuguese texts used during
    development was identical with and without the component.

Decision
:   Exclude only `parser` and `ner` by default, and raise an error
    when the loaded pipeline assigns no part of speech.

Alternatives
:   Keep excluding it and document that English models need another
    `exclude`.

Consequences
:   English models work with the default settings, and a pipeline without
    parts of speech fails with a clear error instead of returning empty
    documents.

## 13. Documentation built with Zensical

Context
:   Material for MkDocs entered maintenance mode in November 2025
    and reaches end of life on 2027-05-05 (mkdocs-material issue
    [#8523](https://github.com/squidfunk/mkdocs-material/issues/8523)), and
    MkDocs 1.x is no longer developed.

Decision
:   Build the site with Zensical, from the same team, configured in
    `zensical.toml`, with the API reference generated by mkdocstrings.

Alternatives
:   Sphinx with numpydoc; community forks of MkDocs.

Consequences
:   Zensical built the existing pages and configuration with no
    change, and converting the configuration to `zensical.toml` produced the same
    page content. Zensical 0.1 does not yet support a strict build mode.

## References

- Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993-1022.
- Dieng, A. B., Ruiz, F. J. R. and Blei, D. M. (2020). Topic Modeling in
  Embedding Spaces. *Transactions of the Association for Computational
  Linguistics*, 8, 439-453. doi:10.1162/tacl_a_00325.
- Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
  Dirichlet Allocation. In *Advances in Neural Information Processing Systems
  23*.
- Huang, J. (2005). *Maximum Likelihood Estimation of Dirichlet Distribution
  Parameters*. Technical report, Carnegie Mellon University.
- Lau, J. H., Newman, D. and Baldwin, T. (2014). Machine Reading Tea Leaves:
  Automatically Evaluating Topic Coherence and Topic Model Quality. In
  *Proceedings of the 14th Conference of the European Chapter of the
  Association for Computational Linguistics*, 530-539. doi:10.3115/v1/E14-1056.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G. and Dean, J. (2013).
  Distributed Representations of Words and Phrases and their Compositionality.
  In *Advances in Neural Information Processing Systems 26*.
- Minka, T. P. (2000). *Estimating a Dirichlet distribution*. Technical report
  (revised 2003, 2009 and 2012).

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
