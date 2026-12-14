# Implementation notes

This page describes how the code computes what [How LDA works](how-lda-works.md)
explains, for readers who want to check or extend it. The numerical code is
in `ghulda/_kernels.py`; the training loop is `LDA._train` in
`ghulda/model.py`.

## One chunk, step by step

For each chunk of documents, `_train` runs:

1. Inference (`_kernels.e_step`). For each document, gamma starts from a
   draw of Gamma(100, 1/100) and is updated until its mean absolute change
   falls below `gamma_threshold`, or `iterations` is reached. phi is never
   stored, only its normaliser, which is enough to update gamma (Lee & Seung,
   2001; Hoffman et al., 2010).
2. Approximate bound (`_kernels.doc_bound`), if `eval_perplexity='approx'`.
3. alpha update, if learned: one damped Newton step (Minka, 2000, in the form
   of Huang, 2005), with step size rho.
4. Sufficient statistics (`_kernels.word_groups` and
   `_kernels.accumulate_sstats`), only for the words present in the chunk.
5. Topic update (`LDA._m_step`): the statistics are scaled to the size of the
   corpus and blended into lambda with weight rho (`_kernels.blend_sstats`,
   in parallel over words), then `E[log beta]` is recomputed.
6. eta update, if learned: one damped Newton step, using `E[log beta]`
   averaged over topics. The new eta enters lambda from the next update on.

## Memory layout

Topic-word arrays (lambda, `E[log beta]` and its exponential) are stored with
shape `(n_words, n_topics)`, so the values of one word are contiguous. The
inference loop reads one word at a time, so this layout keeps its memory
access sequential. `components_` returns the transpose, with the usual shape
`(n_topics, n_words)`.

## Parallelism and determinism

The documents of a chunk are independent during inference, so they are
spread over threads with numba's `prange`. Floating point addition is not
associative, so a sum split between threads can change in the last digits
depending on how the work is divided. The kernels avoid this:

- each document's inference writes only to that document's rows;
- the sufficient statistics give each thread whole words, and each word sums
  its documents in a fixed order (the counting sort in `word_groups` is
  stable);
- sums over all words or all documents are done by numpy after the parallel
  step, on a single thread;
- random numbers are drawn on the main thread, before the parallel step.

The update order is the same as in the sequential algorithm. As a result,
`n_jobs` changes the speed but not the result, which the test suite checks
(`test_results_do_not_depend_on_threads`).

Coherence counting splits the documents into blocks, counts integers in each
block and adds the blocks afterwards. Integer sums are exact, so the result
does not depend on the number of blocks.

## Single precision

With `dtype=np.float32` the topic arrays are stored in single precision,
which halves their memory. The arithmetic of inference still runs in
float64, for speed: in float32, `exp(E[log beta])` and `exp(E[log theta])`
are often smaller than about 1.2e-38, the smallest normal float32, and
become subnormal numbers. A multiplication with a subnormal operand can take
over 200 clock cycles instead of 4 (Andrysco et al., 2015). Before ghulda
kept the work arrays in float64, float32 training was about 5 times slower
than float64 on a vocabulary of 30,000 words with 100 topics.

For the same reason, values of `exp(E[log beta])` below the smallest normal
float32 are stored as zero. They are too small to change the result: each
one is added to a sum that also holds `eps`, about 1.2e-7 in float32. In
float64 nothing is flushed, so float64 results are unchanged.

## Digamma

numba cannot call `scipy.special.digamma` inside compiled code, so
`_kernels.digamma` implements it: the recurrence `psi(x) = psi(x + 1) - 1/x`
shifts the argument above 10, then five terms of the asymptotic series give
an absolute error around 1e-14. The function's docstring derives the
coefficients.

## Perplexity

`perplexity = exp(-bound / n_tokens)`, where the bound is the evidence lower
bound in nats. The approximate version adds the document part of the bound
computed during the pass (each chunk scored before the topics learn from it)
to the topic part computed at the end of the pass.

## Tests

`pytest` runs the test suite in `tests/`. Besides unit tests, it checks that:

- the model recovers known topics from synthetic data drawn from a real LDA;
- the result is identical with 1 and 4 threads;
- `save` and `load` keep the model exactly, including later `partial_fit`;
- the window counts of the coherence match a brute-force count.

`tests/test_gensim_compat.py` checks numerical equivalence with gensim on
synthetic data: LDA topics and alpha (fixed and learned), `Dictionary` ids,
`Phrases` output, and coherence values on texts without repeated words.
These tests are skipped unless gensim is installed
(`pip install ".[compare]"`).

## References

- Andrysco, M., Kohlbrenner, D., Mowery, K., Jhala, R., Lerner, S. and
  Shacham, H. (2015). On Subnormal Floating Point and Abnormal Timing. In
  *2015 IEEE Symposium on Security and Privacy*, 623-639.
- Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993-1022.
- Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
  Dirichlet Allocation. In *Advances in Neural Information Processing Systems
  23*.
- Huang, J. (2005). *Maximum Likelihood Estimation of Dirichlet Distribution
  Parameters*. Technical report, Carnegie Mellon University.
- Lee, D. D. and Seung, H. S. (2001). Algorithms for Non-negative Matrix
  Factorization. In *Advances in Neural Information Processing Systems 13*.
- Minka, T. P. (2000). *Estimating a Dirichlet distribution*. Technical report
  (revised 2003, 2009 and 2012).

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
