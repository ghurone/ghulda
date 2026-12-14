"""Numba kernels used by ``ghulda.model`` and ``ghulda.coherence``.

Every parallel kernel gives each thread its own documents (or its own words)
to write to, and no floating point sum is split between threads. Results are
therefore identical for any number of threads.

Notation used in the docstrings:

- ``K``: number of topics.
- ``V``: number of words in the vocabulary.
- ``D``: number of documents in the chunk.
- ``nnz``: number of non-zero entries of the chunk's CSR matrix.

Topic-word arrays are stored transposed, with shape ``(V, K)``, so that the
``K`` values of one word are contiguous in memory.
"""

import math

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------
# Special functions
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def digamma(x):
    """Digamma function psi(x) for x > 0.

    Shifts ``x`` above 10 with the recurrence ``psi(x) = psi(x + 1) - 1/x``,
    then applies the asymptotic series
    ``psi(x) ~ ln(x) - 1/(2x) - sum_n B_2n / (2n x^2n)``, where ``B_2n`` are
    Bernoulli numbers. The coefficients 1/12, 1/120, 1/252, 1/240 and 1/132
    are ``B_2n / 2n`` for n = 1 to 5. The first omitted term is about
    ``2e-14`` at x = 10.

    Parameters
    ----------
    x : float
        A positive number.

    Returns
    -------
    float
        psi(x), with absolute error around 1e-14.
    """
    result = 0.0
    while x < 10.0:
        result -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    t = f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))))
    return result + math.log(x) - 0.5 / x - t


@njit(cache=True, nogil=True, inline="always")
def _dirichlet_expectation_1d(gamma, out_exp):
    """Compute ``exp(E[log theta])`` for theta ~ Dirichlet(gamma).

    Parameters
    ----------
    gamma : ndarray of shape (K,)
        Dirichlet parameters.
    out_exp : ndarray of shape (K,)
        Output: ``exp(psi(gamma[k]) - psi(sum(gamma)))``.
    """
    total = 0.0
    for k in range(gamma.shape[0]):
        total += gamma[k]
    psi_total = digamma(total)
    for k in range(gamma.shape[0]):
        out_exp[k] = math.exp(digamma(gamma[k]) - psi_total)


@njit(parallel=True, cache=True, nogil=True)
def dirichlet_expectation_rows(sstats_t, eta, col_sums, elog_inout, exp_out, row_diff, tiny):
    """Compute ``E[log beta]`` and its exponential for every topic, in parallel over words.

    Each topic ``k`` is a Dirichlet with parameters
    ``lambda[:, k] = sstats_t[:, k] + eta``.

    Exponentials below ``tiny`` are stored as zero. In float32 many of them
    would otherwise be subnormal numbers, which the processor handles many
    times more slowly than normal ones; they are also too small to change
    any result.

    Parameters
    ----------
    sstats_t : ndarray of shape (V, K)
        Sufficient statistics of the topics.
    eta : ndarray of shape (V,)
        Topic-word prior.
    col_sums : ndarray of shape (K,)
        ``lambda.sum(axis=0)``. The caller computes it so that the sum is
        deterministic.
    elog_inout : ndarray of shape (V, K)
        On entry, the previous ``E[log beta]``; on exit, the new one.
    exp_out : ndarray of shape (V, K)
        Output: ``exp(E[log beta])``.
    row_diff : ndarray of shape (V,)
        Output: for each word, ``sum_k |new - previous|``.
    tiny : float
        Smallest normal number of the storage type: ``numpy.finfo(dtype).tiny``
        for float32, ``0.0`` for float64 (no flushing).
    """
    n_words, n_topics = sstats_t.shape
    psi_sums = np.empty(n_topics, dtype=np.float64)
    for k in range(n_topics):
        psi_sums[k] = digamma(col_sums[k])
    for w in prange(n_words):
        diff = 0.0
        for k in range(n_topics):
            e = digamma(sstats_t[w, k] + eta[w]) - psi_sums[k]
            diff += abs(e - elog_inout[w, k])
            elog_inout[w, k] = e
            v = math.exp(e)
            exp_out[w, k] = v if v >= tiny else 0.0
        row_diff[w] = diff


@njit(parallel=True, cache=True, nogil=True)
def blend_sstats(sstats_t, words, local, keep, step):
    """Blend the statistics of a chunk into the topics, in parallel over words.

    Computes ``sstats_t *= keep`` and then
    ``sstats_t[words] += step * local``, with the same operations, and so
    the same rounding, as those two numpy statements.

    Parameters
    ----------
    sstats_t : ndarray of shape (V, K)
        Sufficient statistics of the topics, updated in place.
    words : ndarray of shape (U,)
        Distinct word ids of the chunk, in increasing order.
    local : ndarray of shape (U, K)
        Statistics of the chunk for those words.
    keep : float
        ``1 - rho``, in the type of ``sstats_t``.
    step : float
        ``rho`` times the scale of the chunk, in the type of ``sstats_t``.
    """
    n_words, n_topics = sstats_t.shape
    for w in prange(n_words):
        for k in range(n_topics):
            sstats_t[w, k] *= keep
    for u in prange(words.shape[0]):
        w = words[u]
        for k in range(n_topics):
            sstats_t[w, k] += step * local[u, k]


# ---------------------------------------------------------------------------
# Inference (E-step)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def _infer_doc(ids, cts, gammad, exp_elogbeta_t, alpha, max_iter, threshold, eps,
               exp_elogthetad, phinorm, last, acc):
    """Run variational inference for one document.

    Alternates the updates of gamma (topic weights) and phi (word-topic
    assignments) of Hoffman et al. (2010) until the mean absolute change of
    gamma falls below ``threshold`` or ``max_iter`` is reached. phi is never
    stored: only its normaliser ``phinorm`` is kept, which is enough to update
    gamma (Lee & Seung, 2001).

    Parameters
    ----------
    ids : ndarray of shape (n,)
        Word ids of the document.
    cts : ndarray of shape (n,)
        Count of each word.
    gammad : ndarray of shape (K,)
        On entry, the initial gamma; on exit, the converged one.
    exp_elogbeta_t : ndarray of shape (V, K)
        ``exp(E[log beta])``.
    alpha : ndarray of shape (K,)
        Document-topic prior.
    max_iter : int
        Maximum number of iterations.
    threshold : float
        Convergence threshold on the mean absolute change of gamma.
    eps : float
        Added to ``phinorm`` to avoid division by zero.
    exp_elogthetad : ndarray of shape (K,)
        Output: ``exp(E[log theta])`` for the converged gamma.
    phinorm : ndarray of shape (n,)
        Output: normaliser of phi for each word.
    last, acc : ndarray of shape (K,)
        Work arrays.
    """
    n_topics = gammad.shape[0]
    n = ids.shape[0]

    _dirichlet_expectation_1d(gammad, exp_elogthetad)
    for j in range(n):
        row = exp_elogbeta_t[ids[j]]
        s = 0.0
        for k in range(n_topics):
            s += exp_elogthetad[k] * row[k]
        phinorm[j] = s + eps

    for _ in range(max_iter):
        for k in range(n_topics):
            last[k] = gammad[k]
            acc[k] = 0.0
        for j in range(n):
            row = exp_elogbeta_t[ids[j]]
            c = cts[j] / phinorm[j]
            for k in range(n_topics):
                acc[k] += c * row[k]
        for k in range(n_topics):
            gammad[k] = alpha[k] + exp_elogthetad[k] * acc[k]

        _dirichlet_expectation_1d(gammad, exp_elogthetad)
        for j in range(n):
            row = exp_elogbeta_t[ids[j]]
            s = 0.0
            for k in range(n_topics):
                s += exp_elogthetad[k] * row[k]
            phinorm[j] = s + eps

        change = 0.0
        for k in range(n_topics):
            change += abs(gammad[k] - last[k])
        if change / n_topics < threshold:
            break


@njit(parallel=True, cache=True, nogil=True)
def e_step(indptr, indices, data, gamma, exp_elogbeta_t, alpha, max_iter, threshold, eps,
           exp_elogtheta_out, ctsphi_out):
    """Run inference for every document of a chunk, in parallel, keeping what the M-step needs.

    The work arrays are float64 whatever the type of the inputs. In float32,
    ``exp(E[log theta])`` and the products in ``phinorm`` would often be
    subnormal numbers, which make the arithmetic many times slower.

    Parameters
    ----------
    indptr, indices, data : ndarray
        CSR arrays of the chunk: ``indptr`` has shape (D + 1,), the other two
        shape (nnz,).
    gamma : ndarray of shape (D, K)
        On entry, the initial gamma of each document; on exit, the converged
        values.
    exp_elogbeta_t : ndarray of shape (V, K)
        ``exp(E[log beta])``.
    alpha : ndarray of shape (K,)
        Document-topic prior.
    max_iter : int
        Maximum iterations per document.
    threshold : float
        Convergence threshold on the mean absolute change of gamma.
    eps : float
        Added to ``phinorm`` to avoid division by zero.
    exp_elogtheta_out : ndarray of shape (D, K), float64
        Output: ``exp(E[log theta])`` of each document.
    ctsphi_out : ndarray of shape (nnz,), float64
        Output: ``count / phinorm`` for each non-zero entry.
    """
    n_docs, n_topics = gamma.shape
    for d in prange(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        gammad = gamma[d].astype(np.float64)
        phinorm = np.empty(end - start, dtype=np.float64)
        last = np.empty(n_topics, dtype=np.float64)
        acc = np.empty(n_topics, dtype=np.float64)
        _infer_doc(indices[start:end], data[start:end], gammad, exp_elogbeta_t, alpha,
                   max_iter, threshold, eps, exp_elogtheta_out[d], phinorm, last, acc)
        for k in range(n_topics):
            gamma[d, k] = gammad[k]
        for j in range(end - start):
            ctsphi_out[start + j] = data[start + j] / phinorm[j]


@njit(parallel=True, cache=True, nogil=True)
def infer(indptr, indices, data, gamma, exp_elogbeta_t, alpha, max_iter, threshold, eps):
    """Run inference for every document, in parallel, keeping only gamma.

    Used by ``transform`` and by the exact bound. Takes the same parameters
    as ``e_step`` without its two outputs; ``gamma`` is updated in place.
    The work arrays are float64, as in ``e_step``.
    """
    n_docs, n_topics = gamma.shape
    for d in prange(n_docs):
        start = indptr[d]
        end = indptr[d + 1]
        gammad = gamma[d].astype(np.float64)
        phinorm = np.empty(end - start, dtype=np.float64)
        last = np.empty(n_topics, dtype=np.float64)
        acc = np.empty(n_topics, dtype=np.float64)
        exp_elogthetad = np.empty(n_topics, dtype=np.float64)
        _infer_doc(indices[start:end], data[start:end], gammad, exp_elogbeta_t, alpha,
                   max_iter, threshold, eps, exp_elogthetad, phinorm, last, acc)
        for k in range(n_topics):
            gamma[d, k] = gammad[k]


# ---------------------------------------------------------------------------
# Sufficient statistics (input of the M-step)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def word_groups(indptr, indices, n_words):
    """Group the non-zero entries of a CSR chunk by word.

    A stable counting sort, so within each word the entries stay in document
    order. This lets ``accumulate_sstats`` give one word to each thread and
    still sum in a fixed order.

    Parameters
    ----------
    indptr : ndarray of shape (D + 1,)
        CSR row pointers of the chunk.
    indices : ndarray of shape (nnz,)
        CSR column indices (word ids) of the chunk.
    n_words : int
        Size of the vocabulary, V.

    Returns
    -------
    words : ndarray of shape (U,)
        The U distinct words of the chunk, in increasing order.
    word_ptr : ndarray of shape (U + 1,)
        The entries of ``words[u]`` are ``order[word_ptr[u]:word_ptr[u + 1]]``.
    order : ndarray of shape (nnz,)
        Positions of the non-zero entries, sorted by (word, document).
    doc_of : ndarray of shape (nnz,)
        Document of each non-zero entry.
    """
    nnz = indices.shape[0]
    n_docs = indptr.shape[0] - 1
    doc_of = np.empty(nnz, dtype=np.int64)
    for d in range(n_docs):
        for j in range(indptr[d], indptr[d + 1]):
            doc_of[j] = d

    counts = np.zeros(n_words + 1, dtype=np.int64)
    for j in range(nnz):
        counts[indices[j] + 1] += 1
    n_unique = 0
    for w in range(n_words):
        if counts[w + 1] > 0:
            n_unique += 1
        counts[w + 1] += counts[w]

    order = np.empty(nnz, dtype=np.int64)
    fill = counts[:-1].copy()
    for j in range(nnz):
        w = indices[j]
        order[fill[w]] = j
        fill[w] += 1

    words = np.empty(n_unique, dtype=np.int64)
    word_ptr = np.empty(n_unique + 1, dtype=np.int64)
    u = 0
    for w in range(n_words):
        if counts[w + 1] > counts[w]:
            words[u] = w
            word_ptr[u] = counts[w]
            u += 1
    word_ptr[n_unique] = nnz
    return words, word_ptr, order, doc_of


@njit(parallel=True, cache=True, nogil=True)
def accumulate_sstats(words, word_ptr, order, doc_of, ctsphi, exp_elogtheta, exp_elogbeta_t, out):
    """Compute the sufficient statistics of a chunk for the words it contains.

    For each word ``w = words[u]`` and topic ``k``::

        out[u, k] = exp_elogbeta_t[w, k] * sum_d ctsphi[d, w] * exp_elogtheta[d, k]

    which is the expected number of times word ``w`` is assigned to topic
    ``k`` in the chunk. Each thread handles whole words and sums documents in
    a fixed order, so the result is deterministic.

    Parameters
    ----------
    words, word_ptr, order, doc_of : ndarray
        Output of ``word_groups``.
    ctsphi : ndarray of shape (nnz,)
        ``count / phinorm`` for each non-zero entry, from ``e_step``.
    exp_elogtheta : ndarray of shape (D, K)
        ``exp(E[log theta])`` of each document, from ``e_step``.
    exp_elogbeta_t : ndarray of shape (V, K)
        ``exp(E[log beta])``.
    out : ndarray of shape (U, K)
        Output.
    """
    n_topics = exp_elogtheta.shape[1]
    for u in prange(words.shape[0]):
        for k in range(n_topics):
            out[u, k] = 0.0
        for p in range(word_ptr[u], word_ptr[u + 1]):
            j = order[p]
            d = doc_of[j]
            c = ctsphi[j]
            for k in range(n_topics):
                out[u, k] += c * exp_elogtheta[d, k]
        brow = exp_elogbeta_t[words[u]]
        for k in range(n_topics):
            out[u, k] *= brow[k]


# ---------------------------------------------------------------------------
# Variational bound
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True, nogil=True)
def doc_bound(indptr, indices, data, gamma, elogbeta_t, alpha, out):
    """Compute the document part of the variational bound, one value per document.

    For document ``d`` with ``Elogtheta = psi(gamma_d) - psi(sum(gamma_d))``::

        sum_w n_dw * log(sum_k exp(Elogtheta_k + Elogbeta_wk))
        + sum_k (alpha_k - gamma_dk) * Elogtheta_k
        + sum_k (lgamma(gamma_dk) - lgamma(alpha_k))
        + lgamma(sum(alpha)) - lgamma(sum(gamma_d))

    Parameters
    ----------
    indptr, indices, data : ndarray
        CSR arrays of the documents.
    gamma : ndarray of shape (D, K)
        Topic weights of each document.
    elogbeta_t : ndarray of shape (V, K)
        ``E[log beta]``.
    alpha : ndarray of shape (K,)
        Document-topic prior.
    out : ndarray of shape (D,)
        Output: the bound of each document.
    """
    n_docs, n_topics = gamma.shape
    lg_sum_alpha = 0.0
    sum_alpha = 0.0
    lg_alpha = 0.0
    for k in range(n_topics):
        sum_alpha += alpha[k]
        lg_alpha += math.lgamma(alpha[k])
    lg_sum_alpha = math.lgamma(sum_alpha)

    for d in prange(n_docs):
        g = gamma[d]
        total = 0.0
        for k in range(n_topics):
            total += g[k]
        psi_total = digamma(total)
        elogtheta = np.empty(n_topics, dtype=np.float64)
        for k in range(n_topics):
            elogtheta[k] = digamma(g[k]) - psi_total

        score = 0.0
        for j in range(indptr[d], indptr[d + 1]):
            row = elogbeta_t[indices[j]]
            m = -np.inf
            for k in range(n_topics):
                v = elogtheta[k] + row[k]
                if v > m:
                    m = v
            s = 0.0
            for k in range(n_topics):
                s += math.exp(elogtheta[k] + row[k] - m)
            score += data[j] * (m + math.log(s))

        for k in range(n_topics):
            score += (alpha[k] - g[k]) * elogtheta[k] + math.lgamma(g[k])
        score += -lg_alpha + lg_sum_alpha - math.lgamma(total)
        out[d] = score


# ---------------------------------------------------------------------------
# Coherence: sliding-window co-occurrence counts
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _windows_block(tokens, doc_ptr, d_start, d_end, window, n_rel, occ, co):
    """Count window occurrences and co-occurrences for a block of documents.

    Slides a window of ``window`` tokens over each document in
    ``[d_start, d_end)``, one token at a time. A document shorter than the
    window counts as one window. A word is counted once per window that
    contains it, however many times it occurs there.

    Parameters
    ----------
    tokens : ndarray of shape (n_tokens,)
        Tokens of all documents, concatenated. Words of interest are numbered
        0 to ``n_rel - 1``; every other token is -1.
    doc_ptr : ndarray of shape (n_docs + 1,)
        Document ``d`` is ``tokens[doc_ptr[d]:doc_ptr[d + 1]]``.
    d_start, d_end : int
        Range of documents to process.
    window : int
        Window size.
    n_rel : int
        Number of words of interest.
    occ : ndarray of shape (n_rel,)
        Output, added to: number of windows that contain each word.
    co : ndarray of shape (n_rel, n_rel)
        Output, added to: number of windows that contain both words. Only the
        upper triangle (row < column) is filled.

    Returns
    -------
    n_windows : int
        Number of windows counted.
    """
    cnt = np.zeros(n_rel, dtype=np.int64)
    pos = np.full(n_rel, -1, dtype=np.int64)
    present = np.empty(n_rel, dtype=np.int64)
    n_windows = 0

    for d in range(d_start, d_end):
        a = doc_ptr[d]
        b = doc_ptr[d + 1]
        length = b - a
        n_present = 0

        if length <= window:
            # A document shorter than the window is a single window.
            for i in range(a, b):
                t = tokens[i]
                if t >= 0:
                    if cnt[t] == 0:
                        pos[t] = n_present
                        present[n_present] = t
                        n_present += 1
                    cnt[t] += 1
            for i in range(n_present):
                x = present[i]
                occ[x] += 1
                for jj in range(i + 1, n_present):
                    y = present[jj]
                    if x < y:
                        co[x, y] += 1
                    else:
                        co[y, x] += 1
            n_windows += 1
        else:
            for i in range(a, a + window):
                t = tokens[i]
                if t >= 0:
                    if cnt[t] == 0:
                        pos[t] = n_present
                        present[n_present] = t
                        n_present += 1
                    cnt[t] += 1
            start = a
            while True:
                for i in range(n_present):
                    x = present[i]
                    occ[x] += 1
                    for jj in range(i + 1, n_present):
                        y = present[jj]
                        if x < y:
                            co[x, y] += 1
                        else:
                            co[y, x] += 1
                n_windows += 1
                if start + window >= b:
                    break
                # Slide: tokens[start] leaves, tokens[start + window] enters.
                t = tokens[start]
                if t >= 0:
                    cnt[t] -= 1
                    if cnt[t] == 0:
                        p = pos[t]
                        n_present -= 1
                        last = present[n_present]
                        present[p] = last
                        pos[last] = p
                        pos[t] = -1
                t = tokens[start + window]
                if t >= 0:
                    if cnt[t] == 0:
                        pos[t] = n_present
                        present[n_present] = t
                        n_present += 1
                    cnt[t] += 1
                start += 1

        # Reset the state for the next document.
        for i in range(n_present):
            t = present[i]
            cnt[t] = 0
            pos[t] = -1
    return n_windows


@njit(parallel=True, cache=True, nogil=True)
def window_counts(tokens, doc_ptr, window, n_rel, n_blocks, occ_out, co_out):
    """Count window occurrences and co-occurrences, in parallel over blocks of documents.

    The documents are split into ``n_blocks`` consecutive blocks, each with
    its own output arrays. The caller adds the blocks afterwards; the counts
    are integers, so the result does not depend on the number of blocks.

    Parameters
    ----------
    tokens, doc_ptr, window, n_rel
        As in ``_windows_block``.
    n_blocks : int
        Number of blocks.
    occ_out : ndarray of shape (n_blocks, n_rel)
        Output: occurrences per block.
    co_out : ndarray of shape (n_blocks, n_rel, n_rel)
        Output: co-occurrences per block (upper triangle).

    Returns
    -------
    n_windows : ndarray of shape (n_blocks,)
        Number of windows counted in each block.
    """
    n_docs = doc_ptr.shape[0] - 1
    n_win = np.zeros(n_blocks, dtype=np.int64)
    for blk in prange(n_blocks):
        d_start = blk * n_docs // n_blocks
        d_end = (blk + 1) * n_docs // n_blocks
        n_win[blk] = _windows_block(tokens, doc_ptr, d_start, d_end, window, n_rel,
                                    occ_out[blk], co_out[blk])
    return n_win
