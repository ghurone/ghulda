# How LDA works

This page explains what Latent Dirichlet Allocation assumes, what the model
learns and what each training parameter changes. It uses a little notation,
but no calculus. The original papers are listed at the end.

## The story LDA tells

LDA imagines that the texts were written by a simple random process. It does
not believe the texts were really written this way; the process is a model
that is useful because it can be run backwards.

Suppose there are \(K\) topics. A topic is a probability distribution over the
whole vocabulary. A football topic gives high probability to `team`, `goal`
and `league`, and almost zero to `inflation`. We write topic \(k\) as
\(\beta_k\).

To write document \(d\), the process:

1. Draws the document's topic mixture \(\theta_d\), a list of \(K\) numbers
   that sum to 1. For example, 70% economy, 30% health.
2. For each word position in the document:
    1. draws a topic from \(\theta_d\) (economy, with probability 0.7);
    2. draws a word from that topic's distribution (`inflation`, say).

Word order plays no part: only how many times each word appears in each
document. This is why the input of the model is a matrix of word counts (the
`Corpus`).

## Running the story backwards

We only see the words. Training means finding topics \(\beta\) and mixtures
\(\theta\) that make the observed words likely under that story. Two things
pull in opposite directions:

- each document wants to use few topics, so that its mixture is simple;
- each topic wants to use few words, so that it is easy to tell apart.

The way to satisfy both is to group words that appear in the same documents.
`team`, `goal` and `league` co-occur in many texts, so putting them in one
topic lets those texts use that topic alone. This is why LDA finds themes: a
theme is a set of words used together.

## The two priors

The model needs to know how concentrated the mixtures and the topics should
be. This is the role of the priors, two Dirichlet distributions with
parameters \(\alpha\) and \(\eta\).

### alpha: topics per document

\(\theta_d\) is drawn from a Dirichlet with parameter \(\alpha\). With a
symmetric \(\alpha\) (the same value for every topic):

- small \(\alpha\) (0.01): each document uses one or two topics;
- \(\alpha = 1\): every mixture is equally likely, from pure to fully mixed;
- large \(\alpha\) (10): every document uses all topics in similar amounts.

For a corpus of short single-subject texts, such as tweets or headlines,
small values fit. For long texts that touch many subjects, such as
parliamentary speeches or theses, larger values fit.

An asymmetric \(\alpha\) gives each topic its own value. A topic with a
larger value appears in more documents. Real corpora usually have a few broad
topics present almost everywhere and many narrow ones, and an asymmetric
\(\alpha\) can represent that.

In ghulda:

```python
LDA(alpha="symmetric")             # 1/K for every topic, fixed
LDA(alpha=0.1)                     # 0.1 for every topic, fixed
LDA(alpha="asymmetric")            # larger for the first topics, fixed
LDA(alpha="auto")                  # start at 1/K, learn one value per topic
LDA(alpha="auto", learn_alpha="symmetric")   # learn a single shared value
```

### eta: words per topic

Each topic \(\beta_k\) is drawn from a Dirichlet with parameter \(\eta\).

- small \(\eta\): each topic puts its probability on few words, so topics are
  sharp and distinct;
- large \(\eta\): each topic spreads its probability over many words, so
  topics overlap more.

The default is \(1/K\) for every word. With `eta="auto"` the model learns
one value per word, shared by all topics. Words that appear in many topics
(generic words of the corpus) end up with a larger \(\eta\), which spreads
them across topics instead of letting one topic claim them.

### Fixed or learned?

A learned prior adapts to the corpus, which spares you a search over values.
It is a good default. Fix the priors when you want to compare models with
the same assumptions, or when you have a reason to impose a value (for
example, a small \(\alpha\) because you know each text has one subject).

The learned values are in `lda.alpha_` and `lda.eta_` after training. A
learned \(\alpha\) is also informative on its own: in the
[tutorial](../tutorial.md), it went down to about 0.008, which says that each
text is about a single subject.

## What the model actually stores

Computing the exact answer is impossible for any realistic corpus, so LDA is
trained with an approximation called variational inference (Blei, Ng &
Jordan, 2003). Instead of a single \(\theta_d\) and \(\beta_k\), it keeps
distributions over them, each described by its own parameters:

- \(\gamma_d\), one per document, \(K\) numbers. Think of them as how many
  words of the document each topic explains, plus \(\alpha\). Normalised,
  they give the topic mixture that `transform` returns.
- \(\lambda_k\), one per topic, one number per word. Think of them as how many
  times each word was assigned to the topic in the whole corpus, plus
  \(\eta\). This is `components_`; normalised, it gives `get_topics()`.

## How training proceeds

ghulda uses online variational Bayes (Hoffman, Blei & Bach, 2010). It reads
the corpus in chunks and improves the topics after each chunk, instead of
reading everything before each improvement. For every chunk:

1. Inference: with the current topics fixed, find \(\gamma_d\) for each
   document of the chunk. This is an iterative computation: it starts from a
   random guess and repeats until \(\gamma_d\) changes by less than
   `gamma_threshold` (on average per topic), or `iterations` is reached. The
   documents are independent, so this step runs in parallel threads.
2. Priors: if `alpha` is learned, move it one step towards what the
   chunk's \(\gamma\) suggest.
3. Topic update: from the chunk, compute what \(\lambda\) would be if the
   whole corpus looked like this chunk. Then move \(\lambda\) part of the way
   there:

    \[
    \lambda \leftarrow (1 - \rho)\,\lambda + \rho\,\hat\lambda_{\text{chunk}}
    \]

    If `eta` is learned, move it one step too.

One run through all chunks is a pass. `fit` makes `passes` of them.

### The learning rate

\(\rho\) decides how far each update moves the topics:

\[
\rho = (\text{offset} + t)^{-\text{decay}}
\]

where \(t\) grows as training advances. Early on \(\rho\) is large and the
topics move quickly; later it shrinks and the topics settle. In the
[tutorial](../tutorial.md), \(\rho\) went from 0.41 on the first pass to 0.10 on
the last.

- `decay` (\(\kappa\) in the paper, default 0.5) sets how fast \(\rho\)
  shrinks. Values between 0.5 and 1 guarantee convergence.
- `offset` (\(\tau_0\), default 1) slows down the first updates. Larger
  values make the model less sensitive to the first chunks.
- `schedule` sets how \(t\) is counted. With `'per_pass'` (the default), \(t\)
  grows with each chunk of the first pass and then by one per pass. With
  `'hoffman'`, \(t\) counts every update, as in the paper, so \(\rho\) shrinks
  faster on later passes.

### Chunks and passes

A smaller `chunksize` means more updates per pass, each based on fewer
documents. On a small corpus this helps a lot: with 120 documents and the
default `chunksize=2000`, there is one update per pass. On a large corpus,
the default is fine, and larger chunks keep more threads busy during
inference.

More passes give the topics more updates to settle. Watch `Δ` in the progress
bar (the change of the topics in the last update) and the perplexity in
`lda.history_`: when both stop moving, more passes do not help.

## Measuring the fit

The model maximises a quantity called the evidence lower bound, a lower
bound on the log-probability of the corpus. `lda.score(corpus)` returns it.
Perplexity rescales it per word:

\[
\text{perplexity} = \exp\left(-\frac{\text{bound}}{\text{number of words}}\right)
\]

A perplexity of 200 means the model is about as uncertain, at each word, as
if it had to pick uniformly among 200 words. Lower is better, but perplexity
does not measure whether topics make sense to a person. For that, see
[coherence](coherence.md#the-five-measures).

## References

- Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993-1022.
- Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
  Dirichlet Allocation. In *Advances in Neural Information Processing Systems
  23*.
- Wallach, H. M., Mimno, D. M. and McCallum, A. (2009). Rethinking LDA: Why
  Priors Matter. In *Advances in Neural Information Processing Systems 22*.
- Minka, T. P. (2000). *Estimating a Dirichlet distribution*. Technical report
  (revised 2003, 2009 and 2012).

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
