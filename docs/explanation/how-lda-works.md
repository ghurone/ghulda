# How LDA works

A topic model reads a collection of texts and finds groups of words that are
used together. The example throughout is the model trained on the 120 news
texts of the [tutorial](../tutorial.md), and the figures show its real
topics and numbers. Percentages and averages are all the statistics you
need; each formula comes after the idea it expresses, and you can skip it.

## The idea

Give LDA a pile of texts and a number, say 4, and it returns 4 lists of
words that tend to be used together, plus, for each text, how much of it
belongs to each list. The lists are called topics. In the tutorial, LDA
received 120 short news texts and returned four topics that a reader can
name at once, although it was never told what the texts were about: economy
(`inflation`, `fall`, `interest_rate`), health (`hospital`, `open`,
`patient`), football (`team`, `league`, `fan`) and education (`student`,
`school`, `teacher`).

LDA stands for Latent Dirichlet Allocation (Blei, Ng & Jordan, 2003).
"Latent" means hidden: the topics are never observed, only inferred.
"Dirichlet" is the name of a probability distribution explained
[below](#the-dirichlet-distribution-a-machine-that-draws-mixtures).

## The story LDA tells

LDA starts from a story about how texts could have been written. Blei (2012)
calls it "the imaginary random process by which the model assumes the
documents arose". Nobody writes like this, but the story is simple enough to
run backwards, and running it backwards is how the topics are found.

The story has two ingredients. A topic is a list of every word in the
vocabulary with a probability: the economy topic gives 3% to `inflation`,
2.8% to `fall` and almost nothing to `goal`. A text has a mixture of topics:
text 56, about students protesting against a price increase at the
university restaurant, is 61% economy and 39% education.

<figure class="gf-figure">
--8<-- "lda-generative.svg"
<figcaption>The story, with two real topics and the real mixture of text 56.
The six word picks on the right are one possible run of the story.</figcaption>
</figure>

To write a text, the story:

1. draws the text's mixture of topics (61% economy, 39% education);
2. for each word of the text:
    1. picks a topic using the mixture as the odds, like a loaded die
       (economy, with probability 0.61);
    2. picks a word using that topic's probabilities (`price`, say).

The order in which words come out plays no part. Blei (2012) calls this the
"bag of words" assumption: "the order of the words in the document does not
matter". LDA only needs to know how many times each word appears in each
text, which is why its input is a table of word counts (the `Corpus`).

In symbols: topic \(k\) is \(\beta_k\), a list of probabilities over the
vocabulary; the mixture of text \(d\) is \(\theta_d\), a list of \(K\)
numbers that add up to 1. For each word position, a topic \(z\) is drawn
with probabilities \(\theta_d\), and then a word \(w\) with probabilities
\(\beta_z\).

## The same story as tables

The same story can be drawn as tables. The counts we observe form a large
table, one row per text and one column per word: 120 rows and 265 columns
in the tutorial. LDA explains it with two smaller tables: one row of topic
mixtures per text (120 × 4), and one row of word probabilities per topic
(4 × 265).

<figure class="gf-figure">
--8<-- "lda-matrices.svg"
<figcaption>Six texts and nine words from the tutorial. Bottom right: real
counts. Bottom left: the mixtures the model found; text 56 and text 99 mix
two topics. Top: each topic's probability for each word (darker is more
probable).</figcaption>
</figure>

Read the figure row by row. Text 0 is all football, and the football row of
the topic table puts its weight on `team` and `league`: those are the words
text 0 contains. Text 56 is part economy, part education, so it is expected
to contain words from both rows, and it does: `increase` and `student`.

The expected number of times word \(w\) appears in text \(d\), which has
\(N_d\) words, is

\[
N_d \sum_{k=1}^{K} \theta_{dk}\,\beta_{kw},
\]

the mixture of the text multiplied by the topic table. Finding topics
amounts to finding the two small tables whose product comes closest to the
counts.

## Running the story backwards

We only see the words. Training searches for topics and mixtures that make
the observed words likely under the story. Two wishes pull against each
other:

- each text would like to use few topics, so that its mixture is simple;
- each topic would like to use few words, so that its probabilities are
  concentrated.

Grouping words that appear in the same texts satisfies both wishes at once.
`team`, `league` and `fan` appear together in many texts, so a topic made of
them lets each of those texts use that one topic. Words that share texts end
up in the same topic, and a group of words that share texts is usually what
a reader calls a theme.

## The two priors

Before seeing any text, the model needs to know how mixed the texts are
likely to be, and how concentrated the topics. These two expectations are
the priors, set by two numbers called \(\alpha\) (alpha) and \(\eta\)
(eta). Both are parameters of a Dirichlet distribution.

### The Dirichlet distribution: a machine that draws mixtures

A mixture of three topics, such as 70% economy, 20% health, 10% football,
can be drawn as a point in a triangle. Each corner is a text about a single
topic; the centre is an even mix of all three; a point near an edge mixes
the two topics of that edge. The Dirichlet distribution is a machine that
throws points into this triangle, and its parameter \(\alpha\) decides
where they land.

<figure class="gf-figure">
--8<-- "dirichlet-triangles.svg"
<figcaption>300 mixtures of three topics drawn from a Dirichlet distribution
for each value of α (fixed random seed).</figcaption>
</figure>

With \(\alpha = 0.1\), almost every point sits in a corner or on an edge:
most texts are about one topic, a few about two. With \(\alpha = 1\), every
mixture is as likely as any other. With \(\alpha = 10\), the points crowd
the centre: every text mixes everything.

The formula shows why. For a mixture \(\theta\) of \(K\) topics, the
Dirichlet density is proportional to

\[
\theta_1^{\,\alpha - 1}\,\theta_2^{\,\alpha - 1} \cdots \theta_K^{\,\alpha - 1}.
\]

When \(\alpha < 1\) the exponents are negative, and a small \(\theta_k\)
raised to a negative power is large, so mixtures with some topics near zero
are favoured: the corners. When \(\alpha > 1\) the exponents are positive and
small \(\theta_k\) are penalised: the centre. The triangle has as many
corners as there are topics; with four topics it becomes a tetrahedron, and
beyond that it cannot be drawn, but the behaviour is the same.

### alpha: topics per document

\(\alpha\) is the Dirichlet parameter for the mixture of each text:

- small \(\alpha\) (0.01): each text uses one or two topics;
- \(\alpha = 1\): every mixture is equally likely, from pure to fully mixed;
- large \(\alpha\) (10): every text uses all topics in similar amounts.

Short single-subject texts, such as headlines or tweets, call for small
values. Long texts that touch several subjects, such as parliamentary
speeches or theses, call for larger values.

An asymmetric \(\alpha\) gives each topic its own value. A topic with a
larger value appears in more texts. Real collections often have a few broad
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

\(\eta\) is the Dirichlet parameter for the topics themselves: each topic
is a mixture of words, drawn with \(\eta\).

<figure class="gf-figure">
--8<-- "eta-bars.svg"
<figcaption>Two topics over a vocabulary of 20 words, drawn from a Dirichlet
distribution with a small and a large η (fixed random seed) and sorted from
the most to the least probable word.</figcaption>
</figure>

- Small \(\eta\): each topic puts its probability on few words, so topics are
  sharp and easy to tell apart.
- Large \(\eta\): each topic spreads its probability over many words, so
  topics overlap more.

The default is \(1/K\) for every word, 0.25 in the tutorial. With
`eta="auto"` the model learns one value per word, shared by all topics.
Words used across many themes end up with a larger value, which spreads them
over the topics instead of letting one topic claim them. In the tutorial,
the largest learned values went to `rise` (1.30), `open` (1.22), `public`
(1.21) and `city` (1.08): words that news about every theme uses. The median
over the 265 words is 0.26.

### Fixed or learned?

A learned prior adapts to the collection and spares you a search over
values, so it is a good default. Fix the priors when you want to compare
models under the same assumptions, or when you have a reason to impose a
value, for example a small \(\alpha\) because you know each text has one
subject.

The learned values are in `lda.alpha_` and `lda.eta_` after training. A
learned \(\alpha\) is informative on its own: in the tutorial it went down
to about 0.008 for every topic, which says that each text is about a single
subject. Wallach, Mimno & McCallum (2009) found that an asymmetric prior on
the mixtures (\(\alpha\)) "has substantial advantages over a symmetric
prior", while an asymmetric prior on the topics (\(\eta\)) "provides no real
benefit". Minka (2000) gives the method ghulda uses to learn both.

## One text, worked by hand

Text 56 shows how the model splits a text between topics. Two of its words,
`campus` and `restaurant`, appear in only one text of the collection, so the
vocabulary filter of the tutorial (`no_below=2`) removed them and the model
never saw them. For each remaining word, the model estimates how much of it
each topic explains.

<figure class="gf-figure">
--8<-- "lda-by-hand.svg"
<figcaption>Text 56 word by word: the share of each word explained by each
topic, and the resulting mixture of the text. Health and football get less
than 1% everywhere and are left out.</figcaption>
</figure>

`price`, `high`, `review` and `increase` go to economy: in the rest of the
collection they appear almost only in economy texts. `university`,
`student` and `rector` go to education, for the same reason. `protest` and
`promise` are split between the two topics the text already uses: they
belong to neither theme in particular (`protest` also appears in a football
text, `promise` in health and football texts). Adding up the shares gives
the mixture of the text: 61% economy, 39% education.

The share of topic \(k\) in word \(w\) of text \(d\) is

\[
\phi_{dwk} \propto \exp\!\big(\mathbb{E}[\log \theta_{dk}]\big)\,
                   \exp\!\big(\mathbb{E}[\log \beta_{kw}]\big),
\]

the weight of the topic in the text times the weight of the word in the
topic, rescaled so that the shares of a word add up to 1 (Hoffman, Blei &
Bach, 2010). The two pull on each other: a topic that explains many words of
the text gets a larger weight, which makes it explain more words. The model
repeats the two steps until the mixture stops changing.

## What the model stores

The exact answer cannot be computed for any realistic collection, so LDA
is trained with an approximation called variational inference (Blei, Ng &
Jordan, 2003). Instead of a single mixture per text and a single list per
topic, it keeps, for each, a set of numbers that describe a whole range of
plausible values:

- \(\gamma_d\), one per text, \(K\) numbers. Think of them as how many words
  of the text each topic explains, plus \(\alpha\). Rescaled to add up to 1,
  they give the mixture that `transform` returns.
- \(\lambda_k\), one per topic, one number per word. Think of them as how
  many times each word was assigned to the topic in the whole collection,
  plus \(\eta\). This is `components_`; rescaled, it gives `get_topics()`.

## How training proceeds

ghulda uses online variational Bayes (Hoffman, Blei & Bach, 2010). It reads
the collection in chunks and improves the topics after each chunk, instead
of reading everything before each improvement.

<figure class="gf-figure">
--8<-- "training-loop.svg"
<figcaption>One update of the topics, repeated for every chunk.</figcaption>
</figure>

For every chunk:

1. Inference: with the current topics held fixed, find the mixture
   \(\gamma_d\) of each text in the chunk, as in the worked example above.
   This is repeated until \(\gamma_d\) changes by less than
   `gamma_threshold` (on average per topic), or `iterations` is reached. The
   texts do not depend on each other here, so this step runs in parallel
   threads.
2. Priors: if `alpha` is learned, move it one step towards what the chunk
   suggests.
3. Topic update: from the chunk, compute what the topics would be if the
   whole collection looked like this chunk, \(\hat\lambda\). Then move the
   topics part of the way there:

    \[
    \lambda \leftarrow (1 - \rho)\,\lambda + \rho\,\hat\lambda .
    \]

    If `eta` is learned, move it one step too.

One run through all the chunks is a pass, and `fit` makes `passes` of them.
In the tutorial a chunk holds 20 texts, so a pass makes 6 updates, and 100
passes make 600.

### The learning rate

\(\rho\) (rho) is the share of the way the topics move at each update.

<figure class="gf-figure">
--8<-- "rho.svg"
<figcaption>ρ at each of the 600 updates of the tutorial, with the default
settings and with schedule='hoffman'.</figcaption>
</figure>

Early on \(\rho\) is large and the topics move quickly; later it shrinks and
the topics settle. It is computed as

\[
\rho = (\text{offset} + t)^{-\text{decay}},
\]

where \(t\) counts how far training has gone.

- `decay` (\(\kappa\) in the paper, default 0.5) sets how fast \(\rho\)
  shrinks. Hoffman et al. (2010) prove convergence for values above 0.5 and
  up to 1; the default sits at the edge of that range and is the value
  earlier versions of ghulda used.
- `offset` (\(\tau_0\), default 1) slows down the first updates. Larger
  values make the model less sensitive to the first chunks.
- `schedule` sets how \(t\) is counted. With `'per_pass'` (the default),
  \(t\) grows with each chunk of the first pass and then by one per pass. With
  `'hoffman'`, \(t\) counts every update, as in the paper, so \(\rho\) shrinks
  faster on later passes. In the tutorial, \(\rho\) ends at 0.097 with
  `'per_pass'` and would end at 0.041 with `'hoffman'`.

### Chunks and passes

A smaller `chunksize` means more updates per pass, each based on fewer
texts. On a small collection this helps a lot: with 120 texts and the
default `chunksize=2000`, there is a single update per pass. On a large
collection the default is fine, and larger chunks keep more threads busy
during inference.

### Watching the topics take shape

In the tutorial, the four topics took shape at different speeds.

<figure class="gf-figure">
--8<-- "tutorial-passes.svg"
<figcaption>The four most probable words of each topic of the tutorial
after 1, 5, 10, 25 and 100 passes.</figcaption>
</figure>

Economy, health and education are recognisable after the first pass. The
fourth topic starts as leftovers (`open`, `city`, `student`, `government`)
and is still mixed after ten passes; by pass 25 it has become football.
The perplexity, a measure of fit explained [below](#measuring-the-fit), falls
from 3,132 to 230 in the first 30 passes, and only to 212.5 in the other 70.

<figure class="gf-figure">
--8<-- "perplexity.svg"
<figcaption>Perplexity after each pass of the tutorial, on a logarithmic
scale.</figcaption>
</figure>

Watch `Δ` in the progress bar (the change of the topics in the last
update) and the perplexity in `lda.history_`: when both stop moving, more
passes do not help.

## Reading the results

- The top words of a topic (`lda.top_words`, `lda.print_topics`) are its
  most probable words. Their probabilities look small, 3% for `inflation`,
  because each topic spreads its probability over the whole vocabulary of
  265 words. Read them by their ranking, and by how much the top words of
  one topic differ from those of the others.
- The topics come out numbered, but the numbers carry no meaning: another
  seed gives the same topics in another order. Naming the topics is the
  reader's job.
- The mixture of a text (`lda.transform`, `lda.get_document_topics`) says
  how much of the text each topic explains. In the tutorial, 114 of the 120
  texts get more than 99% in one topic, because each text is about a single
  theme. Text 56 is one of the six that mix two.
- `lda.alpha_` and `lda.eta_` describe the collection as a whole: a small
  learned \(\alpha\) says texts are about one topic each; words with a large
  learned \(\eta\) are words used across themes.

## Measuring the fit

Training maximises a quantity called the evidence lower bound, a lower
bound on the log-probability of the collection under the story.
`lda.score(corpus)` returns it. Perplexity rescales it per word:

\[
\text{perplexity} = \exp\left(-\frac{\text{bound}}{\text{number of words}}\right).
\]

A perplexity of 200 means the model is about as uncertain, at each word, as
if it had to pick uniformly among 200 words. Lower is better, but
perplexity does not measure whether the topics make sense to a person
(Chang et al., 2009). For that, see
[coherence](coherence.md#the-five-measures).

## Further reading

Blei (2012) is a short introduction to topic models for a general
scientific audience, by one of the authors of LDA. Its examples come from a
100-topic model of 17,000 articles from the journal *Science*.

## References

- Blei, D. M. (2012). Probabilistic topic models. *Communications of the
  ACM*, 55(4), 77-84. doi:10.1145/2133806.2133826.
- Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993-1022.
- Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C. and Blei, D. M. (2009).
  Reading Tea Leaves: How Humans Interpret Topic Models. In *Advances in
  Neural Information Processing Systems 22*.
- Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
  Dirichlet Allocation. In *Advances in Neural Information Processing Systems
  23*.
- Minka, T. P. (2000). *Estimating a Dirichlet distribution*. Technical report
  (revised 2003, 2009 and 2012).
- Wallach, H. M., Mimno, D. M. and McCallum, A. (2009). Rethinking LDA: Why
  Priors Matter. In *Advances in Neural Information Processing Systems 22*.

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
