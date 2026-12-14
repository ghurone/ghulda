# Evaluate a model

There is no single number that says a topic model is good. Three kinds of
measures help, and they answer different questions:

- coherence asks whether the top words of each topic belong together;
- diversity asks whether the topics are different from each other;
- perplexity asks how well the model predicts the words of the texts.

A model can predict words well and still have topics a person cannot name,
so look at more than one, and always read the topics themselves.
[Coherence measures](../explanation/coherence.md) explains what each measure
computes and why `c_npmi` is the default.

## Compute the coherence

```python
lda.coherence(texts=docs)                     # mean over topics, c_npmi
lda.coherence(texts=docs, per_topic=True)     # one value per topic
lda.coherence("u_mass", corpus=corpus)        # another measure
```

Pass as `texts` the same documents used for training, after `Phrases`, so the
topic words can be found in them. Every measure except `'u_mass'` needs
them; `'u_mass'` needs only the corpus.

To find the weakest topics:

```python
scores = lda.coherence(texts=docs, per_topic=True)
scores.argsort()[:3]          # the three least coherent topics
```

The function form can also score topics that did not come from a model:

```python
from ghulda import coherence

coherence(topics=[["team", "goal", "league"], ["interest_rate", "inflation", "bank"]],
          dictionary=dictionary, texts=docs)
```

Compare models with the same measure, the same `topn` (words per topic,
default 20) and the same texts. If some top words never appear in `texts`, a
warning lists them and the coherence of their topics becomes `inf` or `nan`;
this usually means the texts were processed differently from the training
texts.

## Compute the diversity

```python
lda.topic_diversity()               # top 25 words per topic

from ghulda import topic_diversity
topic_diversity(lda, topn=10)
```

Diversity is the share of distinct words among the top words of all topics,
from `1 / n_topics` (all topics alike) to 1 (no word shared). The tutorial's
model scores 0.91. A low value usually means too many topics. Use it next to
coherence, not instead of it: a model of unrelated random words would have
perfect diversity.

## Compute the perplexity

```python
lda.perplexity(corpus)     # lower is better
lda.score(corpus)          # the bound itself; higher is better
```

Perplexity is `exp(-bound / number_of_words)`. Roughly, it is the number of
words the model hesitates between when it predicts each word.

On the training corpus it only measures fit to words the model has already
seen, and its trend as you add topics depends on the corpus (in the tutorial
it rises from 4 topics on). To compare numbers of topics, compute it on
documents left out of training:

```python
train, test = corpus[:900], corpus[900:]
lda.fit(train)
lda.perplexity(test)
```

Lower perplexity does not mean more interpretable topics; Chang et al.
(2009) found that the two often disagree.

## Choose the number of topics

`grid_search` trains one model per setting and computes all three kinds of
measure. Given a corpus, it varies only the model settings:

```python
from ghulda import grid_search

result = grid_search(corpus, {"n_topics": [2, 3, 4, 5, 6, 8]}, texts=docs,
                     seeds=[2], topn=10,
                     passes=100, chunksize=20, alpha="auto", eta="auto")
result.summary[["n_topics", "c_npmi_mean", "diversity_mean", "perplexity_mean"]].round(3)
```

```text
   n_topics  c_npmi_mean  diversity_mean  perplexity_mean
0         2       -0.239           0.960          221.968
1         3       -0.130           0.907          213.073
2         4        0.055           0.910          198.200
3         5       -0.013           0.928          285.529
4         6       -0.145           0.933          342.138
5         8       -0.077           0.920          349.588
```

(This is the 120-text corpus of the [tutorial](../tutorial.md).)

Then look at the candidates:

```python
result.best_model.print_topics(10)
```

Use the table to narrow the choice to two or three values, then read the
topics of each and keep the model whose topics you can name and that answers
your research question. To also vary the vocabulary filters, compare several
coherence measures or try several seeds, see [Search settings](grid-search.md).

For a thesis or a paper, a small human check helps: Chang et al. (2009)
propose the word intrusion test, where a word from another topic is mixed
into a topic's top words and readers try to spot it.

## References

- Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C. and Blei, D. M. (2009).
  Reading Tea Leaves: How Humans Interpret Topic Models. In *Advances in Neural
  Information Processing Systems 22*.

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
