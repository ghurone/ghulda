# Train and use a model

```python
from ghulda import LDA

lda = LDA(n_topics=20, alpha="auto", eta="auto", passes=20, random_state=42)
lda.fit(corpus)
```

The API follows scikit-learn: settings go in the constructor, data goes in
`fit`. Every setting and method is described in the
[API reference](../reference/lda.md); what the settings mean inside the model
is in [How LDA works](../explanation/how-lda-works.md), and which values to
choose in [Choose parameters](choose-parameters.md).

## Set the main options

Most work needs only a few settings:

- `n_topics`: how many topics to find. [Evaluate a model](evaluate.md#choose-the-number-of-topics)
  shows how to compare several values.
- `alpha` and `eta`: the two priors. `"auto"` learns them from the data,
  which is a good default; [How LDA works](../explanation/how-lda-works.md#the-two-priors)
  explains what they control and the other options.
- `passes` and `chunksize`: how long training runs. One pass is rarely
  enough; small corpora also need smaller chunks
  ([Choose parameters](choose-parameters.md#passes-and-chunksize)).
- `random_state`: an int makes the result reproducible.

Some combinations of priors:

```python
LDA(alpha="auto")                                  # learn alpha, one value per topic
LDA(alpha="auto", learn_alpha="symmetric")         # learn a single alpha
LDA(alpha="asymmetric", learn_alpha=True)          # start asymmetric, then learn
LDA(alpha=0.05, eta=0.01)                          # fixed values
LDA(alpha="auto", eta="auto")                      # learn both
```

`n_jobs` sets the number of threads (`-1`, the default, uses all of them).
It changes the speed but never the result.

## Train

`fit(corpus)` trains from scratch; anything learned before is discarded.
It accepts a `Corpus`, a scipy sparse matrix or a bag of words. With a
matrix or a bag of words, pass the vocabulary with `vocab=` to see words in
the results:

```python
lda.fit(matrix, vocab=dictionary)
```

### Train in pieces

`partial_fit(corpus)` makes one more pass over `corpus`, continuing from the
current state. Use it to add new documents to a trained model, or to train on
a corpus too large for memory, one piece at a time:

```python
lda = LDA(n_topics=50, random_state=42)
for part in read_corpus_in_parts():      # your own generator of Corpus objects
    lda.partial_fit(part)
```

Every piece must use the same dictionary.

### Check that training converged

During training the progress bar shows the perplexity and `Δ`, the mean
change of the topics in the last update. Both are kept in `lda.history_`,
one entry per pass:

```python
lda.history_[-1]      # last pass of the tutorial's model
# {'pass': 100, 'topic_diff': 0.0779, 'rho': 0.0971, 'perplexity': 212.53, 'seconds': 0.0048}
```

When perplexity and `topic_diff` stop changing, more passes will not help.
By default the perplexity in the bar is an approximation that costs almost
nothing; `eval_perplexity="exact"` computes the exact value every
`eval_every` passes, at the cost of an extra inference.

## Read the topics

```python
lda.print_topics(10)
```

```text
  0: 0.030*inflation + 0.028*fall + 0.025*interest_rate + ...
  1: 0.039*hospital + 0.027*open + 0.027*patient + ...
```

| method | returns |
|---|---|
| `print_topics(n=10)` | prints the top `n` words of each topic |
| `top_words(n=10, topic=None)` | `[[(word, prob), ...], ...]`, one list per topic, or only `topic`'s list |
| `top_word_ids(n=10)` | array `(n_topics, n)` of word ids |
| `get_topics()` | array `(n_topics, n_words)`; row `k` is topic `k`'s distribution over words |

The topic numbers carry no meaning; another seed gives the same topics in a
different order.

## Get the topics of documents

```python
theta = lda.transform(corpus)          # array (n_docs, n_topics), rows sum to 1
theta[0].argmax()                      # main topic of the first document
```

`transform` works on any documents that use the same dictionary, including
documents not seen in training. It is deterministic: the same input always
gives the same output.

For a single document, given as tokens or as a bag of words:

```python
lda.get_document_topics(["hospital", "open", "place", "doctor", "nurse"])
# [(1, 0.995...)]     topic 1 is health in the tutorial's model
```

Topics below `minimum_probability` (default 0.01) are left out. New texts
must go through the same `Tokenizer` and `Phrases` as the training texts.

## Save and load

```python
lda.save("model.npz")
lda = LDA.load("model.npz")
```

The `.npz` file holds numpy arrays and JSON metadata: settings, vocabulary,
history and the state of the random generator. It uses no pickle, so it is
safe to open files from other people. After `load`, `partial_fit` continues
exactly as the original model would have.

Keep the dictionary and the preprocessing settings with the model, since new
texts must be processed the same way:

```python
dictionary.save("dictionary.json")
```
