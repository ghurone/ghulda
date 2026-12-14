# Troubleshooting

## The first run is slow

The first call to `fit` in a new environment compiles the numba kernels,
which takes from a few seconds to a minute. The compiled code is cached in
`ghulda/__pycache__` (or, if that folder is read-only, in a cache folder of
your user), so later runs start immediately. To choose where the cache goes,
set the environment variable `NUMBA_CACHE_DIR`.

## Topics are full of generic words

Words such as `year`, `day`, `say` or `have` appear in many topics and push
the theme words down.

- Turn on `stopwords=True` in the `Tokenizer`.
- Add the words to `extra_stopwords` and tokenise again.
- Lower `no_above` in `filter_extremes`, for example to 0.3.
- Use `eta="auto"`: the learned eta gives a larger prior to words used by
  many topics, which spreads them instead of letting them dominate one.

## Several topics are almost the same

The model has more topics than the corpus has distinct subjects, so it splits
a subject in two. Lower `n_topics`, or compare a few values with
`grid_search`.

## One topic dominates every document

A broad topic made of generic words can take most of the weight everywhere.
Remove the generic words first (see above). If it persists, keep alpha
symmetric: `LDA(alpha="auto", learn_alpha="symmetric")` or a fixed
`alpha=0.1`.

## The topics change when I change the seed

Different seeds start from different random topics, and a small corpus does
not hold enough information to pull them all to the same answer.

- Give training more updates: a smaller `chunksize` and more `passes`.
- Remove generic words, which blur the boundaries between topics.
- Train with several seeds and report the topics that appear in most of
  them.

The [tutorial](../tutorial.md) corpus, with 120 texts, is in this situation.
With the seed used there, 99% of the texts land in the topic of their own
theme; over ten seeds with the same settings, the average was 87%, and the
worst seed reached 66%.

## Warning: "fewer than 10 updates in total"

Training made fewer than 10 updates (`passes × number of chunks`), which is
rarely enough. With the default `chunksize=2000`, a corpus of 1500 documents
is one chunk, so `passes=5` gives 5 updates. Lower `chunksize` or raise
`passes`.

## Warning: "topic words never appear in the texts"

`coherence` could not find some top words of the model in `texts`, so their
topics get `inf` or `nan`. The texts passed to `coherence` must be processed
exactly like the training texts, including `Phrases`: if the model has
`central_bank`, the texts must have it too.

## `top_words` shows numbers instead of words

The model has no vocabulary, because it was trained on a matrix or a bag of
words. Pass the dictionary when training:

```python
lda.fit(matrix, vocab=dictionary)
```

## `ValueError: X has N words, the model was trained with M`

The documents were converted with a different dictionary from the one used in
training, or the dictionary was filtered again after training. Keep the
training dictionary and use it for every new document:

```python
dictionary.save("dictionary.json")             # after filter_extremes
...
dictionary = Dictionary.load("dictionary.json")
new_corpus = dictionary.to_corpus(new_docs)
lda.transform(new_corpus)
```

## Running out of memory

- The model stores a few arrays of `n_topics × n_words` numbers. With 200
  topics and 100,000 words that is about 160 MB per array in float64. Use
  `dtype=np.float32`, or reduce the vocabulary with `no_below` and `keep_n`.
- The `Tokenizer` with `n_process=-1` loads one copy of the spaCy model per
  core. Use a smaller `n_process`.
- `coherence` with a large `topn` and many topics counts co-occurrences for
  every pair of top words. Lower `topn` or `n_jobs`.

## spaCy fails with several processes on Windows

On Windows, code that starts processes must be protected by a main guard.
Put the script's code inside:

```python
if __name__ == "__main__":
    docs = Tokenizer().tokenize_texts(texts)
```

In Jupyter, use `n_process=1`.

## Perplexity goes up when I add topics

Perplexity on the training corpus does not always fall with more topics,
and the variational bound it comes from is an approximation. Compare models
with perplexity on held-out documents, and give coherence and your own
reading of the topics more weight. See [Evaluation](evaluate.md#compute-the-perplexity).
