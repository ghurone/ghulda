# Choosing parameters

This page gives starting values and explains when to change them. They are
starting points, not rules: every corpus is different, and the final check is
always to read the topics.

## Order of importance

Roughly, from the decisions that change the topics most to those that change
them least:

1. Preprocessing: which words reach the model.
2. Vocabulary filtering: `no_below`, `no_above`.
3. Number of topics.
4. Training length: `passes` and `chunksize`.
5. Priors: `alpha` and `eta`.
6. Everything else.

Spend your time in that order. Tuning `decay` on a corpus full of generic
words will not fix the topics.

## Preprocessing

Start with:

```python
Tokenizer(stopwords=True)
Phrases(min_count=5, threshold=0.4, scoring="npmi")     # then mode="merge"
```

Train a first model, read the topics, and add to `extra_stopwords` the words
that show up in many topics without saying anything about them. Two or three
rounds are normal.

Keep the parts of speech at their default (nouns, proper nouns, adjectives
and verbs) unless the topics are too vague; then try nouns and proper nouns
only.

## Vocabulary filtering

| corpus size | `no_below` | `no_above` |
|---|---|---|
| hundreds of documents | 2 to 3 | 0.5 |
| thousands | 5 to 10 | 0.5 |
| hundreds of thousands | 20 or more, or a fraction such as 0.0005 | 0.3 to 0.5 |

`no_below` removes typos and very rare words, which shrinks the matrix and
speeds up training without changing the topics much. `no_above` removes words
present in a large part of the corpus; lowering it to 0.3 is a quick way to
remove generic words, but check that no theme word goes with them (in a
corpus about health, `health` may be in 60% of the documents and still be
useful).

`keep_n` (default 100,000) rarely matters, since `no_below` usually leaves
fewer words than that.

To compare a few filters together with the number of topics, use
[`grid_search`](grid-search.md).

## Number of topics

Two forces pull in opposite directions. Too few topics merge distinct
subjects; too many split one subject into near copies or create topics
made of leftovers.

1. Decide what granularity your question needs. "Which areas of law does
   this court decide on?" needs fewer topics than "which legal arguments
   appear in tax cases?".
2. Run `grid_search` over a wide range with a coarse step, for example
   `range(5, 61, 5)`.
3. Narrow to two or three candidates around the coherence peak, and read
   their topics.
4. Train the chosen value with three to five seeds. If the topics stay
   recognisable across seeds, the choice is stable.

A good topic has a name you can give it in a few words, and its top documents
(the rows of `transform` with the highest weight for it) are about that.

## Passes and chunksize

The topics change after every chunk, so what matters is the total number of
updates, `passes × ceil(n_docs / chunksize)`, and how many documents each
update sees.

| corpus size | `chunksize` | `passes` |
|---|---|---|
| hundreds of documents | 10 to 50 | 50 to 200 |
| thousands | 200 to 1000 | 20 to 50 |
| tens of thousands or more | 2000 (default) | 10 to 20 |

To check that training has converged, look at `lda.history_`:

```python
[(h["pass"], round(h["perplexity"], 1), round(h["topic_diff"], 4)) for h in lda.history_[-5:]]
```

If perplexity and `topic_diff` still fall at the last passes, train longer.

!!! warning "Shuffle sorted corpora"
    The model learns from chunks in the order of the corpus. If the
    documents are sorted (by date, source or category), the first chunks
    pull the topics towards one part of the data. Shuffle the documents
    before building the corpus:

    ```python
    import random
    random.Random(42).shuffle(docs)
    ```

## Priors

Start with both priors learned:

```python
LDA(alpha="auto", eta="auto")
```

Change this when:

- One topic takes most of the weight in most documents. Learned asymmetric
  alpha can let a generic topic grow. Try `learn_alpha="symmetric"`, or fix
  alpha (`alpha=0.1`).
- You compare models and want the same assumptions in all of them. Fix the
  priors (for example `alpha=0.1, eta=0.01`), or learn them in every model.
- You know each document has one subject (short texts, headlines). A small
  fixed alpha (`0.01` to `0.05`) states that directly.

Report the priors you used in your thesis or paper; they change the result.

## Inference settings

`iterations=50` and `gamma_threshold=0.001` suit most corpora. For long
documents (thousands of words each), raising `iterations` to 100 or 200 can
help, since each document needs more steps to settle. The cost grows only for
documents that have not converged.

## Learning rate

`decay=0.5`, `offset=1.0` and `schedule="per_pass"` rarely need changing.
`offset` above 1 (for example 10 or 64) reduces the influence of the first
chunks, which helps when the corpus cannot be shuffled. `schedule="hoffman"`
makes `rho` shrink faster after the first pass, which settles the topics
sooner on large corpora.

## Reproducibility

- Always set `random_state` in work you will report.
- `n_jobs` does not change the result, so you can train on a laptop and on a
  server and get the same model.
- Save the model (`lda.save`) together with the preprocessing settings and
  the dictionary (`dictionary.save`).
- Record the version of ghulda (`ghulda.__version__`) and of the spaCy model.
