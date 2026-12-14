# Grid search

`grid_search` trains one model for every combination of settings, with one or
more seeds, and scores every model by coherence (one or more measures) and by
topic diversity. The settings can be any `LDA` parameter and, when you give
it tokenised documents, the vocabulary filters of `filter_extremes`
(`no_below`, `no_above`, `keep_n`).

```python
from ghulda import grid_search

result = grid_search(
    docs,                                   # tokenised documents, after Phrases
    param_grid={
        "n_topics": [3, 4, 5],
        "no_below": [2, 3],
        "no_above": [0.3, 0.5],
    },
    seeds=[1, 2, 3, 4],
    coherence=["c_npmi", "c_uci", "c_v"], topn=10,
    passes=100, chunksize=20, alpha="auto", eta="auto",   # fixed for every model
    checkpoint="news_search",
)
```

The outputs on this page come from this call, on the 120 texts of the
[tutorial](../tutorial.md). It took 10 seconds.

## Two kinds of input

`data` can be:

- tokenised documents, as above. `grid_search` builds the dictionary and the
  corpus itself, and the grid can vary the vocabulary filters;
- a `Corpus` you built yourself, for example after `remove_tokens` or with
  filters that `filter_extremes` cannot express. The vocabulary is then the
  corpus's own, and the grid varies only `LDA` settings. Pass the documents
  the corpus came from as `texts=`, for the coherence:

    ```python
    result = grid_search(corpus, {"n_topics": [2, 3, 4, 5, 6, 8]}, texts=docs,
                         seeds=[2], topn=10, passes=100, chunksize=20,
                         alpha="auto", eta="auto")
    ```

    The [tutorial](../tutorial.md#8-evaluate-and-choose-the-number-of-topics)
    uses this form.

## What gets trained

`param_grid` lists the values to try. Every combination of those values is
trained once per seed. Settings that do not vary go as ordinary keyword
arguments (`passes=100` above). With tokenised documents, vocabulary filters
that appear nowhere take the defaults of `filter_extremes`: `no_below=5`,
`no_above=0.5`, `keep_n=100000`.

The full dictionary and the full matrix of word counts are built once. Each
combination of filters then selects the columns of the words it keeps, with
no new tokenisation or counting, and its vocabulary serves every `n_topics`,
every seed and every other setting.

Two combinations of filters can keep exactly the same words. In the example,
no word appears in more than 30% of the texts, so `no_above=0.3` and
`no_above=0.5` give the same vocabulary. `grid_search` detects this and
trains those models only once; both rows of the results show the same scores
and the same `vocab_id`. The example has 48 rows but trained 24 models.

The number of models trained is:

```text
distinct vocabularies × combinations of the other settings × seeds
```

Count it before starting a large search. Models run one after another, and
each one uses all cores (see [Parallelism](#parallelism)).

## Reading the results

```python
result
```

```text
GridSearchResult(n_runs=48, best_params={'no_below': 2, 'no_above': 0.3, 'n_topics': 4}, best_seed=1, best_score=0.0417, measure='c_npmi', best_by='mean')
```

`result.summary` has one row per combination:

```python
cols = ["n_topics", "no_below", "no_above", "vocab_id", "n_words", "c_npmi_mean", "c_npmi_std",
        "c_uci_mean", "c_v_mean", "diversity_mean", "best_seed"]
result.summary.sort_values("c_npmi_mean", ascending=False)[cols].head(6).round(3)
```

```text
   n_topics  no_below  no_above  vocab_id  n_words  c_npmi_mean  c_npmi_std  c_uci_mean  c_v_mean  diversity_mean  best_seed
1         4         2       0.3         0      265        0.042       0.026      -3.657     0.501           0.898          1
4         4         2       0.5         0      265        0.042       0.026      -3.657     0.501           0.898          1
2         5         2       0.3         0      265       -0.047       0.050      -5.637     0.421           0.932          2
5         5         2       0.5         0      265       -0.047       0.050      -5.637     0.421           0.932          2
7         4         3       0.3         1      158       -0.077       0.086      -6.164     0.426           0.955          3
10        4         3       0.5         1      158       -0.077       0.086      -6.164     0.426           0.955          3
```

| column | content |
|---|---|
| `vocab_id` | rows with the same id used the same vocabulary |
| `n_words` | size of that vocabulary |
| `n_seeds` | number of seeds |
| `<measure>_mean`, `<measure>_std` | mean and sample standard deviation over seeds (`nan` with one seed), for each coherence measure |
| `<measure>_max` | the best single model of the combination |
| `diversity_mean` | mean topic diversity over seeds |
| `best_seed` | seed with the highest value of the first measure |
| `perplexity_mean` | only when every combination has the same vocabulary |

`result.runs` has one row per trained model (combination and seed), with a
column per measure, `diversity` and the `seconds` it took.

The `_std` columns say how much a combination depends on the seed. Prefer a
combination with a slightly lower mean and a small deviation to one that was
lucky with one seed.

## Choosing by another measure

`best_params`, `best_seed` and `best_model` follow the first measure
(`c_npmi` here) and `best_by`. After the search you can ask for the best by
any measure or criterion:

```python
result.select("c_uci")                    # {'params': ..., 'seed': ..., 'score': ..., ...}
result.select("c_npmi", best_by="max")
result.best_model_for("c_uci")            # the model itself
```

In the example the three coherence measures agree: `c_npmi`, `c_uci` and
`c_v` all choose four topics with `no_below=2`, seed 1, by mean and by max.
Diversity alone would choose `no_below=3` (0.955 against 0.898), a
combination with much lower coherence, which is why it is a complement to
coherence and not a way to choose models. When measures agree, the choice is more reliable;
when they disagree, read the topics of each candidate.

`best_model_for` returns a model from memory when it has one and otherwise
retrains it from its seed. The search is deterministic, so the retrained
model is identical to the one trained during the search, and the grid does
not need to keep every model to offer this. Any row can be retrained the
same way:

```python
model = result.train({"no_below": 3, "no_above": 0.3, "n_topics": 5}, seed=2)
```

### The best model is a candidate, not an answer

```python
result.best_model.print_topics(6)
```

```text
  0: 0.033*inflation + 0.031*fall + 0.027*interest_rate + 0.025*high + 0.020*rise + 0.020*month
  1: 0.048*team + 0.030*league + 0.029*fan + 0.025*club + 0.025*player + 0.024*stadium
  2: 0.035*hospital + 0.025*open + 0.024*patient + 0.022*health_centre + 0.020*vaccine + 0.017*health
  3: 0.062*student + 0.052*school + 0.047*teacher + 0.026*university + 0.018*exam + 0.018*class
```

Here the search found the four themes. Within the winning combination,
though, coherence chose seed 1, which puts 96% of the texts in the topic of
their own theme, while seed 2 reaches 99% (seeds 3 and 4: 92% and 84%).
Coherence measures whether the top words occur together, not whether the
topics are the ones you care about, and on another corpus it can favour
fewer, broader topics. Read the topics of the top few rows, and of more than
one seed, before choosing.

The literature agrees. Chang et al. (2009) found that likelihood-based
measures such as perplexity often disagree with human judgements of topics.
Hoyle et al. (2021) and Doogan & Buntine (2021) found that automatic
coherence measures do not always agree with them either. Greene, O'Callaghan
& Cunningham (2014) propose choosing the number of topics by how stable the
topics are across runs, which is what several seeds let you inspect.

## Seeds and the best combination

`seeds` lists the seeds every combination is trained with. One seed is
faster; three to five show which combinations are stable.

`best_by` decides which combination is the best:

- `'mean'` (default): the highest mean over the seeds. It favours
  combinations that are good whatever the seed.
- `'max'`: the highest value of a single model, even if other seeds of the
  same combination did badly.

In both cases the best model is the seed with the highest value within the
best combination.

`keep_models` decides which models stay in memory: `'best'` (default) keeps
only `best_model`; `'all'` also puts every model trained in this call in the
`model` column of `result.runs`; `'none'` keeps none. Models not kept can
still be retrained exactly with `best_model_for` and `train`.

## Why there is no perplexity

When the vocabulary varies, `grid_search` does not compute perplexity.
Perplexity measures how hard it is to predict each word, and a smaller
vocabulary makes that easier: a model over 158 words will have a lower
perplexity than a model over 265 words even if its topics are no better.
When every combination uses the same vocabulary (always the case with a
`Corpus`), the perplexity on the training corpus appears as `perplexity` in
`runs` and `perplexity_mean` in `summary`.

Coherence is computed on the same texts for every vocabulary, so it can be
compared across them. Keep in mind that removing frequent words tends to
raise it, so part of a gain from a lower `no_above` comes from the measure
itself.

## Checkpoint

With `checkpoint="folder"`, the search saves its progress in that folder:

```text
news_search/
  grid.json          the settings of the search and a fingerprint of the data
  results.csv        one row per trained model, written as soon as it finishes
  best_model.npz     the best model so far
  best.json          its parameters, seed and score
```

If the search stops (an error, a closed laptop, a time limit on a cluster),
run the same call again. It reads `results.csv`, skips every model already
trained and continues. The final result is the same as in a single run, and
the best model too: when it was trained in an earlier session and its file
is missing, it is retrained from its seed, which gives the same model.

The folder belongs to one search. Calling `grid_search` with the same folder
but a different grid, other measures, other fixed settings, other seeds or
other data raises an error instead of mixing results; use a new folder.

`results.csv` can be opened in any spreadsheet. Its values are written as
JSON, so `2` and `2.0` stay distinct:

```text
no_below,no_above,n_topics,seed,n_words,c_npmi,c_uci,c_v,diversity,perplexity,seconds
2,0.3,3,1,265,-0.10132769484882342,-6.317616935335578,0.4193616893826872,0.88,null,0.40032449999125674
```

## Parallelism

Models are trained one after another, and each model spreads its work over
all cores (`n_jobs=-1`). Training several models at the same time would only
use the moments when a model runs its sequential steps; in a test with 8
models on 20,000 documents, it was about 25% faster, at the cost of more
memory and of depending on the threading layer numba was installed with. A
sequential search keeps memory low and writes the checkpoint in order.

To leave cores free for other work, set `n_jobs` as a fixed setting, for
example `n_jobs=-2`.

## All the options

Every parameter of `grid_search` and every method of its result is described
in the [API reference](../reference/evaluation.md).

## References

- Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C. and Blei, D. M. (2009).
  Reading Tea Leaves: How Humans Interpret Topic Models. In *Advances in Neural
  Information Processing Systems 22*.
- Doogan, C. and Buntine, W. (2021). Topic Model or Topic Twaddle?
  Re-evaluating Semantic Interpretability Measures. In *Proceedings of the 2021
  Conference of the North American Chapter of the Association for Computational
  Linguistics: Human Language Technologies*, 3824-3848.
  doi:10.18653/v1/2021.naacl-main.300.
- Greene, D., O'Callaghan, D. and Cunningham, P. (2014). How Many Topics?
  Stability Analysis for Topic Models. In *Machine Learning and Knowledge
  Discovery in Databases (ECML PKDD 2014)*, Lecture Notes in Computer Science,
  498-513. doi:10.1007/978-3-662-44848-9_32.
- Hoyle, A., Goel, P., Hian-Cheong, A., Peskov, D., Boyd-Graber, J. and
  Resnik, P. (2021). Is Automated Topic Model Evaluation Broken? The Incoherence
  of Coherence. In *Advances in Neural Information Processing Systems 34*.

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
