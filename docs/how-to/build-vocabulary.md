# Dictionary and Corpus

The model does not read words; it reads a matrix of counts with one row per
document and one column per word. The `Dictionary` decides which words become
columns and gives each one an id. The `Corpus` is the matrix.

```python
from ghulda import Dictionary

dictionary = Dictionary(docs)                         # docs: list of lists of tokens
dictionary.filter_extremes(no_below=5, no_above=0.5)
corpus = dictionary.to_corpus(docs)
```

## Dictionary

### Building

```python
docs = [["house", "street", "house"], ["street", "car"]]
dictionary = Dictionary(docs)

dictionary.token2id      # {'house': 0, 'street': 1, 'car': 2}
dictionary.dfs           # [1, 2, 1]   documents containing each token
dictionary.cfs           # [2, 2, 1]   total occurrences of each token
```

Ids follow the order in which tokens first appear; within a document, new
tokens are numbered alphabetically. The same documents always produce the
same ids.

To add documents later, use `dictionary.add_documents(more_docs)`.

### Filtering

A vocabulary built from raw tokens has two kinds of useless words:

- rare words, found in one or two documents: they cannot form a topic, and
  they make the matrix much larger;
- very common words, found in most documents: they appear in every topic and
  do not help to tell topics apart.

`filter_extremes` removes both:

```python
dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=100_000)
```

Both bounds accept a number of documents (an `int`) or a fraction of the
documents (a `float` between 0 and 1):

| | `int` | `float` |
|---|---|---|
| `no_below` | `5`: in at least 5 documents | `0.01`: in at least 1% of them (rounded up) |
| `no_above` | `1000`: in at most 1000 documents | `0.5`: in at most 50% of them (rounded down) |

`no_below=0` and `no_above=1.0` disable their bound. Watch the type:
`no_below=1.0` means every document, and `no_above=1` means one document.

```python
dictionary.filter_extremes(no_below=0.01, no_above=0.5)   # 1% to 50% of the documents
dictionary.filter_extremes(no_below=5, no_above=1000)     # 5 to 1000 documents
```

After the bounds, `keep_n` keeps only the most frequent tokens (by number of
documents); `None` keeps all of them. `keep_tokens` lists tokens that are
always kept, whatever their frequency:

```python
dictionary.filter_extremes(no_below=5, no_above=0.5, keep_tokens=["covid", "brexit"])
```

Ids are renumbered from 0 after filtering. A corpus built before filtering
still uses the old ids, so always call `to_corpus` after filtering.

Other ways to remove tokens:

```python
dictionary.remove_tokens(["year", "day"])     # by name; unknown names are ignored
dictionary.filter_tokens(bad_ids=[0, 7])     # by id
dictionary.filter_tokens(good_ids=[1, 2])    # keep only these ids
```

### Conversion

```python
dictionary.doc2bow(["street", "house", "street", "airplane"])   # [(0, 1), (1, 2)]
dictionary.doc2idx(["street", "house", "street", "airplane"])   # [1, 0, 1]
corpus = dictionary.to_corpus(docs)
```

Tokens that are not in the dictionary (`airplane` above) are dropped.

### Saving

```python
dictionary.save("dictionary.json")
dictionary = Dictionary.load("dictionary.json")
```

The file is plain JSON with the tokens in id order and their frequencies.

## Corpus

A `Corpus` holds a `scipy.sparse` CSR matrix of word counts and the
dictionary of its columns.

```python
corpus = dictionary.to_corpus(docs)
corpus                   # Corpus(n_docs=120, n_words=265, nnz=1038)
len(corpus)              # 120 documents
corpus.n_words           # 265 words
corpus.num_tokens        # total number of tokens
corpus.matrix            # the sparse matrix
corpus.dictionary        # the dictionary
```

`nnz` is the number of non-zero entries: the sum over documents of the
number of distinct words in each.

Slicing gives another `Corpus` with the same dictionary, which is useful to
split training and test sets:

```python
train, test = corpus[:100], corpus[100:]
```

### Other formats

From any sparse matrix, for example one built by scikit-learn:

```python
from ghulda import Corpus
corpus = Corpus(matrix)                    # without a vocabulary
corpus = Corpus(matrix, dictionary)        # with one
```

From and to a bag of words, a list with one `[(word_id, count), ...]` per
document:

```python
corpus = Corpus.from_bow([[(0, 2), (3, 1)], [(1, 1)]])
corpus.to_bow()           # [[(0, 2.0), (3, 1.0)], [(1, 1.0)]]
```

`LDA.fit` accepts all of these. When the input carries no dictionary, pass
one with `vocab=`, or the model will show word ids instead of words.
