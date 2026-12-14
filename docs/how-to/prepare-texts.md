# Prepare the texts

LDA only sees which words appear in each document. Preparing the texts
decides what counts as a word: it removes words that carry no theme, merges
inflected forms (`studied`, `studying` → `study`) and joins multi-word
expressions (`central bank` → `central_bank`). In
[Choose parameters](choose-parameters.md#order-of-importance) these choices
come first, before any setting of the model.

Every option of `Tokenizer` and `Phrases` is described in the API reference:
[Tokenization](../reference/tokenizer.md) and
[Phrase detection](../reference/phrases.md).

## Tokenise

```python
from ghulda import Tokenizer

tok = Tokenizer()
docs = tok.tokenize_texts(texts)       # list of lists of str
```

The `Tokenizer` runs a spaCy pipeline over each text and keeps a token when:

1. its part of speech is in `classes` (by default nouns, proper nouns,
   adjectives and verbs);
2. it has at least `min_len` characters;
3. it contains only letters, possibly with hyphens (so numbers, punctuation
   and URLs go away);
4. it is not a stop word, if `stopwords=True`;
5. its final form is not in `extra_stopwords`.

The kept token is the lemma in lower case:

```python
tok = Tokenizer("en_core_web_sm")
tok.tokenize("The children were studying at the public school in New York.")
```

```text
['child', 'study', 'public', 'school', 'new', 'york']
```

You need spaCy and a model: `pip install "ghulda[spacy]"`, then
`python -m spacy download pt_core_news_lg` (the default) or the model of
your language. Large models (`lg`) give better lemmas than small ones (`sm`),
at the cost of a slower start and more memory.

### Remove words that carry no theme

Every corpus has words that appear everywhere without saying anything about
its themes: in news, `year`, `day`, `say`; in court decisions, `case`,
`appeal`. Turn on spaCy's stop words and add your own after a first look at
the topics:

```python
tok = Tokenizer(stopwords=True, extra_stopwords={"year", "day", "say"})
```

The words in `extra_stopwords` are compared with the final token (lemma, in
lower case), so you can write them in any case. Two or three rounds of
"train, read the topics, add words" are normal.

### Keep fewer parts of speech

If the topics are too vague, try keeping only nouns and proper nouns:

```python
Tokenizer(classes=("NOUN", "PROPN"))
```

### Merge spellings with and without accents

When some texts were typed without accents (social media, old systems),
`strip_accents=True` makes `café` and `cafe` the same word.

### Read a large file without loading it

`tokenize_texts` accepts any iterable, so a generator keeps the file out of
memory:

```python
with open("corpus.txt", encoding="utf-8") as f:
    docs = tok.tokenize_texts(line.strip() for line in f)
```

With a generator, the progress bar shows a count but no total.

### Use several processes

`n_process=-1` (the default) runs spaCy on all cores, each with its own copy
of the model; lower it if memory runs out. On Windows, code that starts
processes must run under `if __name__ == "__main__":`, and in Jupyter it is
safer to use `n_process=1`.

## Join multi-word expressions

`Phrases` finds pairs of consecutive words that appear together more often
than chance would explain, and joins them. Fit it on the tokenised
documents, so the pairs are counted on lemmas:

```python
from ghulda import Phrases

phrases = Phrases(min_count=5, threshold=0.4, scoring="npmi").fit(docs)
docs = phrases.transform(docs, mode="merge")
```

### Choose the score and the threshold

A pair becomes a phrase when its score is above `threshold` and it was seen
at least `min_count` times. Two scores are available:

`'npmi'` (Bouma, 2009)
:   Normalised pointwise mutual information, between -1 and 1. A pair that
    only ever appears together scores 1; a pair that appears together as
    often as chance predicts scores 0. The scale does not depend on the
    corpus, so thresholds carry over between corpora. Start with 0.3 to 0.5.

`'default'` (Mikolov et al., 2013)
:   Mikolov et al. score a pair as
    \[
    \text{score}(a, b) = \frac{\text{count}(a\,b) - \delta}{\text{count}(a) \cdot \text{count}(b)}
    \]
    where \(\delta\) is a discount that "prevents too many phrases
    consisting of very infrequent words to be formed". ghulda uses
    \(\delta = \) `min_count` and multiplies the score by \(|V|\), the
    number of distinct words and pairs, which only changes its scale. The
    scale grows with the corpus, so a good threshold depends on it; values
    from 5 to 100 are common.

### Check the phrases before training

```python
phrases.export_phrases()           # {'central_bank': 0.86, 'stock_market': 0.93, ...}
phrases.score("central", "bank")   # 0.86
```

If the list has pairs that are not real expressions, raise `threshold` or
`min_count`. In the [tutorial](../tutorial.md#3-join-multi-word-expressions),
`hire_doctor` passes on a small corpus and shows what such a pair looks like.

### Merge or append

```python
phrases.transform([["central", "bank", "raise"]], mode="merge")
# [['central_bank', 'raise']]
phrases.transform([["central", "bank", "raise"]], mode="append")
# [['central', 'bank', 'raise', 'central_bank']]
```

With `'merge'`, each occurrence counts once. With `'append'` (the default,
as in ghulda 1.x), it counts three times (`central`, `bank` and
`central_bank`), which gives frequent phrases more weight in the topics.

### Keep words such as "of" inside phrases

`connector_words` lists words that may sit inside a phrase but never at its
edges, which makes `bank_of_england` possible:

```python
Phrases(connector_words={"of", "the"})
```

This only matters if those words survive tokenisation. The default
`Tokenizer` drops prepositions, so `bank of england` reaches `Phrases` as
`bank england`, and the phrase comes out as `bank_england`.

### Find longer phrases

By default `Phrases` joins pairs of words. `max_words` allows longer
phrases, following Mikolov et al. (2013), who build them with more passes
over the data: "Typically, we run 2-4 passes over the training data with
decreasing threshold value, allowing longer phrases that consists of several
words to be formed."

With `max_words=3`, `Phrases` makes two passes. The first finds pairs of
words; the second counts pairs again on the output of the first, so a phrase
can be joined with the next word:

```python
phrases = Phrases(min_count=3, threshold=0.6, scoring="npmi", max_words=3).fit(docs)
phrases.transform_doc(["gross", "domestic", "product", "grow"], mode="merge")
```

```text
['gross_domestic_product', 'grow']
```

In the 120 texts of the [tutorial](../tutorial.md), the first pass found
`gross_domestic` and `domestic_product`, and the second turned
`gross_domestic` and `product` into `gross_domestic_product`.

A phrase never grows beyond `max_words` words: with `max_words=3`,
`central_bank` and `interest_rate` side by side are not joined. Connector
words do not count, so `bank_of_england` has two words. To lower the
threshold in later passes, as Mikolov et al. do, give one value per pass:

```python
Phrases(max_words=3, threshold=[0.6, 0.5], scoring="npmi")
```

In mode `'append'`, the phrases of every pass are added to the document:

```text
['gross', 'domestic', 'product', 'grow', 'gross_domestic', 'gross_domestic_product']
```

`partial_fit` works only with `max_words=2`: the counts of a later pass
depend on the phrases the earlier ones found, which change as documents are
added. Use `fit` on all the documents instead.

## References

- Bouma, G. (2009). Normalized (pointwise) mutual information in collocation
  extraction. In *From Form to Meaning: Processing Texts Automatically,
  Proceedings of the Biennial GSCL Conference 2009*, 31-40.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G. and Dean, J. (2013).
  Distributed Representations of Words and Phrases and their Compositionality.
  In *Advances in Neural Information Processing Systems 26*.

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
