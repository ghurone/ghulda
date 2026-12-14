<p align="center">
  <img src="https://ghurone.github.io/ghulda/assets/logo.svg" alt="GhuLDA logo: a triangle with a topic at each corner and a text inside" width="120">
</p>

# GhuLDA

GhuLDA finds topics in a collection of texts. It trains Latent Dirichlet
Allocation (LDA) with online variational Bayes (Hoffman, Blei & Bach, 2010)
in parallel threads, and gives the same result with one thread or many. The
priors `alpha` and `eta` can be learned from the data during parallel
training.

It also covers the steps around the model: a spaCy tokenizer, phrase
detection (`central_bank`), vocabulary filtering, five coherence measures
(`c_npmi`, `c_uci`, `c_p`, `u_mass`, `c_v`), topic diversity and a grid
search over vocabulary filters and model settings.

## Install

```bash
pip install ghulda              # numpy, scipy, numba, tqdm
pip install "ghulda[spacy]"     # + spaCy, for the Tokenizer
python -m spacy download pt_core_news_lg
```

From source:

```bash
git clone https://github.com/ghurone/ghulda
cd ghulda
pip install ".[spacy]"
```

Requires Python 3.11 or newer.

## Quick start

```python
from ghulda import Tokenizer, Phrases, Dictionary, LDA

docs = Tokenizer().tokenize_texts(texts)
docs = Phrases(min_count=5, threshold=10).fit_transform(docs)

dictionary = Dictionary(docs)
dictionary.filter_extremes(no_below=5, no_above=0.5)
corpus = dictionary.to_corpus(docs)

lda = LDA(n_topics=20, alpha="auto", eta="auto", passes=25, random_state=99)
lda.fit(corpus)

lda.print_topics(10)
theta = lda.transform(corpus)          # (n_docs, n_topics)
lda.coherence(texts=docs)
lda.save("model.npz")
```

## Documentation

The documentation is at https://ghurone.github.io/ghulda/:

- [Tutorial](https://ghurone.github.io/ghulda/tutorial/): from a text file to interpreted topics
- How-to guides: [prepare the texts](https://ghurone.github.io/ghulda/how-to/prepare-texts/),
  [build the vocabulary](https://ghurone.github.io/ghulda/how-to/build-vocabulary/),
  [train and use a model](https://ghurone.github.io/ghulda/how-to/train-model/),
  [evaluate a model](https://ghurone.github.io/ghulda/how-to/evaluate/),
  [search settings](https://ghurone.github.io/ghulda/how-to/grid-search/),
  [choose parameters](https://ghurone.github.io/ghulda/how-to/choose-parameters/),
  [troubleshooting](https://ghurone.github.io/ghulda/how-to/troubleshooting/)
- Explanation: [how LDA works](https://ghurone.github.io/ghulda/explanation/how-lda-works/),
  [coherence measures](https://ghurone.github.io/ghulda/explanation/coherence/),
  [design decisions](https://ghurone.github.io/ghulda/explanation/design-decisions/),
  [implementation notes](https://ghurone.github.io/ghulda/explanation/implementation/)
- Reference: [API](https://ghurone.github.io/ghulda/reference/lda/), [glossary](https://ghurone.github.io/ghulda/reference/glossary/),
  [bibliography](https://ghurone.github.io/ghulda/reference/bibliography/),
  [changelog](https://ghurone.github.io/ghulda/reference/changelog/)

The sources of these pages are in `docs/`. To preview the site locally, use
[Zensical](https://zensical.org):

```bash
pip install ".[docs]"
zensical serve          # live preview at http://localhost:8000
zensical build          # static site in site/
```

The site is configured in `zensical.toml`. It is published at
https://ghurone.github.io/ghulda/ by the workflow in `.github/workflows/docs.yml`.

## Tests

```bash
pip install ".[test]"
pytest
```

## License

MIT
