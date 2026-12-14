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

Requires Python 3.10 or newer.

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

The documentation is at https://ghurone.github.io/ghulda/. Its pages are in
[`docs/`](docs/):

- [Tutorial](docs/tutorial.md): from a text file to interpreted topics
- How-to guides: [prepare the texts](docs/how-to/prepare-texts.md),
  [build the vocabulary](docs/how-to/build-vocabulary.md),
  [train and use a model](docs/how-to/train-model.md),
  [evaluate a model](docs/how-to/evaluate.md),
  [search settings](docs/how-to/grid-search.md),
  [choose parameters](docs/how-to/choose-parameters.md),
  [troubleshooting](docs/how-to/troubleshooting.md)
- Explanation: [how LDA works](docs/explanation/how-lda-works.md),
  [coherence measures](docs/explanation/coherence.md),
  [design decisions](docs/explanation/design-decisions.md),
  [implementation notes](docs/explanation/implementation.md)
- Reference: [glossary](docs/reference/glossary.md),
  [bibliography](docs/reference/bibliography.md),
  [changelog](docs/reference/changelog.md); the API reference is generated
  from the docstrings on the website

To browse the documentation as a website, with the API reference generated
from the docstrings, use [Zensical](https://zensical.org):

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
