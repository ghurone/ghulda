# GhuLDA

GhuLDA finds topics in a collection of texts. You give it raw texts; it
tokenises them, builds a vocabulary and trains a Latent Dirichlet Allocation
(LDA) model, which describes each topic as a list of words and each text as a
mix of topics.

```text
  0: 0.030*inflation + 0.028*fall + 0.025*interest_rate + 0.023*high + ...
  1: 0.039*hospital + 0.027*open + 0.027*patient + 0.024*health_centre + ...
  2: 0.049*team + 0.030*league + 0.029*fan + 0.025*club + ...
  3: 0.065*student + 0.054*school + 0.049*teacher + 0.027*university + ...
```

*Four topics found in 120 short news texts, from the [tutorial](tutorial.md).*

What it offers:

- An LDA model trained with online variational Bayes (Hoffman, Blei & Bach,
  2010). Training runs in parallel threads, and the result is the same with
  one thread or twenty.
- The priors `alpha` and `eta` can be learned from the data during parallel
  training.
- A spaCy tokenizer tuned for topic modelling, phrase detection
  (`central_bank`), vocabulary filtering, five coherence measures, topic
  diversity and a grid search over vocabulary filters and model settings.

## Install

```bash
pip install ghulda
pip install "ghulda[spacy]"            # adds spaCy, for the Tokenizer
python -m spacy download pt_core_news_lg
```

GhuLDA needs Python 3.10 or newer.

## Ten lines

```python
from ghulda import Tokenizer, Phrases, Dictionary, LDA

docs = Tokenizer().tokenize_texts(texts)              # texts: a list of strings
docs = Phrases(min_count=5, threshold=10).fit_transform(docs)

dictionary = Dictionary(docs)
dictionary.filter_extremes(no_below=5, no_above=0.5)
corpus = dictionary.to_corpus(docs)

lda = LDA(n_topics=20, alpha="auto", eta="auto", passes=20, random_state=42)
lda.fit(corpus)
lda.print_topics(10)
```

## How this documentation is organised

- The [tutorial](tutorial.md) goes from a text file to interpreted topics,
  with the real output of every step. Start here if you are new to the
  library.
- The how-to guides solve one task each:
  [prepare the texts](how-to/prepare-texts.md),
  [build the vocabulary](how-to/build-vocabulary.md),
  [train and use a model](how-to/train-model.md),
  [evaluate it](how-to/evaluate.md),
  [search settings](how-to/grid-search.md),
  [choose parameters](how-to/choose-parameters.md) and
  [fix common problems](how-to/troubleshooting.md).
- The explanations say why things work as they do:
  [how LDA works](explanation/how-lda-works.md),
  [coherence measures](explanation/coherence.md),
  [design decisions](explanation/design-decisions.md) and
  [implementation notes](explanation/implementation.md).
- The reference describes every class and parameter, generated from the
  code ([LDA model](reference/lda.md) and the following pages), plus a
  [glossary](reference/glossary.md), the [bibliography](reference/bibliography.md)
  and the [changelog](reference/changelog.md).
