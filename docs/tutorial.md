# Tutorial

This tutorial goes from a text file to a trained and interpreted topic model.
Every output shown here is the real output of the code, run on the example
file [`docs/examples/news.txt`](https://github.com/ghurone/ghulda/blob/master/docs/examples/news.txt):
120 short, made-up news texts, 30 each about football, the economy, health
and education. The model is never told these themes; the goal is to see
whether it finds them.

To run along, install GhuLDA with spaCy and the small English model:

```bash
pip install "ghulda[spacy]"
python -m spacy download en_core_web_sm
```

The tutorial uses a small model because it loads quickly. For real work,
prefer a large one, such as `en_core_web_lg` or `pt_core_news_lg` (the
default), which give better lemmas.

## 1. Read the texts

One text per line:

```python
with open("news.txt", encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip()]

len(texts)
```

```text
120
```

## 2. Tokenise

LDA works with words, not sentences. The `Tokenizer` splits each text into
words, keeps nouns, proper nouns, adjectives and verbs, and replaces each word
by its lemma, its dictionary form (`won` becomes `win`).

```python
from ghulda import Tokenizer

tok = Tokenizer("en_core_web_sm", stopwords=True,
                extra_stopwords={"say", "year", "new", "half"})
docs = tok.tokenize_texts(texts)

texts[0]
docs[0]
```

```text
The team won the derby two to nil and took the lead of the league. The coach praised the defence and said the squad is confident for the next round.
['team', 'win', 'derby', 'nil', 'take', 'lead', 'league', 'coach', 'praise', 'defence', 'squad', 'confident', 'round']
```

Articles, prepositions and numbers are gone. `stopwords=True` also removes
very common words that spaCy marks as stop words.

The `extra_stopwords` came from a first attempt without them: words like
`say`, `year` and `new` appear in news about every theme, and they climbed to
the top of several topics without saying anything about them. Removing words
that carry no theme is a normal part of topic modelling; expect to do it for
your own corpus.

## 3. Join multi-word expressions

`central bank` means something that `central` and `bank` alone do not.
`Phrases` finds pairs of words that appear together much more often than
chance would explain and joins them.

```python
from ghulda import Phrases

phrases = Phrases(min_count=3, threshold=0.6, scoring="npmi").fit(docs)
docs = phrases.transform(docs, mode="merge")

texts[15]
docs[15]
```

```text
The central bank raised the interest rate by half a point to curb inflation. Economists expect more increases at the next meetings of the committee.
['central_bank', 'raise', 'interest_rate', 'point', 'curb', 'inflation', 'economist', 'expect', 'increase', 'meeting', 'committee']
```

The phrases it found, with their scores (`phrases.export_phrases()`):

```text
football_association  1.00      vaccination_campaign  0.89
finance_minister      1.00      central_bank          0.86
gross_domestic        1.00      health_centre         0.76
domestic_product      1.00      education_ministry    0.73
waiting_list          1.00      hire_doctor           0.71
interest_rate         0.98      secondary_school      0.71
stock_market          0.93      ...
```

With `scoring="npmi"` the score is between -1 and 1, so `threshold=0.6`
keeps only strong pairs. `min_count=3` ignores pairs seen fewer than 3 times,
which matters in a corpus this small. Not every pair is an expression:
`hire_doctor` passed because three texts talk about hiring doctors, and
`more` is a stop word, so `hire` and `doctor` end up side by side. On a
real corpus, read this list and raise `threshold` or `min_count` if it has
too many such pairs.

`mode="merge"` replaces the two words by the phrase; the default,
`mode="append"`, would keep both and add the phrase.

## 4. Build the vocabulary

The `Dictionary` gives each word an id and counts how many documents contain
it. Very rare words (one document) cannot form topics, and words present in
most documents do not separate them, so we filter both ends.

```python
from ghulda import Dictionary

dictionary = Dictionary(docs)
dictionary
```

```text
Dictionary(n_tokens=568, num_docs=120)
```

```python
dictionary.filter_extremes(no_below=2, no_above=0.5)
dictionary
```

```text
Dictionary(n_tokens=265, num_docs=120)
```

`no_below=2` keeps words found in at least 2 documents; `no_above=0.5` drops
words found in more than half of them. On a larger corpus you would use
something like `no_below=5` or a fraction such as `no_below=0.001`.

Now convert the documents into word counts:

```python
corpus = dictionary.to_corpus(docs)
corpus
```

```text
Corpus(n_docs=120, n_words=265, nnz=1038)
```

The corpus is a sparse matrix with one row per document and one column per
word. It remembers the dictionary, so the model can show words instead of ids.

## 5. Train the model

```python
from ghulda import LDA

lda = LDA(n_topics=4, alpha="auto", eta="auto",
          passes=100, chunksize=20, random_state=2)
lda.fit(corpus)
```

What each argument does here:

- `n_topics=4`: how many topics to find. Section 8 shows how to choose it.
- `alpha="auto"` and `eta="auto"`: learn the two priors from the data instead
  of fixing them. [How LDA works](explanation/how-lda-works.md#the-two-priors) explains
  what they are.
- `passes=100`: read the whole corpus 100 times. Small corpora need many
  passes; with tens of thousands of documents, 10 to 20 are usually enough.
- `chunksize=20`: update the topics after every 20 documents. With 120
  documents this gives 6 updates per pass. The default, 2000, would put the
  whole corpus in one chunk and give a single update per pass, which learns
  much more slowly.
- `random_state=2`: fix the random start, so the result is reproducible.

While it trains, a progress bar shows the perplexity (lower is better) and
`Δ`, how much the topics changed in the last update.

## 6. Look at the topics

```python
lda.print_topics(8)
```

```text
  0: 0.030*inflation + 0.028*fall + 0.025*interest_rate + 0.023*high + 0.022*government + 0.019*spending + 0.018*rise + 0.018*month
  1: 0.039*hospital + 0.027*open + 0.027*patient + 0.024*health_centre + 0.022*vaccine + 0.019*health + 0.019*health_ministry + 0.017*public
  2: 0.049*team + 0.030*league + 0.029*fan + 0.025*club + 0.025*player + 0.025*stadium + 0.022*striker + 0.019*game
  3: 0.065*student + 0.054*school + 0.049*teacher + 0.027*university + 0.018*class + 0.018*exam + 0.018*receive + 0.017*secondary_school
```

Each line is a topic: its most probable words with their probabilities. The
model found the four themes: economy (0), health (1), football (2) and
education (3). The numbers are arbitrary: another seed would give the same
topics in a different order. Naming the topics is your job.

To get the words as Python data instead of printed text:

```python
lda.top_words(3, topic=1)
```

```text
[('hospital', 0.03861769506148703), ('open', 0.026896942762600122), ('patient', 0.02664631905693914)]
```

The learned alpha is small, which means each text is about very few topics:

```python
lda.alpha_.round(3)
```

```text
array([0.009, 0.008, 0.008, 0.008])
```

`history_` keeps one entry per pass. Perplexity fell from 3132 after the
first pass to 213 after the last one:

```python
round(lda.history_[0]["perplexity"], 2), round(lda.history_[-1]["perplexity"], 2)
```

```text
(3132.22, 212.53)
```

## 7. Topics of each document

`transform` gives the topic mixture of each document. Each row sums to 1.

```python
theta = lda.transform(corpus)
theta.shape
theta[[0, 15, 30, 45]].round(2)
```

```text
(120, 4)
array([[0., 0., 1., 0.],
       [1., 0., 0., 0.],
       [0., 1., 0., 0.],
       [0., 0., 0., 1.]])
```

The four rows are texts 0 ("The team won the derby..."), 15 ("The central
bank raised the interest rate..."), 30 ("The health ministry launched a flu
vaccination campaign...") and 45 ("The education ministry released the
results..."). Each one lands in the topic of its theme: football, economy,
health and education.

These texts are short and about a single theme, so each one gets almost all
its weight in one topic. Longer texts usually mix several.

A new text must go through the same steps as the training texts:
tokenisation, phrases, then the model.

```python
new = "The hospital opened places for doctors and nurses."
tokens = phrases.transform_doc(tok.tokenize(new), mode="merge")
tokens
lda.get_document_topics(tokens)
```

```text
['hospital', 'open', 'place', 'doctor', 'nurse']
[(1, 0.9950134430578753)]
```

Topic 1, health, with 99.5%.

## 8. Evaluate and choose the number of topics

Here we knew there were four themes. With real data you do not, so you train
several models and compare them. Three numbers help.

Coherence measures whether the top words of each topic tend to appear
together in the texts. The default measure, NPMI, goes from -1 to 1: 0 means
the words appear together as often as chance predicts, and positive values
mean more often.

```python
round(lda.coherence(texts=docs, topn=10), 3)
lda.coherence(texts=docs, topn=10, per_topic=True).round(3)
```

```text
0.055
array([ 0.056, -0.041,  0.183,  0.021])
```

Football (2) is the most coherent topic and health (1) the least.

Diversity measures whether the topics are different from each other: the
share of distinct words among the top 25 words of all topics.

```python
lda.topic_diversity()
```

```text
0.91
```

Perplexity measures how well the model predicts the words. Lower is better.

```python
round(lda.perplexity(corpus), 1)
```

```text
198.2
```

`grid_search` trains one model per setting and computes all three. Given a
corpus, it varies only the model settings:

```python
from ghulda import grid_search

result = grid_search(corpus, {"n_topics": [2, 3, 4, 5, 6, 8]}, texts=docs,
                     seeds=[2], topn=10, passes=100, chunksize=20,
                     alpha="auto", eta="auto")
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

Four topics has the highest coherence and the lowest perplexity. With five,
education splits in two: one topic with `teacher`, `student`, `school` and
`class`, another with `open`, `city`, `receive`, `place` and `university`.
Use the numbers to pick the candidates, then print the topics of
the candidates and keep the model whose topics you can name and defend.

`grid_search` can also vary the vocabulary filters, compute several
coherence measures, try several seeds and save its progress; see
[Grid search](how-to/grid-search.md). [Evaluation](how-to/evaluate.md) explains the
measures, and why the popular `c_v` is not the default.
[Choosing parameters](how-to/choose-parameters.md#number-of-topics) discusses the
choice of `n_topics` further.

## 9. Save the model

```python
lda.save("model.npz")

lda = LDA.load("model.npz")
lda.top_words(3, topic=1)
```

```text
[('hospital', 0.03861769506148703), ('open', 0.026896942762600122), ('patient', 0.02664631905693914)]
```

The file keeps the vocabulary, so the loaded model shows words. Keep the
`Tokenizer` settings and the `Phrases` object too (for example, in the same
script), since new texts must be processed the same way.

## What next

- [How LDA works](explanation/how-lda-works.md) explains what the model did in step 5.
- [Choosing parameters](how-to/choose-parameters.md) covers corpora larger than
  this one.
- [Troubleshooting](how-to/troubleshooting.md) lists the usual problems, such as
  topics full of generic words or results that change with the seed.
