# Coherence measures

A topic is useful when a person can read its top words and recognise a
theme. Coherence measures try to predict that from the texts alone: if the
top words of a topic often appear close to each other in the texts, the
topic is probably meaningful. The examples come from the 120 news texts of
the [tutorial](../tutorial.md). To compute the measures, see
[Evaluate a model](../how-to/evaluate.md).

## What people judge

A coherence measure is good when it agrees with what people say about the
same topics. One way to ask them is the word intrusion test of Chang et al.
(2009): a person sees six words in random order, the five most probable
words of a topic plus one intruder, and has to find the word that does not
belong.
The intruder is chosen with "low probability in the current topic" but
"high probability in some other topic", so it cannot be spotted just because
it is rare.

<figure class="gf-figure">
--8<-- "word-intrusion.svg"
<figcaption>A word intrusion question built from the tutorial: the top five
words of the football topic and a top word of the economy topic.</figcaption>
</figure>

If the five words make sense together, the intruder stands out and most
people find it. If they do not, people guess, and the topic is judged
incoherent. Newman et al. (2010), who proposed the PMI measure below
(`c_uci`), tested their measures against scores that people gave to topics.

The same study by Chang et al. found that models with better perplexity, a
measure of how well a model predicts the words of new texts, "often have
less interpretable latent spaces". A model can fit the texts well and still
have topics people cannot name, which is why coherence is measured
separately.

## Counting co-occurrences

Every measure starts from counts of how often words appear close to each
other. Most measures slide a window of a fixed number of words along each
text, one word at a time, and record which words each window contains.

<figure class="gf-figure">
--8<-- "sliding-window.svg"
<figcaption>Text 110 of the tutorial after tokenisation, and the windows
that slide over it.</figcaption>
</figure>

A text of 16 words gives 7 windows of 10 words. A text shorter than the
window counts as one window. Over the 120 tutorial texts there are 302
windows of 10 words. A word counts once per window that contains it,
however many times it occurs there.

From the counts come probabilities: with \(N\) windows, \(p(w)\) is the
share of windows that contain \(w\), and \(p(w_1, w_2)\) the share that
contain both words. `u_mass` counts whole texts instead of windows.

### Why the windows have different sizes

The size of the window decides what "close" means.

- `c_uci` and `c_npmi` use 10 words. Newman et al. (2010) used "a sliding
  window of 10-words to identify co-occurrence". With it, two words count
  as co-occurring only when at most eight words separate them.
- `c_p` uses 70 words and `c_v` 110, the sizes of these measures as defined
  by Röder, Both & Hinneburg (2015) and implemented in Palmetto, their
  reference implementation. These windows also count words that are far
  apart in a long text, so they catch looser associations.

The size only matters for texts longer than the window. No tutorial text
has more than 16 words, so with windows of 70 or 110 each text is a single
window, 120 in all: on this collection, `c_p` and `c_v` count which words
appear in the same text, as `u_mass` does.

## Together or by chance: PMI and NPMI

Two common words share many windows just because both are common, so the
count alone says little. PMI compares it with the count that chance would
give. Take `hospital` and `patient` in the 302 windows of the tutorial.

<figure class="gf-figure">
--8<-- "pmi-waffle.svg"
<figcaption>Every window of 10 words in the tutorial, split by whether it
contains hospital, patient, both or neither.</figcaption>
</figure>

`hospital` is in 29 windows and `patient` in 24. If the two words were
placed independently of each other, the share of windows with both would be
the product of their shares:

\[
\frac{29}{302} \times \frac{24}{302} \times 302 \approx 2.3 \text{ windows.}
\]

They share 16 windows, 6.9 times more than chance. The logarithm of that
ratio is the pointwise mutual information, PMI:

\[
\text{PMI}(w_1, w_2) = \log \frac{p(w_1, w_2) + \epsilon}{p(w_1)\,p(w_2)},
\]

which for the two words gives

\[
\text{PMI}(\textit{hospital}, \textit{patient})
= \log \frac{16/302}{(29/302)\,(24/302)} = \log 6.94 = 1.94 .
\]

PMI is 0 when two words co-occur as often as chance predicts, positive when
more often and negative when less. It has no upper or lower limit, which
makes values hard to compare. Normalised PMI, NPMI, divides it by
\(-\log p(w_1, w_2)\), which puts it between -1 and 1 (Bouma, 2009):

\[
\text{NPMI}(w_1, w_2) = \frac{\text{PMI}(w_1, w_2)}{-\log\left(p(w_1, w_2) + \epsilon\right)},
\]

and for the two words

\[
\text{NPMI}(\textit{hospital}, \textit{patient}) = \frac{1.94}{-\log(16/302)} = \frac{1.94}{2.94} = 0.66 .
\]

ghulda gives the same number:

```python
from ghulda import coherence

round(coherence(topics=[["hospital", "patient"]], dictionary=dictionary, texts=docs), 2)
```

```text
0.66
```

NPMI is 1 when two words only ever appear together, 0 when they co-occur as
chance predicts and -1 when they never co-occur.

<figure class="gf-figure">
--8<-- "npmi-scale.svg"
<figcaption>NPMI of eleven pairs of words in the tutorial, with the number
of windows that contain both words.</figcaption>
</figure>

Pairs from the same theme (`hospital` and `patient`, `team` and `league`)
score above 0.4. `open` appears in news about health, education and
football, so it is neutral towards `school` and only mildly positive
towards `hospital`. Pairs from different themes never share a window and
score about -0.8.

They score -0.8 rather than -1 because of \(\epsilon = 10^{-12}\), a tiny
number added inside the logarithm so that pairs that never co-occur do not
give \(\log 0\). The pairs that never co-occur still come out as the lowest
values of the scale.

## The five measures

A measure takes the top words of a topic (the 10 or 20 most probable),
computes a score for pairs of them and averages. The measures differ in how
they count and in the score.

`'c_npmi'` (default)
:   Mean NPMI over pairs of top words, in windows of 10 words. Between -1
    and 1. Lau, Newman & Baldwin (2014) found that NPMI agrees well with
    human ratings of topics, and its scale is easy to read and report.

`'c_uci'`
:   Mean PMI over pairs of top words, in windows of 10 words (Newman et al.,
    2010). The same information as `c_npmi` without the normalisation, so it
    has no fixed range.

`'c_p'`
:   For each top word and each word ranked above it, Fitelson's measure of
    how much the second word raises the probability of the first,
    \[
    \frac{p(w_j \mid w_i) - p(w_j \mid \neg w_i)}{p(w_j \mid w_i) + p(w_j \mid \neg w_i)},
    \]
    averaged over pairs, in windows of 70 words (Röder et al., 2015).
    Between -1 and 1. Here \(p(w_j \mid w_i)\) is the share of the windows
    with \(w_i\) that also contain \(w_j\), and \(\neg w_i\) means "windows
    without \(w_i\)".

`'u_mass'`
:   Mean of \(\log\frac{D(w_i, w_j) + \epsilon}{D(w_j)}\) over ordered pairs
    of top words, where \(D\) counts whole texts (Mimno et al., 2011).
    Always negative; closer to 0 is better. It needs only the corpus, not
    the tokenised texts.

`'c_v'`
:   For each top word, a list of its NPMI with every top word, compared by
    cosine similarity with the sum of those lists for the whole topic, in
    windows of 110 words (Röder et al., 2015). Usually between 0 and 1. In
    the comparison by Röder et al. it was the measure closest to human
    judgements, but it has the flaw described next.

Values from different measures are on different scales and cannot be
compared with each other. On the tutorial's four topics (top 10 words) the
means are 0.055 for `c_npmi`, -3.29 for `c_uci`, 0.289 for `c_p`, -5.66 for
`u_mass` and 0.495 for `c_v`.

## The problem with c_v

`c_v` can give a high score to words that never appear together.

For each of the ten top words, `c_v` builds a row: the word's NPMI with each
of the ten words (1 with itself). Then it measures how similar each row is
to the sum of all rows, using cosine similarity, which says whether two
lists point in the same direction, whatever their size. A topic whose rows
all point the same way scores high.

<figure class="gf-figure">
--8<-- "cv-matrices.svg"
<figcaption>NPMI between every pair of top words, counted as c_v counts them
(windows of 110 words). Left: the football topic. Right: the random set of
ten words with the highest c_v among the 200 below.</figcaption>
</figure>

In the football topic the rows differ: `team` and `league` go together
often, `coach` and `club` never. In the random set no two words ever share a
text, so every off-diagonal value is about -0.74 and every row has the same
pattern: 1 at its own position, the same negative value everywhere else.
Rows that look alike all point in nearly the same direction, so the cosine
with their sum is high: the random set scores 0.734, the real football topic
0.669. Ten words that never appear together beat a real topic.

In the limit where every pairwise NPMI is -1, ten such words score
64/80 = 0.8: each row is \(v = (1, -1, \dots, -1)\), their sum is
\((-8, \dots, -8)\), and the cosine is \(64 / (\sqrt{10} \cdot 8\sqrt{10}) = 0.8\),
higher than most real topics get.

On the tutorial, 200 random sets of ten words got a mean `c_v` of 0.628, above the 0.495 of the model's real topics, and
every random set scored above the worst real topic. With `c_npmi` and
`c_uci`, every random set scored below every real topic:

<figure class="gf-figure">
--8<-- "cv-random.svg"
<figcaption>The four topics of the tutorial and 200 random sets of ten words
from its vocabulary (fixed random seed), scored by c_v and by
c_npmi.</figcaption>
</figure>

| measure | real topics (mean) | random sets (mean) | random sets above the worst real topic |
|---|---|---|---|
| `c_v` | 0.495 | 0.628 | 100% |
| `c_npmi` | 0.055 | -0.619 | 0% |
| `c_uci` | -3.29 | -17.97 | 0% |

The author of the measure has discussed this in the issue tracker of
Palmetto:

- March 2018, [issue #13](https://github.com/dice-group/Palmetto/issues/13):
  Michael Röder wrote that `c_v` "behaves not very good when it is used for
  randomly generated word sets" and suggested using C_P, NPMI or UCI instead.
- July 2022, [issue #76](https://github.com/dice-group/Palmetto/issues/76):
  he gave as reasons a negative correlation with the other measures in some
  experiments ([issue #12](https://github.com/dice-group/Palmetto/issues/12)),
  and that the `c_v` numbers of the paper could not be reproduced, adding that
  "the main problem lies in the definition of the C_V measure in the paper".
- August 2022, [issue #81](https://github.com/dice-group/Palmetto/issues/81):
  a user found that Palmetto used gamma = 2 in the context vectors instead of
  the gamma = 1 of the paper. Röder confirmed the bug, and it was fixed in
  September 2022. ghulda uses gamma = 1.
- June 2023, issue #13: after the fix, Röder wrote that `c_v` "works as it
  should" and that its correlations matched the paper again, while the exact
  values still differed. He did not comment on the random word sets again.

The experiment above uses gamma = 1, so the gamma bug does not explain it.
The flaw comes from the definition of the measure, and it matters most when
the top words of a topic rarely share a window, as in short texts. This is
why ghulda uses `c_npmi` by default and why `c_v` should only be read next to
another measure.

## Why diversity too

Coherence looks at one topic at a time, so it cannot see that two topics
are nearly the same. Topic diversity looks at all of them together: the
number of distinct words among the top words of all topics, divided by the
total number of top words (Dieng, Ruiz & Blei, 2020). It is 1 when no word
is repeated and falls as topics share words.

<figure class="gf-figure">
--8<-- "coherence-diversity.svg"
<figcaption>Three sets of four topics, top 10 words each: four near copies
of the football topic, four sets of random words, and the tutorial's
topics.</figcaption>
</figure>

Four near copies of the football topic are coherent (0.14) but repeat each
other (diversity 0.275). Four sets of random words are all different (0.95)
and incoherent (-0.58). Only the tutorial's topics do well on both, and
neither measure alone would have shown that.

## Which measure to use

- To compare and choose models, use `c_npmi`, the default. Its scale is
  fixed, it agrees well with human ratings (Lau et al., 2014), and in the
  experiment above it ranked every real topic above every random set.
- Use `c_uci` when you need numbers comparable with work that reports PMI
  coherence in the style of Newman et al. (2010).
- `c_p` is one of the measures Röder recommended in Palmetto issue #13. Its
  windows of 70 words only differ from whole texts when texts are longer
  than that.
- `u_mass` needs only the corpus, not the tokenised texts, so it can score a
  model whose texts you no longer have.
- Read `c_v` only next to another measure, for the reasons above.
- Always compute diversity as well, and read the topics.

## What no automatic measure can tell

Chang et al. (2009) found that likelihood-based measures such as perplexity
often disagree with human judgements of topics. Hoyle et al. (2021) and
Doogan & Buntine (2021) found that automatic coherence measures do not
always agree with them either. Use the measures to keep a few candidate
models, then choose by reading their topics and, for published work, with a
human check such as the word intrusion test above.

## References

- Bouma, G. (2009). Normalized (pointwise) mutual information in collocation
  extraction. In *From Form to Meaning: Processing Texts Automatically,
  Proceedings of the Biennial GSCL Conference 2009*, 31-40.
- Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C. and Blei, D. M. (2009).
  Reading Tea Leaves: How Humans Interpret Topic Models. In *Advances in Neural
  Information Processing Systems 22*.
- Dieng, A. B., Ruiz, F. J. R. and Blei, D. M. (2020). Topic Modeling in
  Embedding Spaces. *Transactions of the Association for Computational
  Linguistics*, 8, 439-453. doi:10.1162/tacl_a_00325.
- Doogan, C. and Buntine, W. (2021). Topic Model or Topic Twaddle?
  Re-evaluating Semantic Interpretability Measures. In *Proceedings of the 2021
  Conference of the North American Chapter of the Association for Computational
  Linguistics: Human Language Technologies*, 3824-3848.
  doi:10.18653/v1/2021.naacl-main.300.
- Hoyle, A., Goel, P., Hian-Cheong, A., Peskov, D., Boyd-Graber, J. and
  Resnik, P. (2021). Is Automated Topic Model Evaluation Broken? The Incoherence
  of Coherence. In *Advances in Neural Information Processing Systems 34*.
- Lau, J. H., Newman, D. and Baldwin, T. (2014). Machine Reading Tea Leaves:
  Automatically Evaluating Topic Coherence and Topic Model Quality. In
  *Proceedings of the 14th Conference of the European Chapter of the
  Association for Computational Linguistics*, 530-539. doi:10.3115/v1/E14-1056.
- Mimno, D., Wallach, H., Talley, E., Leenders, M. and McCallum, A. (2011).
  Optimizing Semantic Coherence in Topic Models. In *Proceedings of the 2011
  Conference on Empirical Methods in Natural Language Processing*, 262-272.
- Newman, D., Lau, J. H., Grieser, K. and Baldwin, T. (2010). Automatic
  Evaluation of Topic Coherence. In *Human Language Technologies: The 2010
  Annual Conference of the North American Chapter of the Association for
  Computational Linguistics*, 100-108.
- Röder, M., Both, A. and Hinneburg, A. (2015). Exploring the Space of Topic
  Coherence Measures. In *Proceedings of the Eighth ACM International
  Conference on Web Search and Data Mining*, 399-408.
  doi:10.1145/2684822.2685324.
- Palmetto, the reference implementation of the measures of Röder et al.:
  [github.com/dice-group/Palmetto](https://github.com/dice-group/Palmetto),
  with the window sizes of each measure in its
  [wiki](https://github.com/dice-group/Palmetto/wiki/Coherences).

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
