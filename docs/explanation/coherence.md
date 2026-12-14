# Coherence measures

A topic is useful when a person can read its top words and recognise a
theme. Coherence measures try to predict that from the texts alone: if the
top words of a topic often appear together, the topic is probably
meaningful. To compute them, see [Evaluate a model](../how-to/evaluate.md).

## Counting co-occurrences

Every measure starts from counts. The sliding-window measures move a window
of a fixed number of words over each text, one word at a time; a document
shorter than the window counts as one window. With \(N\) windows, \(p(w)\) is
the fraction of windows that contain \(w\) and \(p(w_1, w_2)\) the fraction
that contain both. A word is counted once per window that contains it,
however many times it occurs there. `u_mass` counts whole documents instead
of windows.

From these probabilities come two classic quantities:

\[
\text{PMI}(w_1, w_2) = \log \frac{p(w_1, w_2) + \epsilon}{p(w_1)\,p(w_2)}
\qquad
\text{NPMI}(w_1, w_2) = \frac{\text{PMI}(w_1, w_2)}{-\log\left(p(w_1, w_2) + \epsilon\right)}
\]

with \(\epsilon = 10^{-12}\). PMI compares how often two words appear
together with how often they would by chance. NPMI rescales it to [-1, 1]:
1 when the words only appear together, 0 when they co-occur as chance
predicts, -1 when they never co-occur (Bouma, 2009).

## The five measures

`'c_npmi'` (default)
:   Mean NPMI over pairs of top words, in windows of 10 words. Between -1
    and 1. Lau, Newman & Baldwin (2014) found that NPMI agrees well with
    human ratings of topics, and its scale is easy to read and report.

`'c_uci'`
:   Mean PMI over pairs of top words, in windows of 10 words (Newman et al.,
    2010). The same information as `c_npmi` without the normalisation, so it
    is unbounded.

`'c_p'`
:   For each top word and each word ranked above it, Fitelson's measure of
    how much the second word raises the probability of the first,
    \[
    \frac{p(w_j \mid w_i) - p(w_j \mid \neg w_i)}{p(w_j \mid w_i) + p(w_j \mid \neg w_i)},
    \]
    averaged over pairs, in windows of 70 words (Röder et al., 2015).
    Between -1 and 1.

`'u_mass'`
:   Mean of \(\log\frac{D(w_i, w_j) + \epsilon}{D(w_j)}\) over ordered pairs
    of top words, where \(D\) counts whole documents (Mimno et al., 2011).
    Always negative; closer to 0 is better. It needs only the corpus.

`'c_v'`
:   For each top word, a vector of its NPMI with every other top word,
    compared by cosine similarity with the sum of those vectors for the whole
    topic, in windows of 110 words (Röder et al., 2015). Usually between 0
    and 1. In the comparison by Röder et al., it was the measure closest to
    human judgements, but it has the flaw described next.

Values from different measures are on different scales and cannot be
compared with each other.

## The problem with c_v

`c_v` can give a high score to words that never appear together.

If no pair of top words co-occurs, every pairwise NPMI is strongly negative
and about the same. Each word's vector is then close to 1 at its own position
and to the same negative value everywhere else, so all the vectors point in
nearly the same direction, and the cosine with their sum is high. In the
limit where every pairwise NPMI is -1, ten such words score 64/80 = 0.8,
higher than most real topics get. `c_v` rewards words that consistently
avoid each other as much as words that consistently appear together.

On the 120 texts of the [tutorial](../tutorial.md), 200 random sets of ten
words got a mean `c_v` of 0.628, above the 0.495 of the model's real topics,
and every random set scored above the worst real topic. With `c_npmi` and
`c_uci`, every random set scored below every real topic:

| measure | real topics (mean) | random sets (mean) | random sets above the worst real topic |
|---|---|---|---|
| `c_v` | 0.495 | 0.628 | 100% |
| `c_npmi` | 0.055 | -0.619 | 0% |
| `c_uci` | -3.29 | -17.97 | 0% |

The author of the measure has discussed this in the issue tracker of
Palmetto, the reference implementation of these measures:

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

Coherence looks at one topic at a time, so it cannot see that two topics are
nearly the same. Topic diversity looks at all of them together: the number
of distinct words among the top `topn` words of all topics, divided by
`n_topics × topn` (Dieng, Ruiz & Blei, 2020). A model with several copies
of the same topic can have high coherence and low diversity; a model of
unrelated words can have high diversity and low coherence. Each measure
covers a failure the other misses.

## What no automatic measure can tell

Chang et al. (2009) found that likelihood-based measures such as perplexity
often disagree with human judgements of topics. Hoyle et al. (2021) and
Doogan & Buntine (2021) found that automatic coherence measures do not
always agree with them either. Use the measures to keep a few candidate
models, then choose by reading their topics and, for published work, with a
human check such as the word intrusion test of Chang et al.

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

The [bibliography](../reference/bibliography.md) has the sources and BibTeX of every reference.
