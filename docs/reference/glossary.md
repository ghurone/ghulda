# Glossary

Terms used in this documentation and in the API, with the page that explains
each one. Symbols follow Blei, Ng & Jordan (2003) and Hoffman, Blei & Bach
(2010).

alpha (α)
:   Parameter of the Dirichlet prior over the topic mixture of a document.
    Small values make each document use few topics. Can be learned
    (`alpha="auto"`). See [How LDA works](../explanation/how-lda-works.md#alpha-topics-per-document).

bag of words
:   A document represented only by how many times each word occurs, without
    word order. In ghulda, a list of `(word_id, count)` pairs.

beta (β)
:   A topic: a probability distribution over the vocabulary.

bound, evidence lower bound (ELBO)
:   A lower bound on the log-probability of the corpus, maximised by
    variational inference. Returned by `LDA.score`.

c_npmi, c_uci, c_p, u_mass, c_v
:   The coherence measures available in ghulda. See
    [Coherence measures](../explanation/coherence.md).

chunk, `chunksize`
:   The group of documents processed before each update of the topics.

coherence
:   A score of how often the top words of a topic appear together in the
    texts. See [Coherence measures](../explanation/coherence.md).

collocation, phrase
:   A sequence of words that appear together more often than chance would
    explain, such as `central_bank`. Found by `Phrases`.

connector word
:   A word allowed inside a phrase but never at its edges, such as `of` in
    `bank_of_england`.

corpus, `Corpus`
:   The documents as a matrix of word counts, one row per document and one
    column per word.

decay (κ), offset (τ₀)
:   Settings of the learning rate \(\rho_t = (\tau_0 + t)^{-\kappa}\).

dictionary, `Dictionary`
:   The vocabulary: the mapping between words and integer ids, with their
    document frequencies.

document frequency
:   The number of documents that contain a word. Used by `filter_extremes`.

E-step, M-step
:   The two halves of each update: inferring the topic mixture of each
    document of a chunk (E), then moving the topics towards what the chunk
    suggests (M).

eta (η)
:   Parameter of the Dirichlet prior over the words of a topic. Small values
    make each topic use few words. Can be learned (`eta="auto"`). See
    [How LDA works](../explanation/how-lda-works.md#eta-words-per-topic).

gamma (γ)
:   The variational parameters of one document's topic mixture. Normalised,
    they give the rows of `LDA.transform`.

iterations, `gamma_threshold`
:   The maximum number of inference steps per document and the change below
    which inference stops.

lambda (λ)
:   The variational parameters of the topics, `LDA.components_`. Normalised
    by row, they give `LDA.get_topics()`.

lemma
:   The dictionary form of a word (`studying` → `study`).

NPMI, PMI
:   (Normalised) pointwise mutual information: how much more often two words
    appear together than chance predicts. NPMI lies in [-1, 1] (Bouma, 2009).

pass, `passes`
:   One reading of the whole corpus during training.

perplexity
:   `exp(-bound / n_tokens)`: roughly, the number of words the model
    hesitates between when predicting each word. Lower is better.

part of speech (POS)
:   The grammatical class of a word (noun, verb...), assigned by spaCy and
    used by the `Tokenizer` to choose which words to keep.

rho (ρ)
:   The learning rate: how far each update moves the topics.

seed, `random_state`
:   The number that fixes the random start of training, so the same seed
    gives the same model.

sliding window
:   A window of a fixed number of words moved over each text to count
    co-occurrences for coherence.

stop word
:   A very common word removed before modelling, such as `the` or `be`.

theta (θ)
:   A document's topic mixture: how much of the document each topic
    explains.

topic diversity
:   The share of distinct words among the top words of all topics (Dieng,
    Ruiz & Blei, 2020).

vocabulary filter
:   `no_below`, `no_above` and `keep_n` in `Dictionary.filter_extremes`,
    which remove words that are too rare or too common.

## References

- Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993-1022.
- Bouma, G. (2009). Normalized (pointwise) mutual information in collocation
  extraction. In *From Form to Meaning: Processing Texts Automatically,
  Proceedings of the Biennial GSCL Conference 2009*, 31-40.
- Dieng, A. B., Ruiz, F. J. R. and Blei, D. M. (2020). Topic Modeling in
  Embedding Spaces. *Transactions of the Association for Computational
  Linguistics*, 8, 439-453. doi:10.1162/tacl_a_00325.
- Hoffman, M. D., Blei, D. M. and Bach, F. (2010). Online Learning for Latent
  Dirichlet Allocation. In *Advances in Neural Information Processing Systems
  23*.

The [bibliography](bibliography.md) has the sources and BibTeX of every reference.
