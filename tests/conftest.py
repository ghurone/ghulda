import numpy as np
import pytest

from ghulda import Dictionary


def make_lda_texts(n_docs=1500, n_topics=8, n_words=300, doc_len=60, seed=0,
                   alpha=0.2, eta=0.05):
    """Documents sampled from a true LDA. Token ``wI`` is word ``I``."""
    rng = np.random.RandomState(seed)
    beta = rng.dirichlet(np.full(n_words, eta), n_topics)
    texts = []
    for _ in range(n_docs):
        theta = rng.dirichlet(np.full(n_topics, alpha))
        n = rng.poisson(doc_len) + 5
        per_topic = rng.multinomial(n, theta)
        words = np.concatenate([rng.choice(n_words, c, p=beta[k]) for k, c in enumerate(per_topic) if c])
        rng.shuffle(words)
        texts.append([f"w{i}" for i in words])
    return beta, texts


@pytest.fixture(scope="session")
def lda_data():
    beta, texts = make_lda_texts()
    dictionary = Dictionary.from_tokens([f"w{i}" for i in range(beta.shape[1])])
    corpus = dictionary.to_corpus(texts)
    return beta, texts, dictionary, corpus
