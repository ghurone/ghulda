import pytest

from ghulda import strip_accents


def test_strip_accents():
    assert strip_accents("educação pública àÉç") == "educacao publica aEc"


@pytest.fixture(scope="module")
def tokenizer_factory():
    spacy = pytest.importorskip("spacy")
    for name in ("pt_core_news_sm", "pt_core_news_md", "pt_core_news_lg"):
        if spacy.util.is_package(name):
            break
    else:
        pytest.skip("no Portuguese spaCy model installed")
    from ghulda import Tokenizer
    return lambda **kw: Tokenizer(lang=name, n_process=1, verbose=False, **kw)


def test_tokenizer_basic(tokenizer_factory):
    tok = tokenizer_factory()
    out = tok.tokenize_texts(["As crianças estudavam na escola pública de São Paulo."])
    assert len(out) == 1 and "escola" in out[0]
    assert all(t == t.lower() for t in out[0])
    assert "na" not in out[0] and "de" not in out[0]


def test_tokenizer_options(tokenizer_factory):
    text = "A educação pública melhorou muito."
    assert "educacao" in tokenizer_factory(strip_accents=True).tokenize(text)
    assert "educação" not in tokenizer_factory(extra_stopwords={"Educação"}).tokenize(text)
    assert all(len(t) >= 9 for t in tokenizer_factory(min_len=9).tokenize(text))


def test_tokenizer_accepts_generators(tokenizer_factory):
    tok = tokenizer_factory()
    out = tok.tokenize_texts(t for t in ["Casa bonita.", "Carro novo."])
    assert len(out) == 2


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tokenizer_rejects_a_pipeline_without_parts_of_speech():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("en_core_web_sm not installed")
    from ghulda import Tokenizer
    with pytest.raises(ValueError, match="part of speech"):
        Tokenizer("en_core_web_sm", exclude=["parser", "ner", "attribute_ruler"], n_process=1)
    tok = Tokenizer("en_core_web_sm", n_process=1, verbose=False)
    assert tok.tokenize("The children were studying at the public school.") == ["child", "study", "public", "school"]
