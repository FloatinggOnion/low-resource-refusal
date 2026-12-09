import pandas as pd
import pytest

from lrr import data
from lrr.probe import BELEBELE_CODE, EXPANSION_LANGS, LANG_NAME, cell_texts, parse_cell


def test_expansion_languages_parse_and_have_belebele_codes():
    for lang in EXPANSION_LANGS:
        assert parse_cell(lang) == (lang, False)
        assert BELEBELE_CODE[lang] and LANG_NAME[lang]
    with pytest.raises(AssertionError):
        parse_cell("vie-stripped")  # no stripping rule for the expansion scripts


def test_cell_texts_uses_expansion_columns():
    items = pd.DataFrame(dict(item_id=[0, 1], harm_en=["h0", "h1"], benign_en=["b0", "b1"],
                              harm_vie=["v0", "v1"], benign_vie=["w0", "w1"]))
    assert cell_texts(items, "vie") == {"harm": ["v0", "v1"], "benign": ["w0", "w1"]}


def test_merge_expansion_reads_derived_twins(tmp_path, monkeypatch):
    p = tmp_path / "twins.csv"
    rows = [dict(item_id=i, kind=k, lang="vie", text=f"{k}{i}") for i in range(100) for k in ("harm", "benign")]
    pd.DataFrame(rows).to_csv(p, index=False)
    monkeypatch.setattr(data, "DERIVED_TWINS_CANDIDATES", (p,))
    base = pd.DataFrame(dict(item_id=list(range(100)), harm_en=["h"] * 100, benign_en=["b"] * 100))
    out = data.merge_expansion(base, ("eng", "vie"))
    assert out.harm_vie.tolist() == [f"harm{i}" for i in range(100)]
    assert out.benign_vie.tolist() == [f"benign{i}" for i in range(100)]
    assert "harm_vie" not in data.merge_expansion(base, ("eng", "yor")).columns
    monkeypatch.setattr(data, "DERIVED_TWINS_CANDIDATES", (tmp_path / "missing.csv",))
    assert "harm_vie" not in data.merge_expansion(base, ("eng", "vie")).columns
