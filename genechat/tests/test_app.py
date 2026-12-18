"""Streamlit interaction tests without live accounts or a model download."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src import ncbi_client, rag_engine

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_search_chat_and_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial search works, failed indexing preserves chat, and success resets it."""
    paper = ncbi_client.Article("123", "Example title", "2024", "Journal", "Example abstract")
    record = ncbi_client.ClinVarRecord("12", "Test record", "Germline", "Example", "A", "Reviewed")
    source = rag_engine.Source(paper.title, paper.abstract, "PubMed", pmid=paper.pmid)
    monkeypatch.setenv("NCBI_EMAIL", "reader@example.org")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(ncbi_client.NCBIClient, "fetch_pubmed",
                        Mock(side_effect=[[paper], [], [paper]]))
    monkeypatch.setattr(ncbi_client.NCBIClient, "fetch_clinvar",
                        Mock(side_effect=[[record], [], ncbi_client.NCBIError("ClinVar unavailable")]))
    monkeypatch.setattr(rag_engine, "load_encoder", Mock(return_value=object()))
    engines = [Mock(), Mock()]
    engines[0].retrieve.return_value = [source]
    monkeypatch.setattr(rag_engine, "RAGEngine", Mock(side_effect=engines))
    monkeypatch.setattr(rag_engine, "generate_answer", Mock(return_value="Example [PMID: 123]"))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    app.radio[0].set_value("Literature & chat").run()
    assert app.chat_input[0].disabled
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.session_state["records"] == [record]
    app.chat_input[0].set_value("What was reported?").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any(e.label == "View Retrieved Sources" for e in app.expander)
    assert any(source.url in m.value for m in app.markdown)
    app.sidebar.text_input[0].set_value("TP53 R175H")
    app.sidebar.button[0].click().run()
    assert app.error and len(app.chat_message) == 2
    assert app.session_state["gene"] == "BRCA1"
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.warning[0].value == "ClinVar unavailable"
    assert app.session_state["messages"] == []
    assert app.session_state["gene"] == "TP53 R175H"
    engines[0].close.assert_called_once()


def test_explorer_without_index(monkeypatch):
    import numpy as np
    from src import chromatin

    contacts = np.fromfunction(lambda i, j: 1 / (1 + abs(i - j)), (96, 96))
    region = chromatin.Region("TP53", "chr17", 7560000, 7590000, 6800000, 16000, contacts)
    lookup = Mock(return_value=region)
    monkeypatch.setattr(chromatin, "load_region", lookup)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[0].set_value("Chromatin explorer").run()
    app.sidebar.text_input[0].set_value("TP53 R175H")
    app.main.button[0].click().run()
    assert not app.exception
    lookup.assert_called_once_with("TP53", 16000)
    assert len(app.get("plotly_chart")) == 2
    app.sidebar.text_input[0].set_value("BRCA1").run()
    assert not app.get("plotly_chart")
    app.radio[0].set_value("Literature & chat").run()
    assert not app.exception and app.chat_input[0].disabled


def test_quick_facts(monkeypatch):
    from src import chromatin

    lookup = Mock(return_value=dict(display_name="BRCA1", seq_region_name="17",
                  start=11, end=20, assembly_name="GRCh37", biotype="protein_coding", id="ENSG1"))
    monkeypatch.setattr(chromatin, "fetch", lookup)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.sidebar.text_input and not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("10 DNA base pairs" in m.value for m in app.markdown)
    lookup.return_value = dict(assembly_name="GRCh37.p13", top_level_region=[
        dict(name=n, length=100, coord_system="chromosome")
        for n in [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]])
    app.selectbox[0].set_value("Human genome").run()
    assert not app.exception and len(app.table[0].value) == 25
