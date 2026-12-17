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
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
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
