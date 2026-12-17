"""Exercise real in-memory Chroma with deterministic, offline test embeddings."""

import json
from functools import partial

import httpx
import numpy as np
import pytest

from src import rag_engine as rag
from src.ncbi_client import Article, ClinVarRecord


class Encoder:
    """Small tokenizer and embedding stub to avoid downloading MiniLM in CI."""

    max_seq_length = 64

    def tokenizer(self, text: str, **kwargs: object) -> dict:
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[1, 0] if "trait" in t else [0, 1] for t in texts], dtype=np.float32)


def test_retrieval_isolation_and_ranking() -> None:
    papers = [Article(str(i), f"Paper {i}", "2024", "Journal", "x" * 100) for i in range(7)]
    record = ClinVarRecord("4", "Example", "Germline", "Test", "trait", "Reviewed")
    first = rag.RAGEngine(Encoder(), papers, [record])
    second = rag.RAGEngine(Encoder(), papers[:1], [])
    try:
        results = first.retrieve("trait")
        assert len({r.url for r in results}) == 5
        assert results[0].citation == "[ClinVar]"
        assert "Reviewed" in results[0].text
        assert second.retrieve("trait")[0].url == "https://pubmed.ncbi.nlm.nih.gov/0/"
        assert len(second.retrieve("trait")) == 1
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("reply", ["Uncited.", "Unknown [PMID: 99]", "A [PMID: 1]\n\nB"])
def test_reject_bad_citations(reply: str) -> None:
    with pytest.raises(rag.RAGError, match="citations"):
        rag._checked_answer(reply, [rag.Source("Title", "Text", "PubMed", pmid="1")])


def test_chat_payload_and_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the installed OpenAI client against an in-process HTTP transport."""
    calls = []
    response = "Finding [PMID: 1]."

    def endpoint(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "example",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": response}}],
        })

    http = httpx.Client(transport=httpx.MockTransport(endpoint))
    monkeypatch.setattr(rag, "OpenAI", partial(rag.OpenAI, http_client=http))
    source = rag.Source("Title", "Passage", "PubMed", pmid="1")
    url = "http://localhost:11434/v1"
    assert rag.generate_answer("Question", [source], model="example", api_key="ollama",
                               base_url=url) == response
    assert str(calls[0].url) == url + "/chat/completions"
    messages = json.loads(calls[0].content)["messages"]
    assert rag.INSUFFICIENT in messages[0]["content"]
    assert json.loads(messages[1]["content"])["sources"][0]["passage"] == "Passage"
    assert rag.generate_answer("?", [], model="example", api_key="") == rag.INSUFFICIENT
    assert len(calls) == 1
