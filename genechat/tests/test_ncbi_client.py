"""Exercise Entrez requests and parsing without using the network."""

import json
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
from Bio import Entrez

from src.ncbi_client import Article, ClinVarRecord, NCBIClient, NCBIError


@pytest.fixture
def client() -> NCBIClient:
    return NCBIClient("reader@example.org")


def search(monkeypatch: pytest.MonkeyPatch, ids: list[str]) -> Mock:
    """Return a mock ESearch handle with a known ranking."""
    data = json.dumps({"esearchresult": {"idlist": ids}}).encode()
    mock = Mock(return_value=BytesIO(data))
    monkeypatch.setattr(Entrez, "esearch", mock)
    return mock


def test_pubmed_rank_markup_sections_and_dates(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    request = search(monkeypatch, ["100", "200", "300"])
    xml = b"""<PubmedArticleSet>
    <PubmedArticle><MedlineCitation><PMID>200</PMID><Article>
      <Journal><JournalIssue><PubDate><MedlineDate>2021 Dec-2022 Jan</MedlineDate>
      </PubDate></JournalIssue></Journal>
      <Abstract><AbstractText>Second result.</AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle>
    <PubmedArticle><MedlineCitation><PMID>100</PMID><Article>
      <Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
      <Title>Example Journal</Title></Journal>
      <ArticleTitle>Review of <i>BRCA1</i> &amp; data</ArticleTitle>
      <Abstract><AbstractText Label="AIM">Study <b>one</b>.</AbstractText>
      <AbstractText Label="RESULTS">Two samples.</AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle>
    <PubmedArticle><MedlineCitation><PMID>300</PMID><Article/>
    </MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    fetch = Mock(return_value=BytesIO(xml))
    monkeypatch.setattr(Entrez, "efetch", fetch)
    articles = client.fetch_pubmed("BRCA1")
    assert articles == [
        Article("100", "Review of BRCA1 & data", "2024", "Example Journal",
                "AIM: Study one.\nRESULTS: Two samples."),
        Article("200", "PubMed 200", "2021", "", "Second result."),
    ]
    assert request.call_args.kwargs["retmax"] == 10
    assert request.call_args.kwargs["sort"] == "relevance"
    assert fetch.call_args.kwargs["id"] == "100,200,300"
    assert fetch.call_args.kwargs["email"] == client.email
    assert fetch.return_value.closed


def test_clinvar_categories_and_traits(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    request = search(monkeypatch, ["42", "43"])
    result = {
        "uids": ["42", "43"],
        "42": {
            "title": "Example variant",
            "germline_classification": {
                "description": "Uncertain significance", "review_status": "single submitter",
                "trait_set": [{"trait_name": "A"}, {"trait_name": "B"}, {"trait_name": "A"}],
            },
            "clinical_impact_classification": {"description": ""},
            "oncogenicity_classification": {
                "description": "Example status", "trait_set": [{"trait_name": "C"}]
            },
        },
        "43": {"clinical_significance": {"description": "Other"}, "trait_set": []},
    }
    summary = Mock(return_value=BytesIO(json.dumps({"result": result}).encode()))
    monkeypatch.setattr(Entrez, "esummary", summary)
    assert client.fetch_clinvar("TP53 R175H") == [
        ClinVarRecord("42", "Example variant", "Germline", "Uncertain significance",
                      "A; B", "single submitter"),
        ClinVarRecord("42", "Example variant", "Oncogenicity", "Example status", "C", "Not reported"),
        ClinVarRecord("43", "Variation 43", "Clinical significance", "Other", "Not reported", "Not reported"),
    ]
    assert request.call_args.kwargs["term"] == "TP53[gene] AND R175H"
    assert summary.call_args.kwargs["retmode"] == "json"


def test_no_hits_skip_fetch(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    search(monkeypatch, [])
    monkeypatch.setattr(Entrez, "efetch", Mock(side_effect=AssertionError))
    assert client.fetch_pubmed("unknown") == []


def test_rate_limit(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    error = HTTPError("url", 429, "limit", {}, None)
    monkeypatch.setattr(Entrez, "esearch", Mock(side_effect=error))
    with pytest.raises(NCBIError, match="rate limit"):
        client.fetch_pubmed("BRCA1")


def test_bad_xml(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    search(monkeypatch, ["101"])
    monkeypatch.setattr(Entrez, "efetch", Mock(return_value=BytesIO(b"<broken>")))
    with pytest.raises(NCBIError, match="PubMed"):
        client.fetch_pubmed("BRCA1")


def test_bad_summary(client: NCBIClient, monkeypatch: pytest.MonkeyPatch) -> None:
    search(monkeypatch, ["123"])
    monkeypatch.setattr(Entrez, "esummary", Mock(return_value=BytesIO(b'{"error":"error"}')))
    with pytest.raises(NCBIError, match="ClinVar"):
        client.fetch_clinvar("rs123")
