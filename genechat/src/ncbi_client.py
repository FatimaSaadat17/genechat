"""Small, batched PubMed and ClinVar searches via Biopython Entrez."""

from __future__ import annotations

import json
import re
from contextlib import closing
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable
from urllib.error import HTTPError
from xml.etree import ElementTree as ET

from Bio import Entrez

# Serialize requests so Biopython's process-wide pacing also covers concurrent sessions.
_ENTREZ_LOCK = Lock()


class NCBIError(RuntimeError):
    """A search or response error suitable for display in the UI."""


@dataclass(frozen=True)
class Article:
    """A PubMed article with a nonempty abstract."""

    pmid: str
    title: str
    year: str
    journal: str
    abstract: str


@dataclass(frozen=True)
class ClinVarRecord:
    """One classification category for a ClinVar variation."""

    variation_id: str
    title: str
    category: str
    significance: str
    condition: str
    review_status: str


def _text(element: ET.Element | None) -> str:
    """Keep text inside inline markup such as italics and superscripts."""
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _articles(xml: bytes) -> list[Article]:
    root = ET.fromstring(xml)
    if root.tag != "PubmedArticleSet" or root.find(".//ERROR") is not None:
        raise NCBIError("PubMed returned an unexpected response. Please retry.")
    articles = []
    for citation in root.findall("PubmedArticle/MedlineCitation"):
        pmid = _text(citation.find("PMID"))
        article = citation.find("Article")
        if article is None or not pmid.isdigit():
            continue
        parts = []
        for section in article.findall("Abstract/AbstractText"):
            label = section.get("Label")
            if body := _text(section):
                parts.append(f"{label}: {body}" if label else body)
        if not parts:
            continue
        date = (_text(article.find("Journal/JournalIssue/PubDate/Year"))
                or _text(article.find("Journal/JournalIssue/PubDate/MedlineDate"))
                or _text(article.find("ArticleDate/Year")))
        year = re.search(r"\b\d{4}\b", date)
        articles.append(Article(
            pmid=pmid,
            title=_text(article.find("ArticleTitle")) or f"PubMed {pmid}",
            year=year.group() if year else "",
            journal=_text(article.find("Journal/Title")),
            abstract="\n".join(parts),
        ))
    return articles


def _classifications(result: dict[str, Any]) -> list[ClinVarRecord]:
    categories = {
        "germline_classification": "Germline",
        "clinical_impact_classification": "Somatic clinical impact",
        "oncogenicity_classification": "Oncogenicity",
        "clinical_significance": "Clinical significance",
    }
    records = []
    for uid in result["uids"]:
        item = result[str(uid)]
        if item.get("error") or not str(uid).isdigit():
            raise NCBIError("ClinVar could not return a variation summary. Please retry.")
        for field, category in categories.items():
            classification = item.get(field) or {}
            description = classification.get("description")
            if not description:
                continue
            traits = classification.get("trait_set") or item.get("trait_set") or []
            names = dict.fromkeys(t["trait_name"] for t in traits if t.get("trait_name"))
            records.append(ClinVarRecord(
                variation_id=str(uid),
                title=item.get("title") or f"Variation {uid}",
                category=category,
                significance=description,
                condition="; ".join(names) or "Not reported",
                review_status=classification.get("review_status") or "Not reported",
            ))
    return records


class NCBIClient:
    """Pass the contact email per request to keep Streamlit sessions independent."""

    def __init__(self, email: str) -> None:
        self.email = email.strip()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", self.email):
            raise NCBIError("Enter a valid NCBI contact email in Settings or .env.")

    def _request(self, operation: Callable[..., Any], db: str, **params: Any) -> bytes:
        """Entrez handles request spacing and retries transient failures including 429."""
        try:
            with _ENTREZ_LOCK, closing(operation(
                db=db, email=self.email, tool="genechat", **params
            )) as handle:
                return handle.read()
        except HTTPError as exc:
            if exc.code == 429:
                raise NCBIError("NCBI rate limit reached. Wait a minute and retry.") from exc
            raise NCBIError(f"NCBI returned HTTP {exc.code} for {db}. Check the query and retry.") from exc
        except OSError as exc:
            raise NCBIError(f"Could not reach NCBI {db}. Check your connection and retry.") from exc

    def _search(self, db: str, term: str, limit: int, **params: str) -> list[str]:
        data = json.loads(self._request(
            Entrez.esearch, db, term=term, retmax=limit, retmode="json", **params
        ))
        result = data["esearchresult"]
        if result.get("ERROR") or result.get("errorlist", {}).get("fieldsnotfound"):
            raise NCBIError(f"NCBI could not interpret the {db} search. Check your query.")
        return result["idlist"]

    def fetch_pubmed(self, query: str) -> list[Article]:
        """Return up to ten relevance-ranked abstracts in ESearch order."""
        if not query.strip():
            raise NCBIError("Enter a gene or variant.")
        try:
            ids = self._search("pubmed", f"({query.strip()}) AND hasabstract[filter]",
                               10, sort="relevance")
            if not ids:
                return []
            xml = self._request(Entrez.efetch, "pubmed", id=",".join(ids), retmode="xml")
            by_id = {a.pmid: a for a in _articles(xml)}
            return [by_id[uid] for uid in ids if uid in by_id]
        except (ValueError, KeyError, TypeError, AttributeError, ET.ParseError) as exc:
            raise NCBIError("Unable to read the PubMed response. Please retry.") from exc

    def fetch_clinvar(self, query: str) -> list[ClinVarRecord]:
        """Look up five variations and keep each reported classification separate."""
        if not query.strip():
            raise NCBIError("Enter a gene or variant.")
        first, *rest = query.split(maxsplit=1)
        term = query.strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", first) and not re.fullmatch(
            r"(?i)(rs|[A-Z])\d+[A-Z]?", first
        ):
            term = f"{first}[gene]" + (f" AND {rest[0]}" if rest else "")
        try:
            ids = self._search("clinvar", term, 5)
            if not ids:
                return []
            raw = self._request(Entrez.esummary, "clinvar", id=",".join(ids), retmode="json")
            return _classifications(json.loads(raw)["result"])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise NCBIError("Unable to read the ClinVar summaries. Please retry.") from exc
