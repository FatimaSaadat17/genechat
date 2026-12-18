"""Streamlit entry point for genechat."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv

from src.ncbi_client import ClinVarRecord, NCBIClient, NCBIError
from src.rag_engine import RAGEngine, RAGError, Source, generate_answer, load_encoder

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="genechat · DNA facts", page_icon="🧬")
load_dotenv(Path(__file__).with_name(".env"))
state = st.session_state
state.setdefault("messages", [])
state.setdefault("engine", None)
state.setdefault("records", [])
state.setdefault("warnings", [])
base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
provider = urlparse(base_url).hostname if base_url else "api.openai.com"
local = provider in {"localhost", "127.0.0.1", "::1"}


@st.cache_resource(show_spinner=False)
def encoder() -> SentenceTransformer:
    """Share only model weights across sessions."""
    return load_encoder()


def index_query(query: str, email: str) -> None:
    """Commit a new search only after a usable collection is ready."""
    if not query:
        st.error("Enter a gene or variant.")
        return
    try:
        client = NCBIClient(email)
    except NCBIError as exc:
        st.error(str(exc))
        return
    articles, records, warnings = [], [], []
    with st.spinner("Fetching PubMed abstracts…"):
        try:
            articles = client.fetch_pubmed(query)
        except NCBIError as exc:
            warnings.append(str(exc))
    with st.spinner("Fetching ClinVar summaries…"):
        try:
            records = client.fetch_clinvar(query)
        except NCBIError as exc:
            warnings.append(str(exc))
    if not articles and not records:
        for warning in warnings:
            st.warning(warning)
        st.error("No records to index. Try a gene symbol or check the search settings.")
        return
    with st.spinner("Building the index… First use downloads MiniLM."):
        try:
            engine = RAGEngine(encoder(), articles, records)
        except Exception as exc:
            # Model downloads and native Chroma bindings raise backend-specific errors.
            st.error(f"Indexing failed ({type(exc).__name__}). Check package installation "
                     "and access to Hugging Face for the first model download.")
            return
    previous = state.engine
    state.update(engine=engine, gene=query, article_count=len(articles), records=records,
                 messages=[], warnings=warnings)
    if previous is not None:
        previous.close()


def clinical_card(record: ClinVarRecord) -> None:
    """Display a classification with its own conditions and review status."""
    with st.container(border=True):
        st.caption(record.category.upper())
        st.markdown("**" + record.significance + "**")
        st.write(record.title)
        st.caption("Conditions")
        st.write(record.condition)
        st.caption("Review status")
        st.write(record.review_status)
        st.markdown(f"[ClinVar #{record.variation_id} ↗]"
                    f"(https://www.ncbi.nlm.nih.gov/clinvar/variation/{record.variation_id}/)")


def source_panel(sources: list[Source], answer: str) -> None:
    """Keep the original retrieval results with each answer across reruns."""
    with st.expander("View Retrieved Sources"):
        for i, source in enumerate(sources):
            if i:
                st.divider()
            label = source.citation.strip("[]")
            if source.pmid and source.citation in answer:
                label += " · Cited"
            if source.variation_id:
                label += f" · Variation {source.variation_id}"
            st.caption(" · ".join(filter(None, [label, source.journal, source.year])))
            st.markdown("**" + source.title + "**")
            st.write(source.text)
            st.markdown(f"[Open in {source.source_type} ↗]({source.url})")


st.html("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
  <svg viewBox="0 0 44 44" width="44" height="44" aria-hidden="true">
    <rect width="44" height="44" rx="13" fill="#08786B"/>
    <g fill="none" stroke-width="2.4" stroke-linecap="round">
      <path stroke="#9ce4d3" d="M15 12H29M17 17H27M17 27H27M15 32H29"/>
      <path stroke="white" d="M14 8C14 24 30 20 30 36M30 8C30 24 14 20 14 36"/>
    </g>
  </svg>
  <span style="font-size:32px;font-weight:750;letter-spacing:-1.3px">genechat</span>
</div>
""")
view = st.radio("Workspace", ["Quick facts", "Literature & chat", "Chromatin explorer"],
                horizontal=True, label_visibility="collapsed")
if view == "Quick facts":
    from src.facts import show

    show()
    st.stop()

with st.sidebar:
    st.subheader("Literature search")
    query = st.text_input("Gene / Variant", "BRCA1", max_chars=150,
                          help="Try BRCA1 or TP53 R175H.").strip()
    env_email = os.getenv("NCBI_EMAIL", "").strip()
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    with st.expander("Settings", expanded=not env_email or not (env_key or local)):
        email = st.text_input("NCBI_EMAIL", placeholder="Using .env" if env_email else "you@example.org",
                              help="NCBI uses this address to contact you about requests.").strip() or env_email
        key = st.text_input("OPENAI_API_KEY", type="password",
                            placeholder="Using .env" if env_key else "Required for hosted chat").strip()
        api_key = key or ("ollama" if local else env_key)
        model = st.text_input("Model", os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
        st.caption(f"Chat provider · {provider}  \nSet OPENAI_BASE_URL in .env to change providers.")
    if st.button("Fetch & Index Live Data", type="primary", width="stretch"):
        index_query(query, email)
    if state.engine is not None:
        st.divider()
        st.subheader("ClinVar")
        st.caption(f"Indexed query · {state.gene}")
        if not state.records:
            st.info("No ClinVar classifications indexed.")
        for record in state.records:
            clinical_card(record)

if view == "Chromatin explorer":
    from src.genome_view import viewer

    viewer(query)
    st.stop()

suggestion = None
if state.engine is None:
    st.header("Explore the evidence")
    st.write("Enter a gene or variant in the sidebar, then select **Fetch & Index Live Data**. "
             "Add your NCBI email in Settings if you haven’t configured it yet.")
    for symbol, question in (
        ("BRCA1", "Which conditions do the retrieved studies discuss?"),
        ("TP53 R175H", "What does ClinVar report about this variant?"),
    ):
        with st.container(border=True):
            st.badge(symbol, color="green")
            st.write(question)
else:
    st.subheader(f"Evidence for {state.gene}")
    st.caption(f"{state.article_count} PubMed abstracts  ·  {len(state.records)} ClinVar classifications")
    for warning in state.warnings:
        st.warning(warning)
    if query != state.gene:
        st.info(f"Chat still uses {state.gene}. Fetch the new query to switch.")
    starters = st.empty()
    if not state.messages:
        with starters.container():
            st.write("Ask a question or try one of these prompts.")
            options = []
            if state.article_count:
                options.append("What findings do the retrieved studies report?")
            if state.records:
                options.append("Which variants and classifications does ClinVar report?")
            for option in options:
                if st.button(option, width="stretch"):
                    suggestion = option
    for message in state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                source_panel(message["sources"], message["content"])

question = st.chat_input("Ask about the indexed evidence…", disabled=state.engine is None,
                         max_chars=2000) or suggestion
if question and question.strip():
    if not api_key or not model:
        st.warning("Set an API key and model in Settings to start chatting.")
    else:
        with st.chat_message("user"):
            st.write(question)
        previous = tuple(m["content"] for m in state.messages if m["role"] == "user")
        with st.spinner("Retrieving passages and checking citations…"):
            try:
                sources = state.engine.retrieve(f"{state.gene} {question}")
                answer = generate_answer(question, sources, model=model, api_key=api_key,
                                         base_url=base_url, indexed_query=state.gene,
                                         previous_questions=previous)
            except RAGError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not complete the search ({type(exc).__name__}). Try indexing again.")
            else:
                state.messages.extend([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer, "sources": sources},
                ])
                starters.empty()
                with st.chat_message("assistant"):
                    st.write(answer)
                    source_panel(sources, answer)

st.caption("For literature review only. Check the sources before relying on an answer. "
           "Keep identifying patient information out of queries.")
