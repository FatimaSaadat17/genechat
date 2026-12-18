"""Simple lookups using the same human reference as the folding viewer."""

import re

import streamlit as st

from src import chromatin

ASSEMBLY = "https://grch37.rest.ensembl.org/info/assembly/homo_sapiens?content-type=application/json"


def gene_facts(symbol):
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,39}", symbol):
        st.info("Enter a single human gene name like BRCA1.")
        return
    data = chromatin.fetch(chromatin.ENSEMBL + symbol + "?content-type=application/json")
    length = data["end"] - data["start"] + 1
    name = (data.get("description") or "").split(" [Source:")[0]
    with st.container(border=True):
        st.subheader(data["display_name"])
        if name:
            st.write(name)
        st.write(f"**Location**  ·  Chromosome {data['seq_region_name']}")
        st.write(f"**Length**  ·  {length:,} DNA base pairs")
        kind = data["biotype"]
        st.write("**Type**  ·  " + ("Contains instructions for making a protein"
                 if kind == "protein_coding" else kind.replace("_", " ")))
        with st.expander("Exact position and source"):
            st.write(f"From {data['start']:,} to {data['end']:,} on {data['assembly_name']}.")
            st.markdown(f"[View gene on Ensembl](https://grch37.ensembl.org/Homo_sapiens/Gene/Summary?g={data['id']})")


def genome_facts():
    data = chromatin.fetch(ASSEMBLY)
    lengths = {r["name"]: r["length"] for r in data["top_level_region"]
               if r["coord_system"] == "chromosome"}
    names = [str(i) for i in range(1, 23)] + ["X", "Y"]
    longest = max(names, key=lengths.__getitem__)
    with st.container(border=True):
        st.subheader("Human reference genome")
        st.write("A reference genome is a standard DNA map researchers use for comparison.")
        st.write("**Chromosomes**  ·  1 through 22, plus X and Y")
        st.write(f"**Longest chromosome**  ·  {longest} with {lengths[longest]:,} base pairs")
        st.write(f"**Mitochondrial DNA**  ·  {lengths['MT']:,} base pairs")
        with st.expander("See all lengths"):
            st.table([{"Chromosome": n, "Base pairs": f"{lengths[n]:,}"} for n in names + ["MT"]])
        st.caption(f"Source · [Ensembl {data['assembly_name']}]({ASSEMBLY})")


def show():
    st.header("Look up DNA facts")
    st.write("A genome is the full set of DNA. A gene is one section of it.")
    target = st.selectbox("What do you want to explore?", ["One human gene", "Human genome"])
    st.caption("A base pair is one step on the DNA ladder. We use it to measure DNA length.")
    try:
        if target == "Human genome":
            genome_facts()
        else:
            with st.form("gene_lookup"):
                symbol = st.text_input("Gene name", "BRCA1", max_chars=40,
                                       help="Try TP53 or CFTR.").strip().upper()
                search = st.form_submit_button("Show facts", type="primary")
            if search:
                gene_facts(symbol)
    except (chromatin.ContactError, KeyError, TypeError, ValueError, AttributeError):
        if target == "Human genome":
            st.warning("Couldn’t load the human genome. Try again in a moment.")
        else:
            st.warning("Couldn’t look up that gene. Check the name or try again in a moment.")
