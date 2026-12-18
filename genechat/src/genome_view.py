"""Interactive contact map and local chromatin reconstruction."""

import numpy as np
import plotly.graph_objects as go

from src import chromatin

GOLD = "#D58A17"


def contact_plot(region):
    mb = region.centers / 1e6
    data = region.contacts
    ceiling = np.nanpercentile(data[data > 0], 98)
    fig = go.Figure(go.Heatmap(
        x=mb, y=mb, z=data, zmin=0, zmax=ceiling,
        colorscale=["#f7fafa", "#9de1cf", "#20988a", "#085955", "#153449"],
        colorbar=dict(title="ICE", thickness=12, len=0.7),
        hoverongaps=False, hovertemplate="%{x:.3f} × %{y:.3f} Mb<br>Contact %{z:.5g}<extra></extra>",
    ))
    a = max(region.start, region.gene_start) / 1e6
    b = min(region.start + len(data) * region.step, region.gene_end) / 1e6
    for edge in (a, b):
        fig.add_vline(x=edge, line_color=GOLD, line_width=1.5)
        fig.add_hline(y=edge, line_color=GOLD, line_width=1.5)
    fig.update_xaxes(title=f"{region.chromosome} · Mb", constrain="domain")
    fig.update_yaxes(autorange="reversed", scaleanchor="x", constrain="domain", title="Mb")
    fig.update_layout(height=530, margin=dict(l=10, r=10, t=15, b=10), plot_bgcolor="#cbcfd5")
    return fig


def folding_plot(region, xyz):
    mb = region.centers / 1e6
    half = region.step / 2
    gene = ((region.centers + half > region.gene_start) &
            (region.centers - half < region.gene_end))
    fig = go.Figure(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers",
        line=dict(width=6, color=mb, colorscale="Teal"),
        marker=dict(size=np.where(gene, 6, 3), color=np.where(gene, GOLD, "#08786B")),
        text=[f"{region.chromosome} · {p:.3f} Mb" for p in mb],
        hovertemplate="%{text}<extra></extra>", connectgaps=False,
    ))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0),
                      scene=dict(aspectmode="data", **{axis: dict(visible=False)
                                 for axis in ("xaxis", "yaxis", "zaxis")}))
    return fig


def viewer(query):
    import streamlit as st

    st.header("Chromatin explorer")
    st.caption("Human · GRCh37 / hg19 · GM12878 · Rao et al. (2014) · MboI")
    symbol = query.split()[0].upper() if query else ""
    st.write("Uses the first gene symbol in the sidebar. Variant terms are ignored. "
             "Only the symbol goes to Ensembl. HiGlass receives tile IDs.")
    step = st.selectbox("Window around gene midpoint", [16000, 8000, 32000],
                        format_func=lambda n: f"{chromatin.BINS*n/1e6:g} Mb  ·  {n//1000} kb per bin")
    key = (symbol, step)
    if st.button(f"Load contacts for {symbol}" if symbol else "Load contacts",
                 key="load_contacts", type="primary", disabled=not symbol):
        st.session_state.pop("region", None)
        with st.spinner("Looking up the locus and fetching Hi-C contacts…"):
            try:
                region = chromatin.load_region(*key)
                st.session_state.region = (key, region)
            except chromatin.ContactError as exc:
                st.warning(str(exc))
    previous, region = st.session_state.get("region", (None, None))
    if previous != key:
        return
    stop = region.start + len(region.contacts) * step
    st.subheader(f"{region.symbol} · {region.chromosome}:{region.start + 1:,}–{stop:,}")
    if region.gene_start < region.start or region.gene_end > stop:
        st.info("The window shows only part of this gene.")
    contacts, fold = st.tabs(["2D contact map", "3D genome folding"])
    with contacts:
        st.caption("Gold lines mark the gene. Darker cells show stronger contacts. "
                   "Gray marks missing data. Hover for ICE-balanced scores.")
        st.plotly_chart(contact_plot(region), theme=None, width="stretch")
        st.caption("Color saturates at the 98th percentile of positive scores.")
    with fold:
        st.caption("Illustrative reconstruction from pooled Hi-C contacts. Many folds can "
                   "fit these data. This view cannot establish a single cell’s shape or a variant effect.")
        xyz = chromatin.reconstruct(region.contacts)
        if xyz is None:
            st.info("Too few informative contacts for 3D. Try a wider window.")
        else:
            st.plotly_chart(folding_plot(region, xyz), theme=None, width="stretch")
            st.caption("Drag to rotate · Scroll to zoom · Gold beads overlap the gene · "
                       "Hover for bin centers. Gaps indicate excluded bins.")
            with st.expander("How the model is calculated"):
                st.write("Classical multidimensional scaling embeds the bins in three dimensions "
                         "using relative distances proportional to contact score raised to −⅓. "
                         "Bins with missing diagonals or fewer than five positive entries are omitted. "
                         "Weak, zero and missing pairs among retained bins use the fifth percentile "
                         "of positive off-diagonal scores. Orientation and scale are arbitrary.")
    st.caption(f"[Ensembl locus](https://grch37.ensembl.org/Homo_sapiens/Location/View?"
               f"r={region.chromosome[3:]}:{region.start+1}-{stop}) · "
               f"[HiGlass dataset]({chromatin.HIGLASS}tileset_info/?d={chromatin.DATASET}) · "
               "[Rao et al.](https://doi.org/10.1016/j.cell.2014.11.021) · "
               "These views are separate from chat evidence.")
