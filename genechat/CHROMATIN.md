# Chromatin explorer

Run from the genechat directory with Python 3.13.

```sh
python3 -m venv .venv-viewer
.venv-viewer/bin/python -m pip install -r requirements.txt
.venv-viewer/bin/python -m streamlit run app.py
```

Choose **Chromatin explorer**, enter a human gene symbol such as **BRCA1** in the sidebar, select a window and click **Load contacts**. This works independently of literature indexing, NCBI email, and chat credentials. The first token of a search such as **TP53 R175H** is sent to Ensembl as a symbol. Use public gene symbols only. No variant-specific folding is calculated.

## Data and coordinates

The [Ensembl GRCh37 REST API](https://grch37.rest.ensembl.org/) resolves the locus. [HiGlass](https://higlass.io/api/v1/tileset_info/?d=CQMd6V_cRw6iCI_-Unl3PQ) supplies ICE-balanced, pooled GM12878 MboI Hi-C contacts from [Rao et al. (2014)](https://doi.org/10.1016/j.cell.2014.11.021). These contacts describe this cell line and assay. The chat continues to cite only indexed literature and ClinVar records.

Each view uses 96 consecutive genomic bins at 8, 16 or 32 kb. Windows shift near chromosome ends to keep complete bins. The heading shows one-based inclusive coordinates. Plot positions are bin centers in megabases. Gold indicates the portion of the gene in view.

## Interpreting the 3D view

The app computes one illustrative embedding locally. It converts contacts to relative distances using an inverse cube root and applies classical multidimensional scaling. The method panel gives filtering and imputation details. Gaps break the chain where bins were excluded. Sparse regions may show only the 2D map. No physical units, orientation, single-cell conformation or variant effects can be inferred from this visualization.
