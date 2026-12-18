"""Human gene loci and matched, balanced Hi-C contacts from HiGlass."""

import base64
import json
import re
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

ENSEMBL = "https://grch37.rest.ensembl.org/lookup/symbol/homo_sapiens/"
HIGLASS = "https://higlass.io/api/v1/"
DATASET = "CQMd6V_cRw6iCI_-Unl3PQ"  # Rao 2014 GM12878 MboI, pooled replicates
BINS = 96


class ContactError(Exception):
    """A recoverable problem limited to the structure viewer."""


@dataclass
class Region:
    symbol: str
    chromosome: str
    gene_start: int  # All intervals are zero-based, half-open.
    gene_end: int
    start: int
    step: int
    contacts: np.ndarray

    @property
    def centers(self):
        return self.start + (np.arange(len(self.contacts)) + 0.5) * self.step


def fetch(url):
    try:
        with urlopen(url, timeout=15) as response:
            return json.load(response)
    except (OSError, ValueError) as exc:
        if url.startswith(ENSEMBL):
            raise ContactError("Ensembl lookup failed. Check the human gene symbol and retry.") from exc
        raise ContactError("HiGlass could not return contacts. Please retry.") from exc


def contact_matrix(first, count, zoom, size):
    """Request only the stored lower triangle, including cross-tile contacts."""
    blocks = range(first // size, (first + count - 1) // size + 1)
    keys = {(x, y): f"{DATASET}.{zoom}.{x}.{y}" for y in blocks for x in blocks if x <= y}
    tiles = fetch(HIGLASS + "tiles/?" + urlencode({"d": list(keys.values())}, doseq=True))
    matrix = np.full((count, count), np.nan)
    positions = np.arange(first, first + count)
    for (x, y), key in keys.items():
        tile = tiles[key]
        dtype = {"float16": "<f2", "float32": "<f4"}[tile["dtype"]]
        raw = base64.b64decode(tile["dense"], validate=True)
        data = np.frombuffer(raw, dtype=dtype).reshape(size, size)
        rows, cols = (np.flatnonzero(positions // size == b) for b in (y, x))
        matrix[np.ix_(rows, cols)] = data[np.ix_(positions[rows] % size, positions[cols] % size)]
    matrix = np.tril(matrix) + np.tril(matrix, -1).T
    matrix[~np.isfinite(matrix) | (matrix < 0)] = np.nan
    if not np.any(np.tril(matrix, -1) > 0):
        raise ContactError("No usable contacts in this region. Try a wider window.")
    return matrix


def load_region(symbol, step):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,39}", symbol):
        raise ContactError("Enter a human gene symbol first, for example TP53 R175H.")
    try:
        gene = fetch(ENSEMBL + symbol.upper() + "?content-type=application/json")
        meta = fetch(HIGLASS + "tileset_info/?d=" + DATASET)[DATASET]
        if gene["assembly_name"] != "GRCh37" or meta["coordSystem"] != "hg19":
            raise ContactError("Gene and contact data must both use GRCh37/hg19.")
        chrom = "chr" + gene["seq_region_name"]
        offset = 0
        for name, length in meta["chromsizes"]:
            if name == chrom:
                break
            offset += length
        else:
            raise ContactError("This chromosome is unavailable in the Hi-C dataset.")
        start, end = gene["start"] - 1, gene["end"]
        size = meta["bins_per_dimension"]
        zoom = next(z for z in range(meta["max_zoom"] + 1)
                    if size * step * 2**z == meta["max_width"])
        if not 0 <= start < end <= length or length < BINS * step:
            raise ContactError("This locus is outside the supported chromosome range.")
        # Cooler bins restart at each chromosome. HiGlass indexes their global starts.
        local = min(max(0, (start + end) // (2 * step) - BINS // 2), length // step - BINS)
        matrix = contact_matrix(offset // step + local, BINS, zoom, size)
        return Region(gene["display_name"], chrom, start, end, local * step, step, matrix)
    except (KeyError, ValueError, TypeError, StopIteration) as exc:
        raise ContactError("Unexpected genome API response. Try another gene or retry later.") from exc


def reconstruct(matrix):
    """Classical multidimensional scaling on inverse cube-root contact scores."""
    valid = np.isfinite(np.diag(matrix)) & ((matrix > 0).sum(axis=1) >= 5)
    scores = matrix[np.ix_(valid, valid)].copy()
    np.fill_diagonal(scores, 0)
    positive = scores[scores > 0]
    if len(scores) < 8 or positive.size < 0.5 * scores.size:
        return None
    floor = np.percentile(positive, 5)
    squared = np.maximum(np.nan_to_num(scores), floor) ** (-2 / 3)
    np.fill_diagonal(squared, 0)
    means = squared.mean(axis=0)
    gram = -0.5 * (squared - means - means[:, None] + squared.mean())
    values, vectors = np.linalg.eigh(gram)
    if values[-3] <= 0:
        return None
    xyz = np.full((len(matrix), 3), np.nan)
    xyz[valid] = vectors[:, -3:] * np.sqrt(values[-3:])
    return xyz
