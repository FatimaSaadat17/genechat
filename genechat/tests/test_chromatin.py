import base64
from unittest.mock import Mock

import numpy as np
import pytest

from src import chromatin as c


def test_cross_tile_and_mixed_precision(monkeypatch):
    tiles = {}
    for key, values, dtype in [
        ("0.0", [[1, 0], [2, 3]], "<f4"),
        ("0.1", [[4, 5], [6, 7]], "<f4"),
        ("1.1", [[8, 0], [9, np.nan]], "<f2"),
    ]:
        a = np.array(values, dtype=dtype)
        tiles[f"{c.DATASET}.9.{key}"] = dict(dense=base64.b64encode(a), dtype=a.dtype.name)
    monkeypatch.setattr(c, "fetch", lambda url: tiles)
    np.testing.assert_allclose(c.contact_matrix(1, 3, 9, 2),
                               [[3, 5, 7], [5, 8, 9], [7, 9, np.nan]])


def test_locus(monkeypatch):
    gene = dict(display_name="BRCA1", start=41196312, end=41277500,
                assembly_name="GRCh37", seq_region_name="17")
    meta = dict(coordSystem="hg19", chromsizes=[["previous", 2500171864], ["chr17", 81195210]],
                bins_per_dimension=256, max_zoom=14, max_width=4194304000)
    monkeypatch.setattr(c, "fetch", Mock(side_effect=[gene, {c.DATASET: meta}]))
    matrix = Mock(return_value=np.ones((96, 96)))
    monkeypatch.setattr(c, "contact_matrix", matrix)
    region = c.load_region("brca1", 16000)
    assert region.start == 40464000
    assert region.gene_start == 41196311
    matrix.assert_called_once_with(620 * 256 + 69, 96, 10, 256)


def test_invalid_symbol(monkeypatch):
    request = Mock()
    monkeypatch.setattr(c, "fetch", request)
    with pytest.raises(c.ContactError):
        c.load_region("a/b", 8000)
    request.assert_not_called()


def test_reconstruction():
    assert c.reconstruct(np.eye(20)) is None
    a = np.fromfunction(lambda x, y: 1 / (1 + abs(x - y)), (20, 20))
    a[5, :] = a[:, 5] = np.nan
    xyz = c.reconstruct(a)
    assert xyz.shape == (20, 3)
    assert np.isnan(xyz[5]).all()
    assert np.isfinite(np.delete(xyz, 5, axis=0)).all()
