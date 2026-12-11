import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("sahne3d_aktar", Path(__file__).parents[1] / "scripts" / "sahne3d_aktar.py")
sahne3d = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sahne3d)


def _sahte(n=5):
    rng = np.random.default_rng(0)
    return {
        "pos": rng.uniform(0, 100, (2 * n, 23, 2)).astype(np.float32), "mask": np.ones((2 * n, 23), bool),
        "top_z": rng.uniform(0, 3, 2 * n).astype(np.float32), "rol": np.ones((2 * n, 22), np.int8),
        "segment_id": np.r_[np.zeros(n), np.ones(n)].astype(np.int32), "t": np.arange(2 * n, dtype=np.float32) / 10,
        "seg_oyuncu": np.tile(np.arange(22), (2, 1)), "oyuncu_id": np.array([f"P{i}" for i in range(22)]),
        "rol_kodlari": np.array(["?", "TW"]), "mac_id": np.array("X"), "hz": np.array(10.0),
    }


def test_konumlar_npz_ile_ayni():
    d = _sahte()
    j = sahne3d.aktar(d, 1, hayalet=np.zeros((5, 11, 2)))
    k = d["segment_id"] == 1
    np.testing.assert_allclose(np.array(j["xy"]).reshape(5, 22, 2), d["pos"][k][:, :22], atol=0.006)
    np.testing.assert_allclose(np.array(j["top"]), np.c_[d["pos"][k][:, 22], d["top_z"][k]], atol=0.006)
    assert len(j["oyuncular"]) == 22 and len(j["hayalet"]) == 5
