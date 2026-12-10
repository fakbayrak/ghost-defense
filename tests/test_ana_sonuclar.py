"""scripts/ana_sonuclar.py: ad eşleme ve tohum/birim birleştirme (plan 2026-12-07-ana-deney-sonuclari.md)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_yol = Path(__file__).resolve().parents[1] / "scripts" / "ana_sonuclar.py"
_spec = importlib.util.spec_from_file_location("ana_sonuclar", _yol)
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


def test_kisa_ad_ve_tohum():
    assert a.kisa("Difüzyon (L4) · t2") == ("Difüzyon", 2)
    assert a.kisa("Transformer (şablon, L4, lr 3e-4) · t0") == ("Transformer", 0)
    assert a.kisa("CVAE (örnek ort.)") == (None, None)   # örnek ort. satırı ayrı işlenir, düz modelle karışmaz


def test_ozetle_once_birim_sonra_tohum():
    # 2 tohum × 2 birim: tohum ortalamaları 1,5 ve 3,5 → ort 2,5, std (ddof=0) 1
    b = pd.DataFrame({"model": "LSTM", "kurulum": "A", "tohum": [0, 0, 1, 1], "birim": ["x", "y"] * 2,
                      "ADE": [1.0, 2.0, 3.0, 4.0]})
    for o, _ in a.OLCUTLER[1:]:
        b[o] = np.nan
    r = a.ozetle(b).iloc[0]
    assert r.ADE_ort == 2.5 and r.ADE_std == 1.0 and r.tohum_sayisi == 2 and r.birim_sayisi == 2
