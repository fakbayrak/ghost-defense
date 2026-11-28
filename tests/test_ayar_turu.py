"""scripts/ayar_turu.py CVAE seçim kuralı (plan 2026-11-27-cvae.md + 2026-11-28 sapması)."""
import importlib.util
from pathlib import Path

import pytest

_yol = Path(__file__).resolve().parents[1] / "scripts" / "ayar_turu.py"
_spec = importlib.util.spec_from_file_location("ayar_turu", _yol)
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)
KATLAR = [f"K{i}" for i in range(7)]


def satirlar(etiket, sade, ort, kl):
    return [dict(etiket=etiket, kurulum="A", tohum="0", test_mac=k, dogrulama_minSADE=sade, dogrulama_ortADE=ort, kl=kl)
            for k in KATLAR]


@pytest.fixture
def tr(monkeypatch):   # Transformer doğrulama ADE 5,50
    monkeypatch.setattr(a, "kazanan", lambda rs: ("tr", {}))
    return [dict(etiket="tr", kurulum="A", tohum="0", test_mac=k, dogrulama_ADE=5.5) for k in KATLAR]


def test_coken_secilmez_kosulu_gecen_once(tr):
    rs = tr + satirlar("cv_b0.5_e0", 5.0, 5.5, 0.01)       # en düşük minSADE ama çökmüş
    rs += satirlar("cv_b1_e2", 5.2, 5.54, 2.0)             # koşulu geçer
    rs += satirlar("cv_b0.5_e2", 5.1, 5.60, 1.8)           # daha iyi minSADE ama koşulu geçmez
    assert a.cvae_kazanani(rs)[0] == "cv_b1_e2" and a.cvae_kazanani(rs)[2]


def test_gecen_yoksa_en_iyi_cokmemis(tr):
    rs = tr + satirlar("cv_b0.5_e0", 5.0, 5.5, 0.01) + satirlar("cv_b0.5_e2", 5.1, 5.60, 1.8)
    rs += satirlar("cv_b1_e2", 5.2, 5.70, 2.0)
    e, _, gecti = a.cvae_kazanani(rs)
    assert e == "cv_b0.5_e2" and not gecti


def test_hepsi_cokmus_yok(tr):
    assert a.cvae_kazanani(tr + satirlar("cv_b1_e0", 5.0, 5.5, 0.1)) is None
