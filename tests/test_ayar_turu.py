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


def test_etkilesimsiz_isleri(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "CIKTI", tmp_path)
    with pytest.raises(SystemExit):   # önkoşul: a3 A tohum 0–2 bitmiş olmalı
        a.isler("e", [], a.MACLAR, None)
    for t in (0, 1, 2):
        for k in a.MACLAR:
            (tmp_path / f"tr_a3_lr1e-4_A_t{t}_{k}.csv").touch()
    j = a.isler("e", [], a.MACLAR, None)
    assert len(j) == 21 and len({i for i, _ in j}) == 21 and all(i.startswith("tr_a3_etk_A_t") for i, _ in j)
    for _, k in j:
        assert "--etkilesimsiz" in k and k[k.index("--lr") + 1] == "0.0001" and "ayar/a3_etk/t" in " ".join(k)


def test_etkilesimsiz_fark_ve_kural():
    rs = [dict(etiket=e, kurulum="A", tohum=str(t), test_mac=k, ADE=v)
          for t in (0, 1, 2) for i, k in enumerate(KATLAR)
          for e, v in (("a3_lr1e-4", 5.6), ("a3_etk", 5.7 if i < 5 else 5.5))]
    f, iyi = a.etk_farki(rs)
    assert len(f) == 21 and iyi == 15 and a.etk_sonucu(f, iyi) == "anlamlı fark yok"   # ort. +0,043 < 0,05
    assert a.etk_sonucu(f + 0.01, iyi) == "etkileşim faydalı"
    assert a.etk_sonucu(f[:20], iyi) == "eksik"


def test_bicim_isleri():
    j = a.isler("p", [], a.MACLAR, None)
    assert len(j) == 14
    for i, k in j:
        b = k[k.index("--bicim") + 1]
        assert b in ("adim", "puruzsuz") and k[k.index("--lr") + 1] == "0.0001" and "--etkilesimsiz" not in k
        assert f"ayar/a3_{b}/t0" in " ".join(k) and "_A_t0_" in i


def test_transfer_l4_isleri(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "CIKTI", tmp_path)
    o = a.isler("o", [], a.MACLAR, None)
    assert [i for i, _ in o] == ["og_t0", "og_t1", "og_t2"]
    assert all("--test-idsse" in k and f"ayar/onegitim/t{t}" in k for t, (_, k) in enumerate(o))
    j = a.isler("t4", [], a.MACLAR, None)
    assert len(j) == 42 + 21                                   # ön eğitim yok → C listelenmez
    (tmp_path / "og_t1.csv").write_text("x")
    j = a.isler("t4", [], a.MACLAR, None)
    c = [(i, k) for i, k in j if i.startswith("tf_C-og")]
    assert len(c) == 21 and all("_t1_" in i for i, _ in c)
    assert all(k[k.index("--onegitim") + 1].replace("\\", "/").endswith("onegitim/t1/A_esik0.pt") for _, k in c)


def test_transfer_kurali():
    rs = []
    for t in (0, 1, 2):
        for i, m in enumerate(a.MACLAR):
            rs.append({"etiket": "A-ref", "kurulum": "A", "tohum": str(t), "mac_sayisi": "3", "test_mac": m, "ADE": "6.0"})
            rs.append({"etiket": "C-og", "kurulum": "A", "tohum": str(t), "mac_sayisi": "3", "test_mac": m,
                       "ADE": "5.9" if i else "6.1"})
    f, iyi = a.transfer_farki(rs, "C-og", 3)
    assert len(f) == 21 and iyi == 18
    assert a.transfer_sonucu(f, iyi) == "transfer faydalı"
