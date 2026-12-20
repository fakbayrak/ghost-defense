"""Korner modelleri, ölçütler ve durdurulabilir eğitim (sentetik veri; plan 2026-12-17-korner-duran-top)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_sc = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_sc))
import korner_ortak as ko  # noqa: E402


def sentetik(n=24, tohum=0):
    r = np.random.default_rng(tohum)
    T = dict(tur=r.integers(0, 2, n), mac_id=np.array([f"m{i % 6}" for i in range(n)]))
    T["top_xy"] = np.tile([105.0, 0.0], (n, 1))
    T["a_xy"] = np.stack([r.uniform(85, 104, (n, 11)), r.uniform(5, 63, (n, 11))], -1)
    T["a_var"] = np.ones((n, 11), bool)
    T["a_kaleci"] = np.zeros((n, 11), bool); T["a_kaleci"][:, 0] = True
    T["a_vurucu"] = np.zeros((n, 11), bool); T["a_vurucu"][:, 1] = True
    # savunma = hücumcuya yakın (öğrenilebilir) + gürültü
    d = T["a_xy"] + r.normal(0, 1.0, (n, 11, 2)); d[:, 0] = [101, 34]
    T["d_xy"] = d
    T["d_var"] = np.ones((n, 11), bool)
    T["d_var"][:3, 5] = False                      # birkaç eksik oyuncu
    T["d_kaleci"] = np.zeros((n, 11), bool); T["d_kaleci"][:, 0] = True
    T["d_gorunur"] = np.ones((n, 11), bool)
    return ko.tensorle(T)


def test_tensorle_kaleci_disarida_ve_eksik_maske():
    D = sentetik()
    assert D["y"].shape == (24, 10, 2) and D["y_m"][:3].sum(1).tolist() == [9, 9, 9] and D["y_m"][3:].all()
    assert not np.any(np.isclose(D["y"][:, :, 0], 101) & np.isclose(D["y"][:, :, 1], 34))   # kaleci hedefte yok


def test_eslestir_hata_permutasyon_degismez():
    D = sentetik()
    y, ym = D["y"][5], D["y_m"][5]
    assert ko.eslestir_hata(y, y, ym) == 0
    assert ko.eslestir_hata(y[::-1].copy(), y, ym) == 0     # sıra önemsiz
    assert ko.eslestir_hata(y + [3, 4], y, ym) == pytest.approx(5.0)


def test_baselineler_ve_gercekcilik():
    D = sentetik()
    sab = ko.sablon_ogren(D)
    assert sab[0].shape == (10, 2)
    h = ko.hata_tablosu(ko.sablon_tahmin(sab, D), D)
    assert h.shape == (24, 1) and np.isfinite(h).all()
    s = ko.adam_adama_s_sec(D)
    assert s in (0, 1, 2, 3, 4, 5, 6, 8, 10)
    g = ko.gercekcilik(ko.adam_adama_tahmin(D, s), D)
    assert {"ceza_say_W1", "alti_say_W1", "enyakin_hucumcu_W1", "direk_yakin_oran_fark"} <= set(g)
    # gerçeği olduğu gibi verirsek W1 ve fark 0
    g0 = ko.gercekcilik(np.stack([np.concatenate([D["y"][i][D["y_m"][i]], np.full((10 - D["y_m"][i].sum(), 2), 0.0)]) for i in range(24)])[:, None], D)
    assert g0["enyakin_hucumcu_W1"] < 5 and g0["ceza_say_ort_fark"] == pytest.approx(0, abs=0.2)


@pytest.mark.parametrize("ad", ["transformer", "difuzyon"])
def test_model_kayip_ve_uretim(ad):
    D = sentetik()
    m = ko.MODELLER[ad]()
    k = m.kayip(D, "cpu")
    assert torch.isfinite(k) and k.requires_grad
    tah = m.uret(D, "cpu", K=3) if ad == "difuzyon" else m.uret(D, "cpu")
    assert tah.shape == (24, 3 if ad == "difuzyon" else 1, 10, 2) and np.isfinite(tah).all()
    assert tah[..., 0].min() >= -1 and tah[..., 0].max() <= 106


@pytest.mark.parametrize("ad", ["transformer", "difuzyon"])
def test_durdur_ve_devam_kesintisiz_kosuyla_ayni(ad, tmp_path):
    Dtr, Dva = sentetik(32, 1), sentetik(12, 2)
    kw = dict(epoch=6, batch=16, secim_her=2, secim_K=2, sabir=99, ilerleme=False, ckpt_her=100)
    ref, durum_ref = ko.egit_kat(ad, Dtr, Dva, tmp_path / "ref.pt", tmp_path / "yok", **kw)
    durdur = tmp_path / "DURDUR"
    durdur.write_text("")
    with pytest.raises(ko.Durduruldu):          # 1. epoch sonunda durur
        ko.egit_kat(ad, Dtr, Dva, tmp_path / "c.pt", durdur, **kw)
    assert (tmp_path / "c.pt").exists()
    durdur.unlink()
    m, durum = ko.egit_kat(ad, Dtr, Dva, tmp_path / "c.pt", durdur, **kw)   # kaldığı yerden
    assert durum["ep"] == 6 and len(durum["gunluk"]) == 6
    for a, b in zip(ref.state_dict().values(), m.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-5)
