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


def test_modelden_hayalet_hizali_ve_ortak_maskeli():
    """Küçük difüzyon (CPU): 70 karelik segment (1 tam + kaydırılmış son pencere) → [n,11,2], hizalı, saha içi."""
    import sys

    import torch
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from hayalet_harita import hayalet_uret
    from ghostdef.modeller.difuzyon import HayaletDifuzyon

    n = 70
    rng = np.random.default_rng(0)
    pos = rng.uniform(20, 80, (n, 23, 2)).astype(np.float32)
    pos[:, 22] = pos[:, 3] + 0.5            # top 3. hücum yuvasında → topa sahip
    mask = np.ones((n, 23), bool)
    mask[:, 20] = False                      # bir savunma yuvası yok
    z = np.zeros(n, np.float32)
    for ortak in (False, True):
        torch.manual_seed(0)
        m = HayaletDifuzyon("A", d=32, baslik=4, blok=2, ff=64, T=20, K=2, S=3, ortak=ortak).eval()
        sonuc = hayalet_uret(m, pos, mask, mask, z, ortak=ortak)
        h = sonuc[0] if ortak else sonuc
        assert h.shape == ((n, 22, 2) if ortak else (n, 11, 2)) and np.isfinite(h).all()
        sav = h[:, 11:] if ortak else h
        assert sav.min() > -30 and sav.max() < 135        # makul aralık
        if ortak:
            uret = sonuc[1]
            assert uret[:, 11:20].all() and uret[:, 21].all() and not uret[:, 20].any()   # yuva 20 maskeli
            assert not uret[:, 3].any()                                  # topa sahip hiç üretilmez
            np.testing.assert_array_equal(h[:, 3], pos[:, 3])            # ... gerçek kalır


def test_tohum_tekrarlanir_ve_sinirda_ziplamaz():
    """tohum yolu: aynı tohum → aynı çıktı; pencere başına aynı gürültüyle birleştirmede sınırda sıçrama yok."""
    import sys

    import torch
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from hayalet_harita import hayalet_uret
    from ghostdef.modeller.difuzyon import HayaletDifuzyon

    n = 120                                   # 3 pencere (0, 10.., son hizalı) → birkaç sınır
    rng = np.random.default_rng(1)
    pos = rng.uniform(20, 80, (n, 23, 2)).astype(np.float32)
    pos[:, :] = pos[:1]                       # sabit sahne: kare arası değişim yalnız üretimden gelir
    mask = np.ones((n, 23), bool)
    z = np.zeros(n, np.float32)
    torch.manual_seed(0)
    m = HayaletDifuzyon("A", d=32, baslik=4, blok=2, ff=64, T=20, K=2, S=3).eval()
    h1 = hayalet_uret(m, pos, mask, mask, z, tohum=7)
    h2 = hayalet_uret(m, pos, mask, mask, z, tohum=7)
    np.testing.assert_array_equal(h1, h2)
    assert np.abs(np.diff(h1, axis=0)).max() < 2.0


def test_ortak_hann_birlestirme_uretilmeyen_gercek_kalir():
    """Sahte ortak model: sabit ofset döndürür. Topa sahip ajan (hiç üretilmez) gerçek konumda kalır;
    üretilenlerde değer ofset (Hann ortalaması sabit ofseti korur); maskeli ajan üretilmez."""
    import sys

    import torch
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from hayalet_harita import L, hayalet_uret

    class Sahte(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, y):
            return torch.full((y["hucum"].shape[0], 1, L, 22, 2), 50.0)

    n = 70
    pos = np.full((n, 23, 2), 30.0, np.float32)
    pos[:, :11] += np.arange(11)[None, :, None]         # hücumcular ayrı konumda
    pos[:, 22] = pos[:, 3] + 0.5                          # top 3. yuvada
    mask = np.ones((n, 23), bool)
    mask[:, 20] = False
    h, uret = hayalet_uret(Sahte(), pos, mask, mask, np.zeros(n, np.float32), ortak=True)
    assert not uret[:, 3].any() and uret[:, [0, 1, 11, 21]].all() and not uret[:, 20].any()
    np.testing.assert_array_equal(h[:, 3], pos[:, 3])
    np.testing.assert_allclose(h[:, [0, 1, 11, 21]], 50.0, atol=1e-4)
    np.testing.assert_array_equal(h[:, 20], pos[:, 20])


def test_pencere_birlestirme_sinirda_ziplamaz():
    """Sahte model: her pencere kendi sabit ofsetini döndürür (ham ortalamada pencere girip çıkınca sıçrama olurdu);
    Hann ağırlıklı birleştirmede kare arası değişim pencere ofset farkından çok küçük kalmalı."""
    import sys

    import torch
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from hayalet_harita import L, hayalet_uret

    class Sahte(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, y):
            w = y["hucum"].shape[0]
            return (torch.arange(w).float() * 10)[:, None, None, None, None].expand(w, 1, L, 11, 2)

    n = 120
    pos = np.zeros((n, 23, 2), np.float32)
    mask = np.ones((n, 23), bool)
    h = hayalet_uret(Sahte(), pos, mask, mask, np.zeros(n, np.float32))
    assert np.abs(np.diff(h, axis=0)).max() < 2.0      # ham ortalamada 10 / (üst üste pencere sayısı) ≈ 2+ sıçrar
    assert np.abs(np.diff(h[:4], axis=0)).max() < 1e-4 and np.abs(np.diff(h[-4:], axis=0)).max() < 1e-4   # ilk/son karede sıçrama yok
    np.testing.assert_allclose(h[0], 0.0, atol=1e-4)                                                    # kenarda tek pencere tam ağırlıkta


def test_kenar_kirpma_alan_tutarli():
    d = _sahte(12)
    j = sahne3d.aktar(d, 1, hayalet=np.zeros((12, 11, 2)), hucum=np.zeros((12, 11, 2)), hucum_uretilen=np.ones((12, 11)), kenar=3)
    k = d["segment_id"] == 1
    assert j["kenar_kirpma"] == 3
    for a in ("t", "xy", "maske", "top", "hayalet", "hayalet_hucum", "hayalet_hucum_uretilen"):
        assert len(j[a]) == 6, a
    np.testing.assert_allclose(j["t"], d["t"][k][3:-3], atol=0.006)
    assert "kenar_kirpma" not in sahne3d.aktar(d, 1)
