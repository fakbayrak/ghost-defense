import numpy as np
import pandas as pd

from ghostdef.data import gsr, gsr_on
from ghostdef.data.ortak_format import kontrol
from ghostdef.data.sablon import Sablon


def _satir(kare, tid, takim, rol, x, y):
    return dict(kare=kare, track_id=tid, takim=takim, rol=rol, x=x, y=y)


def test_iz_birlestir():
    sat = [_satir(k, 1, 0, "oyuncu", 10 + 0.1 * k, 20) for k in range(50)]
    sat += [_satir(k, 2, 0, "oyuncu", 10 + 0.1 * k, 20) for k in range(60, 100)]      # 10 kare sonra, aynı yerden: birleşir
    sat += [_satir(k, 3, 1, "oyuncu", 10 + 0.1 * k, 20) for k in range(60, 100)]      # başka takım: birleşmez
    sat += [_satir(k, 4, 0, "oyuncu", 90, 60) for k in range(60, 100)]                # çok uzak: birleşmez
    sat += [_satir(k, 5, 0, "oyuncu", 10, 20) for k in range(10, 20)]                 # zaman örtüşmesi: birleşmez
    t, n = gsr_on.iz_birlestir(pd.DataFrame(sat))
    assert n == 1 and t[t.track_id == 1].kare.nunique() == 90 and set(t.track_id) == {1, 3, 4, 5}


def test_iz_doldur_ara_deger_ve_ekstrapolasyon():
    xy = np.full((60, 2), np.nan)
    xy[:10] = np.c_[np.arange(10.0), np.zeros(10)]            # 1 m/kare = 10 m/s → vmax 8 ile sınırlanır
    xy[15:30] = [20.0, 5.0]                                    # [10,15) boşluk 5 kare → doğrusal
    o, kod = gsr_on.iz_doldur(xy)
    assert (kod[10:15] == 1).all() and np.all(np.diff(o[9:16, 0]) > 0)
    np.testing.assert_allclose(o[12], 0.5 * (xy[9] + xy[15]), atol=2.0)
    assert (kod[30:50] == 2).all() and (kod[50:] == -1).all()  # ≤20 kare öteleme, kalanı boş
    assert np.linalg.norm(o[30] - xy[29]) < 1e-6 and np.isfinite(o[49]).all()   # durgun iz yerinde kalır
    ilk = np.full((30, 2), np.nan)
    ilk[10:] = 3.0
    o2, k2 = gsr_on.iz_doldur(ilk)
    assert (k2[:10] == 2).all() and np.allclose(o2[:10], 3.0)  # baştaki boşluk geriye öteleme (durgun)
    assert (gsr_on.iz_doldur(np.full((5, 2), np.nan))[1] == -1).all()


def test_ekstrapolasyon_hiz_sonumlu():
    xy = np.full((40, 2), np.nan)
    xy[:6] = np.c_[np.arange(6) * 0.5, np.zeros(6)]            # 5 m/s
    o, _ = gsr_on.iz_doldur(xy)
    adim = np.linalg.norm(np.diff(o[5:26], axis=0), axis=1)
    assert np.all(np.diff(adim) < 0) and adim[0] <= 0.5 + 1e-9  # monoton sönüyor


def test_sablon_doldur_sureklilik():
    hedef = np.c_[np.linspace(0, 10, 50), np.full(50, 30.0)]
    seri = hedef.copy() + [3.0, -2.0]
    seri[10:30] = np.nan
    o = gsr_on.sablon_doldur(seri, hedef)
    assert np.isfinite(o).all() and np.abs(np.diff(o, axis=0)).max() < 2.0   # uçlarda sıçrama yok
    np.testing.assert_allclose(gsr_on.sablon_doldur(np.full((50, 2), np.nan), hedef), hedef)


def test_hucum_yonu():
    sat = [_satir(k, 1, 0, "kaleci", 5.0, 30) for k in range(30)] + [_satir(k, 2, 1, "kaleci", 100.0, 30) for k in range(30)]
    ham = gsr.ham_mac(pd.DataFrame(sat), 30, "t", hz=None)
    assert gsr_on.hucum_yonu(ham) == (True, "kaleci")
    ham2 = gsr.ham_mac(pd.DataFrame(sat[30:]), 30, "t", hz=None)   # yalnız takım 1'in kalecisi sağda → takım 0 solda
    assert gsr_on.hucum_yonu(ham2) == (True, "kaleci(tek)")


def _klip():
    """12 s, 25 Hz: takım 0 (hücum, top yakında) ve 1; 7. oyuncu 2–5 s kadraj dışı; takım 1'in kalecisi hiç görünmüyor."""
    rng = np.random.default_rng(0)
    sat = []
    taban = {0: [(8, 34)] + [(30 + 6 * (i % 5), 10 + 12 * (i // 5)) for i in range(10)],
             1: [(97, 34)] + [(55 + 6 * (i % 5), 10 + 12 * (i // 5)) for i in range(10)]}
    for tk in (0, 1):
        for i, (bx, by) in enumerate(taban[tk]):
            if tk == 1 and i == 0:
                continue
            for k in range(300):
                if tk == 0 and i == 7 and 50 <= k < 125:
                    continue
                sat.append(_satir(k, tk * 20 + i, tk, "kaleci" if i == 0 else "oyuncu",
                                  bx + 0.02 * k + rng.normal(0, .02), by + rng.normal(0, .02)))
    for k in range(300):   # top takım 0'ın 4. oyuncusunun yanında (+0,5 m); tablo ortak koordinatta
        sat.append(_satir(k, 99, -1, "top", taban[0][4][0] + 0.02 * k + 0.5, taban[0][4][1]))
    t = pd.DataFrame(sat)
    return t


def test_pencere_uretimi_iki_kol():
    t = _klip()
    ham = gsr.ham_mac(t, 300, "t")
    top = gsr_on.top_hazirla(ham)
    liste = gsr_on.pencere_listesi(ham, top)
    assert len(liste["baslar"]) == 8 and set(liste["hucum"]) == {0} and liste["takim0_sol"]
    rng = np.random.default_rng(1)
    sb = gsr_on.SablonBilgi(Sablon(rng.normal(0, 8, (10, 2)), rng.normal(0, 8, (10, 2))),
                            rng.normal(0, 8, (2, 10, 2)), np.array([10.0, 95.0]), np.array([[30.0, 0.1], [30.0, 0.1]]))
    of, ist = gsr_on.pencere_uret(ham, top, liste, sb, "t", "etiket")
    N = 8 * 50
    assert of["pos"].shape == (N, 23, 2) and of["mask"].all() and of["doldurma"].shape == (N, 23)
    assert (of["rol"][:, 0] == gsr_on.GK_ID).all() and (of["rol"][:, 11] == gsr_on.GK_ID).all()
    assert (of["doldurma"][:, 11] == 3).all()                     # takım 1 kalecisi yok → hedef
    assert ist["hucum_gozlenen"] < 1.0 and ist["hucum_sablon"] + ist["hucum_ekstra"] + ist["hucum_ara"] > 0   # kadraj dışı 7. oyuncu doldu
    assert ((of["gorunur"] & ~of["mask"]).sum() == 0) and of["gorunur"][of["doldurma"] > 0].sum() == 0
    kt = kontrol(of)
    assert kt["oyuncu_hiz_asim_orani"] < 0.01 and kt["saha_disi_orani"] == 0


def test_sicrama_suz():
    k = np.arange(50)
    x = 10 + 0.1 * k                                           # 2,5 m/s (25 Hz)
    x[20] += 15.0                                              # tek kare sıçrama → 375 m/s
    sat = [_satir(int(i), 1, 0, "oyuncu", x[i], 20.0) for i in k] + [_satir(int(i), 2, 0, "top", 50, 30) for i in k]
    t, n = gsr_on.sicrama_suz(pd.DataFrame(sat), 12.0)
    assert n == 1 and 20 not in t[t.track_id == 1].kare.to_numpy() and (t.rol == "top").sum() == 50
    t2, n2 = gsr_on.sicrama_suz(t, 12.0)
    assert n2 == 0                                              # normal hareket korunur


def test_sicrama_suz_10hz():
    k = np.arange(100)
    x = 10 + 0.1 * k + np.where(k % 2 == 0, 0.3, -0.3)        # 25 Hz titreme: ±0,3 m → 25 Hz'te >12 m/s, 10 Hz kovada yok
    sat = [_satir(int(i), 1, 0, "oyuncu", x[i], 20.0) for i in k]
    assert gsr_on.sicrama_suz(pd.DataFrame(sat), 12.0)[1] > 0
    assert gsr_on.sicrama_suz_hz(pd.DataFrame(sat), 12.0, 10)[1] == 0
    x2 = x.copy(); x2[40] += 20.0                               # kova 16'nın ortasındaki kare sıçrar → atılır
    sat = [_satir(int(i), 1, 0, "oyuncu", x2[i], 20.0) for i in k]
    t, n = gsr_on.sicrama_suz_hz(pd.DataFrame(sat), 12.0, 10)
    assert n >= 1 and t.x.max() < 30
