import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ghostdef.data import gsr, gsr_on, video_giris as vg
from ghostdef.data.ortak_format import N_TAKIM, SAHA_X, SAHA_Y
from ghostdef.data.yuva_hizala import perm_uygula, yuva_hizala

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import gsr_goruntu_aktar as gga  # noqa: E402


def _satir(kare, tid, takim, rol, x, y):
    return dict(kare=kare, track_id=tid, takim=takim, rol=rol, x=x, y=y)


# ---------------------------------------------------------------- 1. Macar yuva hizalaması
def test_yuva_hizala_permutasyon_ve_ortak_import():
    assert gga.yuva_hizala is yuva_hizala
    assert gga.perm_uygula is perm_uygula

    W, L, adim = 4, 50, 10
    T = (W - 1) * adim + L
    t = np.arange(T)[:, None]
    taban = np.stack([
        np.linspace(5.0, 95.0, N_TAKIM),
        np.linspace(8.0, 60.0, N_TAKIM),
    ], axis=-1)
    gercek = taban[None] + np.stack([0.05 * t, 0.03 * np.sin(t / 7.0)], axis=-1)
    gercek[:, 0, :] = [5.0, 34.0]  # kaleci sabit

    rng = np.random.default_rng(7)
    pos_w = np.stack([gercek[w * adim:w * adim + L] for w in range(W)])
    pos_karisik = pos_w.copy()
    for w in range(1, W):
        p = np.r_[0, rng.permutation(np.arange(1, N_TAKIM))]
        pos_karisik[w] = pos_w[w][:, p]

    perms = yuva_hizala(pos_karisik, adim=adim)
    assert perms.shape == (W, N_TAKIM)
    assert (perms[:, 0] == 0).all()
    hizali = perm_uygula(pos_karisik, perms)
    np.testing.assert_allclose(hizali, pos_w, atol=1e-9)

    etiket_w = np.tile(np.arange(N_TAKIM), (W, 1))
    etiket_karisik = np.stack([etiket_w[w, np.argsort(perms[w])] for w in range(W)])
    # Doğrudan perm_uygula 2B desteği
    assert (perm_uygula(etiket_karisik, perms) == etiket_w).all()

    # Özel adım ve NaN toleransı
    pos_nan = pos_karisik.copy()
    pos_nan[1, 0:5, 3, :] = np.nan
    perms_nan = yuva_hizala(pos_nan, adim=15)
    np.testing.assert_allclose(perm_uygula(pos_karisik, perms_nan), pos_w, atol=1e-9)

    # Sınır durumları
    assert yuva_hizala(np.empty((0, L, N_TAKIM, 2))).shape == (0, N_TAKIM)
    with pytest.raises(ValueError):
        yuva_hizala(pos_w, adim=L)


# ---------------------------------------------------------------- 2. Hava topu / saha dışı top süzgeci
def test_top_suz_saha_disi_hava_topu():
    fps = 10.0
    xy = np.c_[np.linspace(30.0, 40.0, 20), np.full(20, 34.0)]
    xy[5] = [SAHA_X + 8.0, 34.0]   # saha dışı (x > 108)
    xy[12] = [36.0, -5.0]          # saha dışı (y < -3)
    xy[14] = [37.0, SAHA_Y + 5.0]  # saha dışı (y > 71)
    temiz, rapor = gsr_on.top_suz(xy, fps=fps, saha_pay=3.0, max_hiz=38.0)
    assert np.isnan(temiz[[5, 12, 14]]).all()
    assert np.isfinite(temiz[np.setdiff1d(np.arange(20), [5, 12, 14])]).all()
    assert rapor["saha_disi_atilan"] == 3
    assert rapor["hiz_atilan"] == 0 and rapor["yalitik_atilan"] == 0
    assert rapor["kalan_gecerli"] == 17


def test_top_suz_sicrama_atilir_sert_sut_korunur():
    fps = 10.0
    # (a) 1 karelik 80 m/s sıçrama (0,1 s'de +8 m)
    xy1 = np.c_[40.0 + 0.5 * np.arange(20), np.full(20, 34.0)]
    xy1[10, 0] += 8.0
    t1, r1 = gsr_on.top_suz(xy1, fps=fps, max_hiz=38.0)
    assert np.isnan(t1[10]).all()
    assert np.isfinite(t1[np.arange(20) != 10]).all()
    assert r1["hiz_atilan"] == 1 and r1["yalitik_atilan"] == 0

    # (b) 2 karelik 80 m/s sıçrama (ardışık 10 ve 11. karelerde)
    xy2 = np.c_[40.0 + 0.5 * np.arange(20), np.full(20, 34.0)]
    xy2[10:12, 0] += 8.0
    t2, r2 = gsr_on.top_suz(xy2, fps=fps, max_hiz=38.0, min_iz_uzunluk=3)
    assert np.isnan(t2[10:12]).all()
    assert np.isfinite(t2[np.setdiff1d(np.arange(20), [10, 11])]).all()
    assert r2["hiz_atilan"] == 2

    # (c) Uç karedeki tekil sıçrama
    xy_uc = np.c_[40.0 + 0.5 * np.arange(20), np.full(20, 34.0)]
    xy_uc[0, 0] += 10.0
    t_uc, r_uc = gsr_on.top_suz(xy_uc, fps=fps, max_hiz=38.0)
    assert np.isnan(t_uc[0]).all() and np.isfinite(t_uc[1:]).all() and r_uc["hiz_atilan"] == 1

    # (d) Normal 25 m/s sert şut korunur
    sut = np.c_[20.0 + 2.5 * np.arange(20), np.full(20, 34.0)]
    t_sut, r_sut = gsr_on.top_suz(sut, fps=fps, max_hiz=38.0)
    np.testing.assert_allclose(t_sut, sut)
    assert r_sut["toplam_atilan"] == 0


def test_top_suz_yalitik_tespit_ve_vg_baglami():
    fps = 10.0
    xy = np.full((60, 2), np.nan)
    xy[10:25] = np.c_[np.linspace(30.0, 37.0, 15), np.full(15, 34.0)]
    xy[45] = [50.0, 34.0]  # yalıtık 1 karelik sahte tespit
    temiz, rapor = gsr_on.top_suz(xy, fps=fps, max_hiz=38.0, komsu_pencere=3, min_iz_uzunluk=3)
    assert np.isnan(temiz[45]).all()
    assert np.isfinite(temiz[10:25]).all()
    assert rapor["yalitik_atilan"] == 1 and rapor["hiz_atilan"] == 0

    # video_giris.top_suz hava_suz=True sarmalayıcısı
    df = pd.DataFrame([
        dict(kare=k, track_id=-1, takim=-1, rol="top", x=30.0 + 0.5 * (k - 10), y=34.0)
        for k in range(10, 25)
    ] + [
        dict(kare=45, track_id=-1, takim=-1, rol="top", x=50.0, y=34.0),          # yalıtık
        dict(kare=15, track_id=-1, takim=-1, rol="top", x=SAHA_X + 10.0, y=34.0),  # saha dışı
    ]).drop_duplicates("kare", keep="last")
    df_t, n_at = vg.top_suz(df, vmax=38.0, fps=fps, hava_suz=True)
    assert n_at == 2 and 45 not in df_t.kare.to_numpy() and 15 not in df_t.kare.to_numpy()


# ---------------------------------------------------------------- 3. Parça-boyu yön kilidi
def test_parca_yon_kilidi_kaleci_kaybinda_donmez():
    # 250 kare (10 Hz): ilk 200 karede kaleciler normal (0: x=8, 1: x=97); son 50 karede
    # kaleciler kaybolur ve takım 0 saha oyuncuları takım 1'in önüne geçer (x=75 > x=60).
    sat = []
    for k in range(250):
        if k < 200:
            sat.append(_satir(k, 1, 0, "kaleci", 8.0, 34.0))
            sat.append(_satir(k, 2, 1, "kaleci", 97.0, 34.0))
            sat.append(_satir(k, 3, 0, "oyuncu", 35.0, 30.0))
            sat.append(_satir(k, 4, 1, "oyuncu", 65.0, 38.0))
        else:
            sat.append(_satir(k, 3, 0, "oyuncu", 75.0, 30.0))
            sat.append(_satir(k, 4, 1, "oyuncu", 60.0, 38.0))
    ham_parca = gsr.ham_mac(pd.DataFrame(sat), 250, "parca", hz=None)
    ham_pencere4 = gsr.ham_mac(pd.DataFrame([r for r in sat if r["kare"] >= 200]), 250, "p4", hz=None)

    # Tek başına pencere 4'te yön 180° ters döner
    assert gsr_on.hucum_yonu(ham_pencere4) == (False, "agirlik_merkezi")
    # Parça-boyu kilit tüm parça için True (takım 0 solda) kalır
    sol, yontem, guven = gsr_on.hucum_yonu_parca(ham_parca)
    assert sol is True and yontem == "kaleci" and guven > 0.9

    # Yalnız 2 karelik hatalı kaleci etiketi (kaleci_min_kare=5 altı) ağırlık merkezine düşer
    sat_gurultu = [_satir(k, 3, 0, "oyuncu", 30.0, 34.0) for k in range(30)]
    sat_gurultu += [_satir(k, 4, 1, "oyuncu", 70.0, 34.0) for k in range(30)]
    sat_gurultu += [_satir(0, 9, 0, "kaleci", 99.0, 34.0), _satir(1, 9, 0, "kaleci", 99.0, 34.0)]
    ham_g = gsr.ham_mac(pd.DataFrame(sat_gurultu), 30, "g", hz=None)
    assert gsr_on.hucum_yonu_parca(ham_g, kaleci_min_kare=5)[:2] == (True, "agirlik_merkezi")

    # Hiç oyuncu yoksa güvenli belirsiz dönüşü
    ham_bos = gsr.ham_mac(pd.DataFrame([_satir(0, 1, -1, "top", 50.0, 34.0)]), 10, "bos", hz=None)
    assert gsr_on.hucum_yonu_parca(ham_bos) == (True, "belirsiz", 0.0)


# ---------------------------------------------------------------- 4. Sağlam sahip kararı & V7 uçtan uca
def test_saglam_sahip_ve_min_temas_esigi():
    # 100 kare (10 Hz) → 6 aday pencere: 0, 10, 20, 30, 40, 50
    # - takım 0 oyuncusu (30, 34), takım 1 oyuncusu (70, 34)
    # - kare 0..49: top (50, 34) — her iki oyuncuya 20 m uzak (temassız!)
    #   ancak kare 20'de 1 karelik sahte hava topu takım 1'in dibine (70.2, 34) ışınlanıyor!
    # - kare 50..99: top (30.4, 34) — takım 0'a sürekli temas (≤1,5 m)
    T = 100
    sat = []
    for k in range(T):
        sat.append(_satir(k, 1, 0, "kaleci", 8.0, 34.0))
        sat.append(_satir(k, 2, 1, "kaleci", 97.0, 34.0))
        sat.append(_satir(k, 3, 0, "oyuncu", 30.0, 34.0))
        sat.append(_satir(k, 4, 1, "oyuncu", 70.0, 34.0))
        if k == 20:
            sat.append(_satir(k, 99, -1, "top", 70.2, 34.0))  # 1 karelik sahte temas (80+ m/s sıçrama)
        elif k < 50:
            sat.append(_satir(k, 99, -1, "top", 50.0, 34.0))
        else:
            sat.append(_satir(k, 99, -1, "top", 30.4, 34.0))
    # Not: kare 49→50 geçişinde hız 196 m/s (gerçek topun başka yere sıçraması); 50..99 sürekli 50 kare → korunur
    ham = gsr.ham_mac(pd.DataFrame(sat), T, "sahip", hz=None)
    ham.fps = 10.0
    ham.t = np.arange(T) / 10.0

    # V1–V6 varsayılanı geriye dönük uyumlu: tüm 6 pencere kalır, kare 20 takım 1'i sızdırır
    top_eski = gsr_on.top_hazirla(ham)
    liste_eski = gsr_on.pencere_listesi(ham, top_eski)
    assert liste_eski["baslar"] == [0, 10, 20, 30, 40, 50]
    assert liste_eski["hucum"][0] == 1  # kare 20'deki sahte sıçrama pencere 0'da takım 1 seçtirir
    assert "yon_guven" not in liste_eski and "top_suz_rapor" not in top_eski

    # V7 bayraklarıyla: sahte sıçrama silinir, temassız pencere 0 reddedilir, pencere 50 takım 0 seçer
    top_v7, liste_v7 = vg.parca_pencere_hazirla(
        ham,
        top_ara_maks=10,
        pencere=gsr_on.PENCERE,
        top_suz_etkin=True,
        yon_kilitle=True,
        min_temas_kare=3,
    )
    assert top_v7["top_suz_rapor"]["hiz_atilan"] >= 1
    assert np.isnan(top_v7["xy"][20]).all() or top_v7["kod"][20] == 1  # ham kare 20 gözlenen değil
    assert 0 not in liste_v7["baslar"]
    assert 50 in liste_v7["baslar"]
    assert liste_v7["hucum"][liste_v7["baslar"].index(50)] == 0
    assert liste_v7["takim0_sol"] is True and liste_v7["yon_guven"] > 0.9
    # top_suz ile silinen kare 20 gözlenen olmadığı için yalnız gerçek temas (kare 50..99, takım 0) sayılır
    assert all(h == 0 for h in liste_v7["hucum"])
    # Sadece gözlenen top ile pencere 0'da temas 0 → elenir
    assert liste_v7["elenen_sahipsiz"] == 1

    # sahip_serisi doğrudan top_xy ve doldur=False desteği
    goz_top = np.where((top_v7["kod"] == 0)[:, None], top_v7["xy"], np.nan)
    ham_s = gsr_on.sahip_serisi(ham, top_xy=goz_top, doldur=False)
    assert (ham_s[:50] == -1).all() and (ham_s[50:] == 0).all()

    # Tamamen temassız ama top görünen senaryoda min_temas_kare tüm pencereleri reddeder
    sat_bos = [r for r in sat if r["rol"] != "top"] + [_satir(k, 99, -1, "top", 50.0, 34.0) for k in range(T)]
    ham_bos = gsr.ham_mac(pd.DataFrame(sat_bos), T, "temassiz", hz=None)
    ham_bos.fps = 10.0
    ham_bos.t = np.arange(T) / 10.0
    _, liste_bos = vg.parca_pencere_hazirla(ham_bos, top_suz_etkin=True, yon_kilitle=True, min_temas_kare=3)
    assert liste_bos["baslar"] == [] and liste_bos["elenen_sahipsiz"] == 6
