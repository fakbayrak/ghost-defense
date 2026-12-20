"""Korner veri hattı (plan 2026-12-17-korner-duran-top): yönlendirme + vuruş karesi bulma (sentetik)."""
import numpy as np

from ghostdef.data import korner


def test_yonlendir_sola_ve_aynalama():
    # sola hücum, top (0, 68) köşesi → 180° dönünce (105, 0): aynalama gerekmez
    xy = np.array([[10.0, 60.0], [np.nan, np.nan]])
    o, top = korner.yonlendir(xy, True, np.array([0.0, 68.0]))
    assert np.allclose(top, [105, 0]) and np.allclose(o[0], [95, 8]) and np.isnan(o[1]).all()
    # sağa hücum, top (105, 68) → y aynalanır (105, 0); oyuncu y de aynalanır
    o, top = korner.yonlendir(np.array([[100.0, 60.0]]), False, np.array([105.0, 68.0]))
    assert np.allclose(top, [105, 0]) and np.allclose(o[0], [100, 8])


def test_vurus_karesi_olu_canli_gecis():
    t = np.arange(0, 20, 0.04)
    oyunda = t > 10.0                                  # 10 s'de top canlı
    top = np.full((len(t), 3), np.nan)
    top[:, :2] = [105.3, 39.7]                         # ölü: donuk
    top[oyunda, :2] = [104.8, 0.5]                     # canlı ilk karede köşede
    f = korner.vurus_karesi(t, top, oyunda, t_olay=8.0, korner=True)   # damga vuruştan 2 s önce
    assert f is not None and abs(t[f] - 10.04) < 0.05
    assert korner.vurus_karesi(t, top, oyunda, t_olay=-30.0, korner=True) is None   # pencere dışı
    top2 = top.copy(); top2[oyunda, :2] = [60.0, 30.0]  # köşede değil → korner değil
    assert korner.vurus_karesi(t, top2, oyunda, 8.0, korner=True) is None
    assert korner.vurus_karesi(t, top2, oyunda, 8.0, korner=False) is not None


def test_ucus_gecis_sureklilik():
    """K4c: vuruş öncesi + vuruş karesi hayalet = korner çıktısı; geçiş sonrası = açık oyun hayaleti; kare sayısı ve süreklilik."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import korner_sahne3d as ks
    kor = np.random.default_rng(0).uniform(0, 50, (11, 2))
    dif = kor[None] + 6.0 + np.cumsum(np.full((51, 11, 2), 0.05), axis=0)     # korner'dan 6 m uzak, yavaş akan açık oyun hayaleti
    g = ks.gecis(kor, dif, n_on=10, n_gec=20)
    assert g.shape == (10 + 51, 11, 2)                                          # 1 s önce + vuruş + 5 s
    assert np.allclose(g[:11], kor[None])                                       # vuruş karesine kadar korner çıktısı
    assert np.allclose(g[10 + 20:], dif[20:])                                   # geçişten sonra d3_v
    hiz = np.linalg.norm(np.diff(g, axis=0), axis=-1) * 10
    assert hiz.max() < 8.5 * 1.5 * 10 / 20 + 1.0                              # smoothstep tepe hızı ≈ 1,5·mesafe/süre (mesafe 6√2 m)
