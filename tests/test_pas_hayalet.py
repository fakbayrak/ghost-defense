"""P3 köprü yardımcıları (sentetik)."""
import numpy as np

from ghostdef.data import pas_hayalet as ph


def test_kare_esle_nedenler():
    # dönem 1: segment 0 = 60 kare (hücum 0), boşluk, segment 1 = 10 kare (hücum 1, kısa)
    t = np.r_[np.arange(60) / 10, 20 + np.arange(10) / 10]
    seg = np.r_[np.zeros(60, int), np.ones(10, int)]
    k, n = ph.kare_esle(np.ones(70), t, seg, np.array([0, 1]), np.ones(5), [1.23, 1.28, 10.0, 3.0, 20.3], [0, 0, 0, 1, 1])
    assert n.tolist() == [0, 0, 1, 2, 3] and k.tolist() == [12, 13, -1, -1, -1]


def test_savunma_degistir_ve_savunmasiz():
    P = 3
    d = {"etiket": np.zeros(P), "oyuncu_xy": np.zeros((P, 22, 2)), "oyuncu_var": np.ones((P, 22), bool),
         "oyuncu_gorunur": np.zeros((P, 22), bool), "oyuncu_kaleci": np.zeros((P, 22), bool)}
    xy, var = np.full((P, 11, 2), 7.0), np.ones((P, 11), bool)
    var[1, 4] = False
    o = ph.savunma_degistir(d, xy, var)
    assert (o["oyuncu_xy"][0, 11:] == 7).all() and np.isnan(o["oyuncu_xy"][1, 15]).all()
    assert (o["oyuncu_xy"][:, :11] == 0).all() and d["oyuncu_xy"][0, 11, 0] == 0          # kopya, hücum dokunulmadı
    assert o["oyuncu_kaleci"][:, 11].all() and not o["oyuncu_kaleci"][:, 12:].any() and not o["oyuncu_var"][1, 15]
    assert not ph.savunmasiz(d)["oyuncu_var"][:, 11:].any()


def test_hizalama_farki_permutasyondan_bagimsiz():
    a = np.random.default_rng(0).uniform(0, 50, (2, 5, 2))
    b = a[:, ::-1] + 0.1
    u, g = ph.hizalama_farki(a, np.ones((2, 5), bool), b, np.ones((2, 5), bool))
    assert np.allclose(u, np.sqrt(0.02)) and g.all()
