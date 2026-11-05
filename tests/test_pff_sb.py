"""PFF–StatsBomb 360 karşılaştırması: sentetik iz ile kayma geri bulma, yön ve eşleşme testleri."""
import numpy as np

from ghostdef.data import pff_sb
from ghostdef.data.ortak_format import HamMac

FPS = 30.0


def sentetik_iz(sure=60.0, rng=None):
    """22 oyuncu: her biri farklı yön ve hızda dairesel hareket; GK'ler kendi kalesinde (ev solda)."""
    rng = rng or np.random.default_rng(0)
    t = np.arange(0, sure, 1 / FPS)
    merkez = np.c_[rng.uniform(15, 90, 22), rng.uniform(10, 58, 22)]
    merkez[0], merkez[11] = (5.0, 34.0), (100.0, 34.0)
    yaricap, w, faz = rng.uniform(3, 8, 22), rng.uniform(0.3, 0.9, 22) * rng.choice([-1, 1], 22), \
        rng.uniform(0, 2 * np.pi, 22)
    aci = w[None] * t[:, None] + faz[None]
    xy = merkez[None] + np.stack([np.cos(aci), np.sin(aci)], -1) * yaricap[None, :, None]
    xy[:, [0, 11]] = merkez[[0, 11]]                      # kaleciler sabit
    rol = ["GK"] + ["CM"] * 10 + ["GK"] + ["CM"] * 10
    return HamMac(mac_id="s", fps=FPS, t=t, period=np.ones(len(t), dtype=np.int8),
                  xy=xy.astype(np.float32), top=np.zeros((len(t), 3), np.float32),
                  oyunda=np.ones(len(t), bool), sahip=np.zeros(len(t), np.int8),
                  oyuncu_id=[str(i) for i in range(22)], oyuncu_takim=np.repeat([0, 1], 11).astype(np.int8),
                  oyuncu_rol=rol, gorunur=np.ones((len(t), 22), bool))


def sentetik_sb(ham, delta, n_kare=60, gurultu=0.3, rng=None):
    """SB karesi t_sb'de, PFF'nin t_sb + delta anındaki konumlarını (gürültülü, 8+8 oyuncu) içerir."""
    rng = rng or np.random.default_rng(1)
    t_sb = np.sort(rng.uniform(5, ham.t[-1] - 5, n_kare))
    nk, nxy, ntak = [], [], []
    for i, t in enumerate(t_sb):
        j = int(np.argmin(np.abs(ham.t - (t + delta))))
        sec = np.r_[rng.choice(11, 8, replace=False), 11 + rng.choice(11, 8, replace=False)]
        nk += [i] * len(sec)
        nxy.append(ham.xy[j, sec] + rng.normal(0, gurultu, (len(sec), 2)))
        ntak.append(ham.oyuncu_takim[sec])
    return {"t": t_sb, "period": np.ones(n_kare, np.int8), "nokta_kare": np.array(nk),
            "nokta_xy": np.concatenate(nxy).astype(np.float32), "nokta_takim": np.concatenate(ntak)}


def test_kayma_geri_bulunur():
    ham = sentetik_iz()
    iz = pff_sb.PffIz(ham)
    for gercek in (-3.4, 0.0, 2.7):
        k = pff_sb.kayma_bul(sentetik_sb(ham, gercek), iz, 1)
        assert abs(k["delta"] - gercek) <= 0.15, (gercek, k["delta"])
        assert k["medyan"] < 1.0 and k["keskinlik"] > 2


def test_yon_ev_sahibi_saga():
    iz = pff_sb.PffIz(sentetik_iz(sure=10))
    assert iz.yon == {1: True}
    np.testing.assert_array_equal(iz.olay_takimi_saga(np.array([0, 1]), np.array([1, 1])), [True, False])


def test_kare_bul_esik():
    iz = pff_sb.PffIz(sentetik_iz(sure=10))
    j = iz.kare(1, np.array([0.0, 5.01, 50.0]))
    assert j[0] == 0 and abs(iz.ham.t[j[1]] - 5.01) < 1 / FPS and j[2] == -1
    assert (iz.kare(2, np.array([1.0])) == -1).all()       # olmayan dönem


def test_eslestir_macar():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    b = np.array([[10.5, 0.0], [0.2, 0.0], [50.0, 50.0]])
    i, j, d = pff_sb._eslestir(a, b)
    assert dict(zip(i, j)) == {0: 1, 1: 0}
    np.testing.assert_allclose(sorted(d), [0.2, 0.5])
