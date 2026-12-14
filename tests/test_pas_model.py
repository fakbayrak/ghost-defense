import numpy as np
import torch

from ghostdef.modeller import pas as pm

KAT = {"yukseklik": ["G"], "govde": ["R"]}


def _tablo(n=2):
    d = dict(
        pasor_xy=np.tile([[10.0, 30.0]], (n, 1)), hedef_xy=np.tile([[30.0, 30.0]], (n, 1)),
        oyuncu_xy=np.full((n, 22, 2), np.nan), oyuncu_var=np.zeros((n, 22), bool),
        oyuncu_arkadas=np.zeros((n, 22), bool), oyuncu_pasor=np.zeros((n, 22), bool),
        oyuncu_hedef=np.zeros((n, 22), bool), oyuncu_gorunur=np.zeros((n, 22), bool),
        oyuncu_kaleci=np.zeros((n, 22), bool), ortada=np.zeros(n, bool),
        yukseklik=np.array(["G"] * n), govde=np.array(["R"] * n))
    # rakipler: (20,31) çizgiye 1 m; (20,34.5) 4,5 m; (50,30) segment dışı, hedefe 20 m
    for i, xy in enumerate([(20, 31), (20, 34.5), (50, 30)]):
        d["oyuncu_xy"][:, 11 + i] = xy
        d["oyuncu_var"][:, 11 + i] = True
    d["oyuncu_var"][:, 0] = d["oyuncu_arkadas"][:, 0] = d["oyuncu_pasor"][:, 0] = True
    d["oyuncu_xy"][:, 0] = d["pasor_xy"]
    return d


def test_ozellik_koridor_aci_uzaklik():
    X, ad = pm.ozellikler(_tablo(), "sb", KAT)
    f = dict(zip(ad, X[0]))
    assert f["pas_uzaklik"] == 20 and f["aci_cos"] == 1 and f["aci_sin"] == 0
    assert f["koridor_2m"] == 1 and f["koridor_5m"] == 2
    assert abs(f["cizgi_en_yakin_rakip"] - 1.0) < 1e-6
    assert abs(f["hedef_en_yakin_rakip"] - np.hypot(10, 1)) < 1e-5      # (20,31)'e
    assert abs(f["pasor_en_yakin_rakip"] - np.hypot(10, 1)) < 1e-5
    assert f["kadraj_oyuncu_sayisi"] == 4 and f["rakip_yok"] == 0


def test_ozellik_eksik_rakip_ve_hedefsiz():
    d = _tablo()
    d["oyuncu_var"][:, 11:] = False
    X, ad = pm.ozellikler(d, "sb", KAT)
    f = dict(zip(ad, X[0]))
    assert f["rakip_yok"] == 1 and f["pasor_en_yakin_rakip"] == pm.BUYUK and f["koridor_5m"] == 0 and np.isfinite(X).all()
    _, ad_hs = pm.ozellikler(d, "sb", KAT, hedefsiz=True)
    assert not {"hedef_x", "hedef_y", "pas_uzaklik", "koridor_2m"} & set(ad_hs) and "pasor_x" in ad_hs
    # hedefsiz özellikler hedef konumuna duyarsız
    d2 = _tablo()
    d2["hedef_xy"][:] = [70.0, 5.0]
    a, _ = pm.ozellikler(_tablo(), "sb", KAT, hedefsiz=True)
    b, _ = pm.ozellikler(d2, "sb", KAT, hedefsiz=True)
    assert np.allclose(a, b)
    oy1, _, p1 = pm.jetonlar(_tablo(), "sb", KAT, hedefsiz=True)
    oy2, _, p2 = pm.jetonlar(d2, "sb", KAT, hedefsiz=True)
    assert np.allclose(oy1, oy2) and np.allclose(p1, p2)


def test_bolme_mac_bazli_ve_tutarli():
    maclar = [f"{i:05d}" for i in range(64)]
    kat = pm.kat_ata(maclar)
    assert sorted(np.bincount(list(kat.values()))) == [8] * 8 and kat == pm.kat_ata(maclar)
    for k in range(8):
        egitim = {m for m in maclar if kat[m] != k}
        dog = pm.dogrulama_maclari(egitim, k)
        assert len(dog) == 8 and dog <= egitim
    # SB satırları PFF maç kimliğinden aynı katı alır
    sb = {"mac_id": np.array([1, 1, 2]), "pff_mac_id": np.array(["00003", "00003", "00010"])}
    k_sb = [kat[m] for m in pm.pff_mac(sb, "sb")]
    assert k_sb[0] == k_sb[1] == kat["00003"] and k_sb[2] == kat["00010"]


def test_sicaklik_dogrulamada_kotulestirmez():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 4000)
    y = (rng.random(4000) < pm.sigmoid(z / 2)).astype(float)       # modele fazla güvenli: T ≈ 2
    T = pm.sicaklik_bul(z, y)
    ll = lambda t: -np.mean(y * np.log(pm.sigmoid(z / t)) + (1 - y) * np.log(1 - pm.sigmoid(z / t)))
    assert ll(T) <= ll(1.0) and 1.6 < T < 2.4
    assert pm.sicaklik_bul(z / 1.0, (rng.random(4000) < pm.sigmoid(z)).astype(float)) > 0.2


def test_transformer_eksik_yuvalardan_etkilenmez():
    torch.manual_seed(0)
    d = _tablo(4)
    oy, mk, ps = pm.jetonlar(d, "sb", KAT)
    model = pm.PasTransformer(oy.shape[-1], ps.shape[-1])
    a = pm.logit_tahmin(model, (oy, mk, ps)).numpy()
    oy2 = oy.copy()
    oy2[~mk] = np.random.default_rng(1).normal(size=oy2[~mk].shape)      # eksik yuvalara çöp
    b = pm.logit_tahmin(model, (oy2, mk, ps)).numpy()
    assert np.allclose(a, b, atol=1e-5)
    mk2 = mk.copy()
    mk2[:, 12] = False                                                    # dolu bir yuvayı maskele → çıktı değişir
    assert not np.allclose(a, pm.logit_tahmin(model, (oy, mk2, ps)).numpy(), atol=1e-5)


def test_tohum_yollari_ayri_ve_egitim_tekrarlanabilir():
    import importlib.util
    from pathlib import Path
    yol = Path(__file__).resolve().parents[1] / "scripts" / "pas_egit.py"
    sp = importlib.util.spec_from_file_location("pas_egit", yol)
    pe = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(pe)
    assert pe.ara_yol(3).name == "kat3.pkl" and pe.ara_yol(3).parent.name == "ara"
    assert pe.ara_yol(3, 2).parent.name == "t2" and pe.ara_yol(3, 2) != pe.ara_yol(3)
    assert pe.oof_yol("pff").parent.name == "pas" and pe.oof_yol("pff", 2).parent.name == "t2"
    d = _tablo(64)
    d["oyuncu_xy"] = d["oyuncu_xy"] + np.random.default_rng(0).normal(size=d["oyuncu_xy"].shape)
    oy, mk, ps = pm.jetonlar(d, "sb", KAT)
    y = (np.arange(64) % 2).astype(np.float32)
    g = lambda m: (oy[m], mk[m], ps[m])
    sl = np.arange(64) < 48

    def egit(t):
        m = pm.transformer_egit((*g(sl), y[sl]), (*g(~sl), y[~sl]), torch.device("cpu"), t, batch=16, en_cok=3)
        return pm.logit_tahmin(m, g(~sl)).numpy()
    assert np.allclose(egit(1), egit(1)) and not np.allclose(egit(1), egit(2))
