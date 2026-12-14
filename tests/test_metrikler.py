"""Metriklerin elle hesaplanmış küçük örneklerle testi."""
import numpy as np
import pytest
import torch

from ghostdef import metrikler as M


def test_ade_fde_sabit_kayma():
    gercek = torch.zeros(2, 4, 3, 2)
    tahmin = gercek + torch.tensor([3.0, 4.0])          # her yerde 5 m hata
    mask = torch.ones(2, 4, 3, dtype=torch.bool)
    assert M.ade(tahmin, gercek, mask).item() == pytest.approx(5.0)
    assert M.fde(tahmin, gercek, mask).item() == pytest.approx(5.0)


def test_fde_yalniz_son_kare():
    gercek = torch.zeros(1, 3, 1, 2)
    tahmin = gercek.clone()
    tahmin[:, -1, :, 0] = 2.0
    mask = torch.ones(1, 3, 1, dtype=torch.bool)
    assert M.fde(tahmin, gercek, mask).item() == pytest.approx(2.0)
    assert M.ade(tahmin, gercek, mask).item() == pytest.approx(2.0 / 3)


def test_maskeli_yuva_etkilemez():
    gercek = torch.zeros(1, 2, 2, 2)
    tahmin = gercek.clone()
    tahmin[:, :, 1] = 1000.0                             # eksik yuva: dev hata
    mask = torch.tensor([[[True, False], [True, False]]])
    for ad, deger in M.hepsi(tahmin, gercek, mask).items():
        assert deger == pytest.approx(0.0), ad


def test_min_ade_ve_min_sade_farki():
    """K=2, N=2: her örnek bir oyuncuyu tam, diğerini 2 m hatalı tutturur.
    minADE oyuncu başına en iyiyi seçer → 0; minSADE tek örnek seçmek zorunda → 1."""
    gercek = torch.zeros(1, 1, 2, 2)
    tahmin = torch.zeros(1, 2, 1, 2, 2)
    tahmin[0, 0, 0, 1, 0] = 2.0   # örnek 0: oyuncu 1 hatalı
    tahmin[0, 1, 0, 0, 0] = 2.0   # örnek 1: oyuncu 0 hatalı
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    assert M.min_ade(tahmin, gercek, mask).item() == pytest.approx(0.0)
    assert M.min_sade(tahmin, gercek, mask).item() == pytest.approx(1.0)
    assert M.ade(tahmin, gercek, mask).item() == pytest.approx(1.0)
    assert M.min_sfde(tahmin, gercek, mask).item() == pytest.approx(1.0)


def test_ort_ade_ve_apd():
    """İki örnek ±1 m: ortalama tam isabet (ortADE 0), beklenen hata 1, çiftler arası uzaklık 2."""
    gercek = torch.zeros(1, 1, 2, 2)
    tahmin = torch.zeros(1, 2, 1, 2, 2)
    tahmin[0, 0, ..., 0], tahmin[0, 1, ..., 0] = 1.0, -1.0
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    s = M.hepsi(tahmin, gercek, mask)
    assert s["ortADE"] == pytest.approx(0.0) and s["ADE"] == pytest.approx(1.0) and s["APD"] == pytest.approx(2.0)


def test_k1_icin_min_metrikler_ade_ile_ayni():
    torch.manual_seed(0)
    gercek = torch.randn(4, 5, 11, 2)
    tahmin = gercek + torch.randn(4, 5, 11, 2)
    mask = torch.ones(4, 5, 11, dtype=torch.bool)
    s = M.hepsi(tahmin, gercek, mask)
    assert s["minADE"] == pytest.approx(s["ADE"], rel=1e-5)
    assert s["minSADE"] == pytest.approx(s["ADE"], rel=1e-5)
    assert s["minFDE"] == pytest.approx(s["FDE"], rel=1e-5)
    assert s["ortADE"] == pytest.approx(s["ADE"], rel=1e-5) and s["APD"] == 0.0


# --- ikili olasılık metrikleri ---

def _rastgele_pas(n=500, seed=0):
    rng = np.random.default_rng(seed)
    p = np.round(rng.uniform(0, 1, n), 1)           # yuvarlama → çok sayıda eşit tahmin
    y = (rng.uniform(size=n) < p).astype(int)
    return p, y


def test_pas_metrikleri_sklearn_ile_ayni():
    from sklearn import metrics as sk
    p, y = _rastgele_pas()
    assert M.log_loss(p, y) == pytest.approx(sk.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), abs=1e-9)
    assert M.brier(p, y) == pytest.approx(sk.brier_score_loss(y, p))
    assert M.roc_auc(p, y) == pytest.approx(sk.roc_auc_score(y, p))


def test_ece_elle_hesaplanmis():
    # 2 kutu: [0,.5) → p .2,.2 ; y 0,1 (|.2-.5|=.3) ; [.5,1] → p .8,.8 ; y 1,1 (|.8-1|=.2) → (2*.3+2*.2)/4 = .25
    assert M.ece([0.2, 0.2, 0.8, 0.8], [0, 1, 1, 1], kutu=2) == pytest.approx(0.25)


def test_ece_mukemmel_kalibrasyonda_sifira_yakin():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert M.ece(p, y) < 0.01
    assert set(M.pas_hepsi(p, y)) == {"log_loss", "brier", "roc_auc", "ece"}


def test_mac_bootstrap_kapsar_ve_tekrarlanir():
    p, y = _rastgele_pas(900)
    mac = np.repeat(np.arange(9), 100)
    alt, ust = M.mac_bootstrap(p, y, mac, M.brier, n=200)
    assert alt <= M.brier(p, y) <= ust
    assert (alt, ust) == M.mac_bootstrap(p, y, mac, M.brier, n=200)
