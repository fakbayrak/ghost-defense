"""CVAE hayalet modeli testleri (CPU, sentetik veri)."""
import pytest
import torch

from ghostdef import metrikler
from ghostdef.egitim import EgitimAyari, egit, kaydet, tahmin_et, yukle
from ghostdef.modeller.cvae import HayaletCVAE, kl_gauss
from test_lstm import H, L, sentetik_yigin
from test_transformer import KUCUK


def model(kurulum="A", **k):
    torch.manual_seed(0)
    m = HayaletCVAE(kurulum, **{**KUCUK, "z": 8, "K": 5, **k})
    torch.nn.init.normal_(m.cikis.weight, std=0.1)
    torch.nn.init.normal_(m.z_gomme.weight, std=1.0)   # z çıktıyı etkilesin
    return m


@pytest.mark.parametrize("kurulum", ["A", "B"])
def test_cikis_sekli_egitim_ve_cikarim(kurulum):
    m, y = model(kurulum), sentetik_yigin(kurulum=kurulum)
    assert m.train()(y).shape == (8, 1, L, 11, 2) and torch.isfinite(m.ek_kayip)
    out = m.eval()(y)
    assert out.shape == (8, 5, L, 11, 2) and torch.isfinite(out).all()
    if kurulum == "B":   # gözlenen geçmiş her örnekte aynen
        assert torch.equal(out[:, 3, :H], y["savunma_gecmis"])


def test_kl_ayni_gauss_sifir_farkli_pozitif():
    mu, lv = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.allclose(kl_gauss(mu, lv, mu, lv), torch.zeros(4), atol=1e-6)
    assert (kl_gauss(mu, lv, mu + 1, lv) > 0).all()


def test_ornekler_farkli_ve_tohumla_tekrarlanir():
    m, y = model().eval(), sentetik_yigin()
    torch.manual_seed(1)
    a = m(y)
    torch.manual_seed(1)
    assert torch.equal(a, m(y))
    assert metrikler.apd(a, y["hedef"], y["mask"][..., 11:22]) > 0


def test_a_oncul_savunmayi_gormez():
    m, y = model().eval(), sentetik_yigin()
    y2 = dict(y, hedef=y["hedef"] + 50)
    torch.manual_seed(0)
    a = m(y)
    torch.manual_seed(0)
    assert torch.equal(a, m(y2))   # çıkarım (öncül) gerçek savunmayı görmez


def test_kl_esigi_ve_isinma():
    m, y = model(beta=1.0, kl_esik=1e6, kl_isinma=4), sentetik_yigin()
    m.epoch_basi(0)
    m.train()(y)
    assert m.ek_kayip.item() == pytest.approx(1e6 / 4)   # taban × ısınma çarpanı 1/4


def test_egitim_ve_kayit(tmp_path):
    torch.manual_seed(0)
    egitim, dog = sentetik_yigin(B=32, tohum=1), sentetik_yigin(B=8, tohum=2)
    m = model(dropout=0.0)
    ayar = EgitimAyari(lr=1e-2, batch=16, epoch=3, sabir=3, isinma=1, metrik_bas=H, secim_metrik="minSADE",
                       secim_K=2)
    m, gunluk, _ = egit(m, egitim, dog, ayar)
    assert {"dogrulama_minSADE", "dogrulama_ortADE", "kl"} <= set(gunluk[0])
    assert m.K == 5   # epoch doğrulaması K=2 ile, sonra eski K geri
    kaydet(tmp_path / "m.pt", m, ayar)
    m2, _ = yukle(tmp_path / "m.pt", HayaletCVAE)
    torch.manual_seed(3)
    a = tahmin_et(m, dog)
    torch.manual_seed(3)
    assert torch.allclose(a, tahmin_et(m2, dog))
