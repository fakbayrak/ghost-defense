"""Difüzyon hayalet modeli testleri (CPU, sentetik veri)."""
import pytest
import torch

from ghostdef import metrikler
from ghostdef.egitim import EgitimAyari, egit, kaydet, tahmin_et, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon, kosinus_abar
from test_lstm import H, L, sentetik_yigin
from test_transformer import KUCUK


def model(kurulum="A", **k):
    torch.manual_seed(0)
    m = HayaletDifuzyon(kurulum, **{**KUCUK, "K": 3, "S": 4, "T": 20, **k})
    torch.nn.init.normal_(m.cikis.weight, std=0.1)
    return m


@pytest.mark.parametrize("kurulum", ["A", "B"])
@pytest.mark.parametrize("tahmin", ["x0", "v"])
def test_cikis_sekli_egitim_ve_cikarim(kurulum, tahmin):
    m, y = model(kurulum, tahmin=tahmin), sentetik_yigin(kurulum=kurulum)
    assert m.train()(y).shape == (8, 1, L, 11, 2)
    out = m.eval()(y)
    assert out.shape == (8, 3, L, 11, 2) and torch.isfinite(out).all()
    if kurulum == "B":   # gözlenen geçmiş her örnekte aynen
        assert torch.equal(out[:, 2, :H], y["savunma_gecmis"])


def test_katsayi_gidis_donus():
    """Tabanda temsil edilen yörünge katsayıya gidip aynen döner (B⁺ B = I)."""
    m = model()
    Bm, Bp = m.taban_matrisleri(L, torch.device("cpu"))
    c = torch.randn(2, Bm.shape[1], 11, 2)
    x = torch.einsum("nk,bkac->bnac", Bm, c)
    assert torch.allclose(torch.einsum("kn,bnac->bkac", Bp, x), c, atol=1e-4)


def test_cizelge_azalan():
    a = kosinus_abar(100)
    assert (a[1:] < a[:-1]).all() and a[0] > 0.99 and a[-1] < 1e-3


def test_a_gercek_savunmayi_gormez():
    m, y = model().eval(), sentetik_yigin()
    y2 = dict(y, hedef=y["hedef"] + 50, mask=y["mask"].clone())
    y2["mask"][:, :, 11:22] = False   # savunma maskesi de girmemeli
    torch.manual_seed(0)
    a = m(y)
    torch.manual_seed(0)
    assert torch.equal(a, m(y2))


def test_ornekler_farkli_ve_tohumla_tekrarlanir():
    m, y = model().eval(), sentetik_yigin()
    torch.manual_seed(1)
    a = m(y)
    torch.manual_seed(1)
    assert torch.equal(a, m(y))
    assert metrikler.apd(a, y["hedef"], y["mask"][..., 11:22]) > 0


def test_egitim_ve_kayit(tmp_path):
    egitim, dog = sentetik_yigin(B=32, tohum=1), sentetik_yigin(B=8, tohum=2)
    m = model(dropout=0.0)
    ayar = EgitimAyari(lr=1e-2, batch=16, epoch=3, sabir=3, isinma=1, metrik_bas=H, secim_metrik="minSADE",
                       secim_K=2, secim_S=2)
    m, gunluk, _ = egit(m, egitim, dog, ayar)
    assert {"dogrulama_minSADE", "dogrulama_ortADE"} <= set(gunluk[0])
    assert (m.K, m.S) == (3, 4)   # epoch doğrulaması K=2, S=2 ile, sonra eski değerler geri
    kaydet(tmp_path / "m.pt", m, ayar)
    m2, _ = yukle(tmp_path / "m.pt", HayaletDifuzyon)
    torch.manual_seed(3)
    a = tahmin_et(m, dog)
    torch.manual_seed(3)
    assert torch.allclose(a, tahmin_et(m2, dog))


def test_ortak_gurultu_pencere_dongusuyle_ayni():
    """ortak_gurultu: yığın, pencere başına tohumlu batch=1 döngüsüyle aynı sonucu verir (hayalet_uret hızlandırması)."""
    m, y = model().eval(), sentetik_yigin()
    dongu = []
    for w in range(4):
        torch.manual_seed(0)
        dongu.append(m({a: v[w:w + 1] for a, v in y.items()}))
    m.ortak_gurultu = True
    torch.manual_seed(0)
    yigin = m({a: v[:4] for a, v in y.items()})
    assert torch.allclose(torch.cat(dongu), yigin, atol=1e-5)
