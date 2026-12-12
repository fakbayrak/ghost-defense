"""Hayalet Transformer testleri (CPU, sentetik veri)."""
import pytest
import torch

from ghostdef.baseline.basit import SabitHiz
from ghostdef.egitim import EgitimAyari, egit, isinmali_kosinus, kayip, kaydet, tahmin_et, yukle
from ghostdef.modeller.transformer import HayaletTransformer
from test_lstm import H, L, sentetik_yigin

KUCUK = dict(d=32, baslik=4, blok=2, ff=64)


def model(kurulum="A", **k):
    torch.manual_seed(0)
    m = HayaletTransformer(kurulum, **{**KUCUK, **k}).eval()
    torch.nn.init.normal_(m.cikis.weight, std=0.1)   # sıfır başlatmayı boz ki çıktı girdiye bağlı olsun
    return m


@pytest.mark.parametrize("kurulum", ["A", "B"])
def test_cikis_sekli(kurulum):
    out = HayaletTransformer(kurulum, **KUCUK)(sentetik_yigin(kurulum=kurulum))
    assert out.shape == (8, 1, L, 11, 2)
    assert torch.isfinite(out).all()


def test_parametre_sayisi_varsayilan():
    n = sum(p.numel() for p in HayaletTransformer("A").parameters())
    assert 0.8e6 < n < 1.3e6


def test_a_savunmayi_gormez():
    m = model()
    y = sentetik_yigin()
    y2 = dict(y, hedef=y["hedef"] + 50, mask=y["mask"].clone())
    y2["mask"][:, :, 11:22] = False
    assert torch.equal(m(y), m(y2))


def test_b_gelecegi_gormez_ve_gecmisi_kullanir():
    m = model("B")
    y = sentetik_yigin(kurulum="B")
    y_gelecek = dict(y, hedef=y["hedef"].clone(), mask=y["mask"].clone())
    y_gelecek["hedef"][:, H:] += 50
    y_gelecek["mask"][:, H:, 11:22] = False           # gelecek savunma maskesi de girdi değil
    assert torch.equal(m(y), m(y_gelecek))
    y_gecmis = dict(y, savunma_gecmis=y["savunma_gecmis"] + 1.0)
    assert not torch.allclose(m(y), m(y_gecmis))
    assert torch.equal(m(y)[:, 0, :H], y["savunma_gecmis"])


def test_b_baslangicta_sabit_hiz():
    y = sentetik_yigin(kurulum="B")
    out = HayaletTransformer("B", **KUCUK)(y)          # sıfır başlatma → düzeltme 0
    assert torch.allclose(out, SabitHiz().tahmin(y), atol=1e-5)


def test_maskeli_oyuncu_etkisiz():
    m = model()
    y = sentetik_yigin()
    y["mask"][:, 10:30, 4] = False                    # hücum 4 bu karelerde yok
    y["mask"][:, 5:8, 22] = False                      # top birkaç karede yok
    y2 = dict(y, hucum=y["hucum"].clone(), top=y["top"].clone())
    y2["hucum"][:, 10:30, 4] += 30
    y2["top"][:, 5:8] += 10
    assert torch.allclose(m(y), m(y2), atol=1e-5)
    y3 = dict(y, hucum=y["hucum"].clone())
    y3["hucum"][:, 40, 4] += 30                        # görünen karede değişiklik → etkiler
    assert not torch.allclose(m(y), m(y3))


@pytest.mark.parametrize("etkilesim", [True, False])
def test_savunmalar_arasi_etkilesim(etkilesim):
    m = model("B", savunma_etkilesim=etkilesim)
    y = sentetik_yigin(kurulum="B")
    y2 = dict(y, savunma_gecmis=y["savunma_gecmis"].clone())
    y2["savunma_gecmis"][:, :, 3] += 5.0               # yalnız yuva 3'ün geçmişi değişir
    diger = [i for i in range(11) if i != 3]
    a, b = m(y)[:, :, H:, diger], m(y2)[:, :, H:, diger]
    # Sabit hız tabanı yuva başına; diğer yuvalar yalnız etkileşim yoluyla değişebilir.
    if etkilesim:
        assert not torch.allclose(a, b)
    else:
        assert torch.allclose(a, b, atol=1e-6)


def test_gorunur_kanali_kullanilir():
    m = model()
    y = sentetik_yigin()
    y2 = dict(y, gorunur=y["mask"].clone())
    y2["gorunur"][:, :, :11] = False
    assert torch.equal(m(y), m(dict(y, gorunur=y["mask"])))   # gorunur yok = mask
    assert not torch.allclose(m(y), m(y2))


def test_isinmali_kosinus():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    s = isinmali_kosinus(opt, isinma_epoch=2, epoch=10, adim_epoch=5)
    lr = []
    for _ in range(50):
        lr.append(opt.param_groups[0]["lr"])
        opt.step()
        s.step()
    assert lr[0] == pytest.approx(0.1) and lr[9] == pytest.approx(1.0)
    assert lr[10] == pytest.approx(1.0) and lr[-1] < 0.01
    assert all(a >= b for a, b in zip(lr[9:], lr[10:]))


def test_egitim_kaybi_duser_ve_kayit_yuklenir(tmp_path):
    torch.manual_seed(0)
    egitim, dog = sentetik_yigin(B=64, tohum=1), sentetik_yigin(B=16, tohum=2)
    m = HayaletTransformer("A", **KUCUK, dropout=0.0)
    ayar = EgitimAyari(lr=1e-2, batch=16, epoch=30, sabir=30, isinma=2, kayip_bas=0, metrik_bas=H)
    bas = kayip(tahmin_et(m, dog), dog).item()
    m, gunluk, _ = egit(m, egitim, dog, ayar)
    assert min(g["dogrulama_ADE"] for g in gunluk) < 0.5 * bas
    kaydet(tmp_path / "m.pt", m, ayar)
    m2, _ = yukle(tmp_path / "m.pt", HayaletTransformer)
    assert torch.allclose(tahmin_et(m, dog), tahmin_et(m2, dog))


def test_dondur_donuk_parametreler_degismez():
    from ghostdef.modeller.transformer import dondur
    m = model().train()
    adlar = dondur(m, blok=1)
    assert any(a.startswith("zaman.0") for a in adlar) and not any(a.startswith("zaman.1") for a in adlar)
    once = {n: p.detach().clone() for n, p in m.named_parameters()}
    y = sentetik_yigin()
    ayar = EgitimAyari(lr=1e-2, batch=4, epoch=2, sabir=5)
    egit(m, y, y, ayar)
    for n, p in m.named_parameters():
        if n in adlar:
            assert torch.equal(p, once[n]), n
    assert not torch.equal(m.cikis.weight, once["cikis.weight"])


# ---- çıkış biçimleri (plan 2026-12-01-titreme-cikis-bicimi.md)
@pytest.mark.parametrize("bicim", ["adim", "puruzsuz"])
def test_bicim_cikis_sekli_ve_kayit(bicim, tmp_path):
    m = HayaletTransformer("A", bicim=bicim, **KUCUK)
    out = m(sentetik_yigin(kurulum="A"))
    assert out.shape == (8, 1, L, 11, 2) and torch.isfinite(out).all()
    kaydet(tmp_path / "m.pt", m, EgitimAyari(), {})
    m2, _ = yukle(tmp_path / "m.pt", HayaletTransformer)
    assert m2.bicim == bicim
    with pytest.raises(ValueError):
        HayaletTransformer("B", bicim=bicim, **KUCUK)


def test_adim_baslangicta_sabit_konum():
    out = HayaletTransformer("A", bicim="adim", **KUCUK)(sentetik_yigin(kurulum="A"))
    assert torch.allclose(out, out[:, :, :1].expand_as(out))   # sıfır adım başlığı → ivme 0


def test_spline_izdusum_dogrusal_yolu_korur_gurultuyu_bastirir():
    from ghostdef.modeller.transformer import spline_izdusum
    P = spline_izdusum(50)
    yol = torch.linspace(0, 14.7, 50)                # 3 m/s sabit hız
    assert torch.allclose(P @ yol, yol, atol=1e-3)
    egri = 0.5 * 2.0 * (torch.arange(50) * 0.1) ** 2      # 2 m/s² sabit ivme
    assert torch.allclose(P @ egri, egri, atol=1e-3)
    assert torch.allclose(P @ P, P, atol=1e-4)            # izdüşüm
    gurultu = torch.randn(50, generator=torch.Generator().manual_seed(0)) * 0.3
    ivme = lambda v: (v[2:] - 2 * v[1:-1] + v[:-2]).abs().mean() / 0.01
    assert ivme(P @ gurultu) < 0.1 * ivme(gurultu)


def test_en_az_epoch_erken_durmayi_geciktirir():
    # lr=0: doğrulama hiç iyileşmez → sabır dolunca durur; en_az_epoch'a kadar durmaz
    def kos(en_az):
        ayar = EgitimAyari(lr=0.0, batch=8, epoch=10, sabir=1, en_az_epoch=en_az, metrik_bas=0)
        return len(egit(model(dropout=0.0), sentetik_yigin(), sentetik_yigin(), ayar)[1])
    assert kos(0) == 2
    assert kos(6) == 6
