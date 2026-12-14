"""Ortak üretim (savunma + top dışı hücum) testleri (CPU, sentetik veri)."""
import pytest
import torch

from ghostdef.data.ortak_format import TOP
from ghostdef.egitim import EgitimAyari, egit, kayip
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer, uret_ornekle
from test_lstm import L, sentetik_yigin
from test_transformer import KUCUK


def yigin(B=8, tohum=0):
    y = sentetik_yigin(B=B, tohum=tohum)
    g = torch.Generator().manual_seed(tohum)
    y["top_sahibi"] = torch.rand(B, 11, generator=g) < 0.2
    return y


def model(sinif, **k):
    torch.manual_seed(0)
    if sinif is HayaletTransformer:
        m = sinif("A", **{**KUCUK, "bicim": "puruzsuz", "ortak": True, **k})
    else:
        m = sinif("A", **{**KUCUK, "K": 3, "S": 3, "T": 20, "ortak": True, **k})
    torch.nn.init.normal_(m.cikis.weight, std=0.1)
    return m


SINIFLAR = [HayaletTransformer, HayaletDifuzyon]


def test_ornekleyici_oranlar_sahip_ve_tohum():
    ts = torch.rand(20000, 11) < 0.2
    torch.manual_seed(1)
    u = uret_ornekle(ts)
    torch.manual_seed(1)
    assert torch.equal(u, uret_ornekle(ts))
    assert not (u[:, :11] & ts).any()                      # topa sahip hiç üretilmez
    sav, huc = u[:, 11:].all(1), u[:, :11].any(1)
    assert u[:, 11:].all(1).float().mean() == pytest.approx(0.8, abs=0.02)      # savunma üretilmeyen tür %20
    assert (~sav & huc).float().mean() == pytest.approx(0.2, abs=0.02)          # yalnız hücum %20 (tamamı)


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_egitim_cikis_kayip_ve_yigina_maske(sinif):
    m, y = model(sinif).train(), yigin()
    out = m(y)
    assert out.shape == (8, 1, L, 22, 2) and y["uret"].shape == (8, 22)
    k = kayip(out, y)
    k.backward()
    assert torch.isfinite(k)


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_yalniz_savunma_eski_sekil_ve_kayip_yolu(sinif):
    m, y = model(sinif).eval(), yigin()
    torch.manual_seed(2)
    eski = m(y)
    assert eski.shape[2:] == (L, 11, 2)
    y2 = dict(y, uret=torch.cat([torch.zeros(8, 11, dtype=torch.bool), torch.ones(8, 11, dtype=torch.bool)], 1))
    torch.manual_seed(2)
    tam = m(y2)
    assert tam.shape[2:] == (L, 22, 2) and torch.equal(tam[:, :, :, 11:], eski)
    assert torch.equal(tam[:, :, :, :11], y["hucum"][:, None].expand_as(tam[:, :, :, :11]))   # verilenler aynen
    assert kayip(tam, y2).item() == pytest.approx(kayip(eski, y).item(), rel=1e-5)


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_uretilenin_gercek_konumu_sizmaz_verilen_etkiler(sinif):
    m, y = model(sinif).eval(), yigin()
    uret = torch.zeros(8, 22, dtype=torch.bool)
    uret[:, 11:] = True
    uret[:, :11] = ~y["top_sahibi"]
    y["uret"] = uret
    y2 = {k: v.clone() for k, v in y.items()}
    y2["hucum"] = torch.where(uret[:, None, :11, None], y["hucum"] + 30, y["hucum"])   # üretilen hücumcunun gerçeği
    y2["hedef"] = y["hedef"] + 50                                                      # üretilen savunmanın gerçeği
    y2["mask"] = y["mask"].clone()
    y2["mask"][:, :, :22] = torch.where(uret[:, None], torch.zeros_like(y["mask"][:, :, :22]), y["mask"][:, :, :22])
    torch.manual_seed(3)
    a = m(y)
    torch.manual_seed(3)
    b = m(y2)
    g = uret[:, None, None, :, None].expand_as(a)
    assert torch.equal(a[g], b[g])                          # üretilen çıktı değişmedi
    y3 = dict(y, hucum=torch.where(y["top_sahibi"][:, None, :, None], y["hucum"] + 5, y["hucum"]))
    torch.manual_seed(3)
    assert not torch.equal(a[g], m(y3)[g])                  # topa sahip (verilen) çıktıyı etkiler


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_tohumla_tekrar_ve_egit(sinif):
    m, y = model(sinif, dropout=0.0).eval(), yigin()
    torch.manual_seed(4)
    a = m(y)
    torch.manual_seed(4)
    assert torch.equal(a, m(y))
    ayar = EgitimAyari(lr=1e-2, batch=16, epoch=2, sabir=2, isinma=1, metrik_bas=20)
    m2, gunluk, _ = egit(model(sinif, dropout=0.0), yigin(32, 1), yigin(8, 2), ayar)
    assert len(gunluk) == 2 and gunluk[0]["dogrulama_ADE"] > 0


def test_eski_model_ayarinda_ortak_yok():
    assert "ortak" not in HayaletTransformer("A", **KUCUK).ayar
    assert "ortak" not in HayaletDifuzyon("A", **KUCUK).ayar
    assert HayaletTransformer("A", **KUCUK, ortak=True).ayar["ortak"]
    with pytest.raises(ValueError):
        HayaletTransformer("B", **KUCUK, ortak=True)


def test_adim_reddedilir():
    with pytest.raises(ValueError):
        HayaletTransformer("A", **KUCUK, ortak=True, bicim="adim")


def test_difuzyon_v_tahmini_ddim_ve_verilen_ajan_sabit():
    """tahmin='v' + DDIM: her adımda verilen ajanın jetonu gerçek yörünge, üretilenin jetonu gürültülü (adımlar arası değişir)."""
    from ghostdef.modeller.transformer import jeton_ozellikleri
    m, y = model(HayaletDifuzyon, tahmin="v", S=4).eval(), yigin()
    uret = torch.zeros(8, 22, dtype=torch.bool)
    uret[:, 11:] = True
    uret[:, :11] = ~y["top_sahibi"]
    y["uret"] = uret
    kayit, kodla = [], m.kodla

    def izle(yig, ek=None, oz=None, uret=None):
        kayit.append(oz.clone())
        return kodla(yig, ek, oz, uret)
    m.kodla = izle
    out = m(y)
    assert out.shape == (8, 3, L, 22, 2) and torch.isfinite(out).all()
    ref = jeton_ozellikleri(y, "A", uret)
    verilen = ~uret[:, None, :, None].expand(8, L, 22, 1)
    assert len(kayit) == 3 * 4   # K örnek × S adım
    for oz in kayit:
        assert torch.equal(oz[:, :, :22][verilen.expand(-1, -1, -1, 6)], ref[:, :, :22][verilen.expand(-1, -1, -1, 6)])
    uretilen = uret[:, None, :, None].expand(8, L, 22, 2)
    assert not torch.equal(kayit[0][:, :, :22, :2][uretilen], kayit[1][:, :, :22, :2][uretilen])   # gürültü adım/örnek başına değişir
    assert (kayit[0][:, :, :22, 5][uret[:, None].expand(8, L, 22)] == 1).all()   # "üretilen" biti


def test_eksik_hucumcu_kayba_girmez():
    y = yigin()
    y["uret"] = torch.ones(8, 22, dtype=torch.bool)
    y["mask"] = y["mask"].clone()
    y["mask"][:, 10:20, 3] = False                       # hücumcu 3, kareler 10–19 eksik
    tahmin = torch.randn(8, 1, L, 22, 2) * 5 + 50
    k1 = kayip(tahmin, y)
    y2 = dict(y, hucum=y["hucum"].clone())
    y2["hucum"][:, 10:20, 3] = 1e4                       # eksik konumun değeri sonucu etkilemez
    assert torch.equal(k1, kayip(tahmin, y2))
    y3 = dict(y, mask=torch.ones_like(y["mask"]))
    assert not torch.equal(k1, kayip(tahmin, y3))        # maske gerçekten kaybı değiştiriyor


def test_top_sahibi_nan_top_ve_maskeli_yuva():
    from ghostdef.data.pencere import top_sahibi_hesapla
    hucum = torch.zeros(1, 10, 11, 2).numpy()
    hucum[..., 0] = (torch.arange(11) * 10.0).numpy()
    top = torch.zeros(1, 10, 2).numpy()
    mask = torch.ones(1, 10, 23, dtype=torch.bool).numpy()
    top3 = top.copy(); top3[0, 4] = float("nan")          # tek NaN top karesi → K=3'lü koşu kesilir
    assert not top_sahibi_hesapla(hucum, top3, mask, k=6).any()
    assert top_sahibi_hesapla(hucum, top3, mask, k=3)[0, 0]    # 0–3. kareler hâlâ ≥3 ardışık
    hn = hucum.copy(); hn[0, :, 0] = float("nan")          # NaN konumlu hücumcu → kimse sahip değil
    assert not top_sahibi_hesapla(hn, top, mask).any()
    m2 = mask.copy(); m2[0, :, 0] = False                  # maskeli yuva sahip olamaz; yakın başka yuva yok (10 m)
    assert not top_sahibi_hesapla(hucum, top, m2).any()


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_karma_dogrulama_metrigi_sekli_ve_secim(sinif):
    from ghostdef.egitim import degerlendir, ortak_uret
    m, y = model(sinif, dropout=0.0).eval(), yigin()
    u = ortak_uret(y)
    assert u.shape == (8, 22) and not (u[:, :11] & y["top_sahibi"]).any() and u[:, 11:].all()
    y["uret"] = u
    torch.manual_seed(5)
    d = degerlendir(m, y, 20)
    torch.manual_seed(5)
    t = m(y)                                             # [B,K,L,22,2]
    mask = (y["mask"][..., :22] & u[:, None])[:, 20:]
    gercek = torch.cat([y["hucum"], y["hedef"]], 2)[:, 20:]
    beklenen = ((t[:, :, 20:] - gercek[:, None]).norm(dim=-1) * mask[:, None]).sum() / (mask.sum() * t.shape[1])
    assert d["ADE"] == pytest.approx(beklenen.item(), rel=1e-4)
    # egit: doğrulama yığınında `uret` yoksa ortak model için kendiliğinden karma maske; yalnız savunmayla farklı bir ADE
    ayar = EgitimAyari(lr=1e-2, batch=16, epoch=1, sabir=1, isinma=1, metrik_bas=20)
    _, gunluk, _ = egit(model(sinif, dropout=0.0), yigin(32, 1), {k: v for k, v in y.items() if k != "uret"}, ayar)
    assert torch.isfinite(torch.tensor(gunluk[0]["dogrulama_ADE"]))


@pytest.mark.parametrize("sinif", SINIFLAR)
def test_saha_izdusum(sinif):
    from ghostdef.gercekcilik import saha_disi_orani
    y = yigin()
    y["uret"] = torch.cat([~y["top_sahibi"], torch.ones(8, 11, dtype=torch.bool)], 1)

    def calistir(m):
        torch.nn.init.normal_(m.cikis.weight, std=0.5)   # sahadan taşan çıktı
        torch.manual_seed(3)
        return m.eval()(y).float()
    kapali = calistir(model(sinif))
    m = model(sinif, saha_izdusum=True)
    assert m.ayar["saha_izdusum"] and "saha_izdusum" not in model(sinif).ayar   # eski kayıtlar etkilenmez
    acik = calistir(m)
    gercek = torch.cat([y["hucum"], y["hedef"]], 2)[:, None]
    for t in (kapali, acik):   # verilen ajanlar (üretilmeyen top sahipleri) her iki durumda gerçek yörüngesinde
        v = ~y["uret"]
        assert v.any() and torch.equal(t[:, 0].transpose(1, 2)[v], gercek[:, 0].transpose(1, 2)[v])
    mk = y["uret"][:, None].expand(-1, L, -1)
    assert saha_disi_orani(kapali, mk) > 0.01     # sentetik model sahadan taşıyor
    assert saha_disi_orani(acik, mk) < 1e-3
    assert acik.shape == kapali.shape and torch.isfinite(acik).all()


def test_uret_oranlari_varsayilan_eski_ve_ozel():
    ts = torch.rand(20000, 11) < 0.2
    torch.manual_seed(1)
    tur = torch.searchsorted(torch.tensor([0.3, 0.6, 0.8]), torch.rand(20000), right=True)[:, None]   # eski kodun aynısı
    hucum = ~ts & ((tur == 1) | (tur == 2) | ((tur == 3) & (torch.rand(20000, 11) < 0.5)))
    eski = torch.cat([hucum, (tur != 2).expand(20000, 11)], 1)
    torch.manual_seed(1)
    assert torch.equal(uret_ornekle(ts), eski)
    assert "uret_oranlar" not in HayaletTransformer("A", **KUCUK, ortak=True).ayar
    torch.manual_seed(2)
    u = uret_ornekle(ts, (0.5, 0.214, 0.143, 0.143))
    assert (~u[:, :11].any(1)).float().mean() == pytest.approx(0.5, abs=0.02)   # yalnız savunma (hücum üretilmez) %50
    assert u[:, 11:].all(1).float().mean() == pytest.approx(0.857, abs=0.02)    # savunma üretilmeyen yalnız-hücum türü %14,3


def test_ivme_cezasi_varsayilan_kapali_ve_yalniz_uretilene_etki_eder():
    d = model(HayaletDifuzyon)
    assert not d.ivme_ceza and "ivme_ceza" not in d.ayar
    d = model(HayaletDifuzyon, ivme_ceza=2.0, ivme_esik=9.0)
    assert d.ayar["ivme_ceza"] == 2.0 and d.ayar["ivme_esik"] == 9.0
    with pytest.raises(ValueError):
        model(HayaletDifuzyon, ivme_ceza=1.0)   # eşik verilmeden olmaz
    B = 2
    mask = torch.ones(B, L, TOP, dtype=torch.bool)
    uret = torch.zeros(B, TOP, dtype=torch.bool)
    uret[:, 12] = True
    x = torch.zeros(B, L, TOP, 2)
    x[:, ::2, 3, 0] = 5.0       # verilen ajan 3 çok titrek (ivme 5·2/0,01 = 1000 m/s²) → cezaya girmemeli
    assert d.ivme_asimi(x, uret, mask) == 0
    x[:, ::2, 12, 0] = 0.5      # üretilen ajan 12 titrek: ivme 100 m/s²
    ceza = d.ivme_asimi(x, uret, mask)
    assert ceza > 0
    assert d.ivme_asimi(x * 0.05, uret, mask) == 0   # eşik altı (ivme 5 < 9) → 0
    assert d.ivme_asimi(x, uret, mask & False) == 0  # geçerli ajan yok
    d.train()
    y = yigin()
    out = d(y)
    assert d.ek_kayip.ndim == 0 and torch.isfinite(d.ek_kayip) and out.shape[3] == TOP
