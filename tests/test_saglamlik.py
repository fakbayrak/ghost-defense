"""AS3 bozulma testleri (CPU, sentetik veri, sahte kamera kütüphanesi)."""
import numpy as np
import pytest
import torch

from ghostdef.saglamlik import KOSULLAR, KameraKutuphanesi, Kosul, boz, ou
from test_lstm import H, L, sentetik_yigin

K = {k.ad: k for k in KOSULLAR}


@pytest.fixture(scope="module")
def kut(tmp_path_factory):
    """Topun etrafında 20×20 m kare (kapalı poligon), 50 kare."""
    yol = tmp_path_factory.mktemp("kam") / "k.npz"
    top = np.random.default_rng(0).uniform([20, 14], [85, 54], (50, 2))
    kare = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]], float)
    xy = np.concatenate([top[i] + kare for i in range(50)])
    np.savez(yol, poligon_xy=xy, poligon_bas=np.arange(51) * 5, top=top, t_pff=np.zeros(50))
    return KameraKutuphanesi(yol)


def test_ou_duragan_ve_bagintili():
    z = ou(np.random.default_rng(0), (4000, 50), tau=1.0)
    assert abs(z.std() - 1) < 0.03
    a = np.corrcoef(z[:, 10:-1].ravel(), z[:, 11:].ravel())[0, 1]
    assert abs(a - np.exp(-0.1)) < 0.02


def test_temiz_aynen_ve_hedef_top_degismez(kut):
    y = sentetik_yigin(kurulum="B")
    assert boz(y, K["temiz"], kut) is y
    b = boz(y, K["KG"], kut)
    assert torch.equal(b["hedef"], y["hedef"]) and torch.equal(b["top"], y["top"])
    assert not torch.equal(b["hucum"], y["hucum"]) and not torch.equal(b["savunma_gecmis"], y["savunma_gecmis"])


def test_tohumla_tekrarlanir_ve_sablon_sirasindan_bagimsiz(kut):
    y = sentetik_yigin(kurulum="B")
    a = boz(y, K["KG"], kut, tohum=3)
    assert torch.equal(a["hucum"], boz(y, K["KG"], kut, tohum=3)["hucum"])
    p = torch.randperm(11, generator=torch.Generator().manual_seed(1))
    y2 = dict(y, hucum=y["hucum"][:, :, p], hedef=y["hedef"][:, :, p], savunma_gecmis=y["savunma_gecmis"][:, :, p])
    b = boz(y2, K["KG"], kut, tohum=3)
    assert torch.allclose(b["hucum"], a["hucum"][:, :, p]) and torch.allclose(b["savunma_gecmis"],
                                                                             a["savunma_gecmis"][:, :, p])


@pytest.mark.parametrize("kurulum", ["A", "B"])
def test_gizle_yalniz_giris_maskesi(kut, kurulum):
    y = sentetik_yigin(kurulum=kurulum)
    b = boz(y, K["K_gizle"], kut)
    m = b["mask"]
    assert (~m[..., :11]).any()                               # 20 m kare, hücum ±~10 m → bazıları dışarıda
    assert m[..., 22].all()                                   # top
    sav = m[:, H:, 11:22] if kurulum == "B" else m[..., 11:22]
    assert sav.all()                                          # metrik maskesi dokunulmaz
    if kurulum == "B":
        assert (~m[:, :H, 11:22]).any()
    assert (b["hucum"][~m[..., :11]] == 0).all()


def test_kamera_topu_icerir_ve_kayma(kut):
    y = sentetik_yigin()
    y["hucum"] = y["top"][..., None, :2].expand(-1, -1, 11, -1).clone()   # herkes topun üstünde → görünür
    assert boz(y, K["K_gizle"], kut)["mask"].all()
    b = boz(y, Kosul("kayma", kayma=True), kut)
    d = (b["hucum"] - y["hucum"])[..., 1]
    assert torch.allclose(d.abs(), torch.full_like(d, 1.5))


def test_yumusatma_gurultuyu_azaltir_ve_gelecegi_sizdirmaz(kut):
    y = sentetik_yigin(kurulum="B")
    ham, sg = boz(y, K["G1"], kut), boz(y, K["G1_SG"], kut)
    hata = lambda b: (b["savunma_gecmis"] - y["savunma_gecmis"]).diff(dim=1).std()
    assert hata(sg) < 0.5 * hata(ham)          # kare-kare titreşim (hız gürültüsü) belirgin azalır
    y2 = dict(y, hedef=y["hedef"].clone())
    y2["hedef"][:, H:] += 100                  # gelecek savunma değişse de geçmiş girdisi aynı kalmalı
    assert torch.allclose(boz(y2, K["G1_SG"], kut)["savunma_gecmis"], sg["savunma_gecmis"])
