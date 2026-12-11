"""Pencere, Dataset ve bölme testleri (sentetik npz; ham veri gerektirmez)."""
import numpy as np
import pytest
import torch

from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.pencere import PencereVeriSeti, denormalize, normalize, pencere_indeksleri

SEG_UZUNLUK = [60, 40, 55]  # kare; 40'lık segment 50'lik pencereye sığmaz


def sentetik_npz(klasor, ad, seg_uzunluk=SEG_UZUNLUK, eksik_yuva=None):
    seg = np.concatenate([np.full(n, i) for i, n in enumerate(seg_uzunluk)]).astype(np.int32)
    N = len(seg)
    pos = np.zeros((N, 23, 2), dtype=np.float32)
    pos[..., 0] = np.arange(N)[:, None] * 0.1          # kare indisi geri okunabilsin
    pos[..., 1] = np.arange(23)[None, :]               # yuva indisi
    mask = np.ones((N, 23), dtype=bool)
    if eksik_yuva is not None:
        mask[:, eksik_yuva] = False
        pos[:, eksik_yuva] = 0
    np.savez(klasor / f"{ad}.npz", pos=pos, mask=mask, top_z=np.full(N, 0.5, np.float32),
             rol=np.ones((N, 22), np.int8), segment_id=seg)


def test_pencere_segment_siniri_gecmez():
    seg = np.concatenate([np.full(n, i) for i, n in enumerate(SEG_UZUNLUK)])
    b = pencere_indeksleri(seg, 50, 5)
    np.testing.assert_array_equal(b, [0, 5, 10, 100, 105])
    for s in b:
        assert len(np.unique(seg[s:s + 50])) == 1


def test_dataset_sekiller_ve_kurulumlar(tmp_path):
    sentetik_npz(tmp_path, "M1")
    sentetik_npz(tmp_path, "M2")
    a = PencereVeriSeti(["M1", "M2"], klasor=tmp_path, kurulum="A")
    b = PencereVeriSeti(["M1", "M2"], klasor=tmp_path, kurulum="B", top_z_kullan=False)
    assert len(a) == len(b) == 10
    o = a[0]
    assert o["hucum"].shape == (50, 11, 2) and o["hedef"].shape == (50, 11, 2)
    assert o["top"].shape == (50, 3) and o["mask"].shape == (50, 23) and o["rol"].shape == (22,)
    assert "savunma_gecmis" not in o
    assert torch.allclose(o["top"][:, 2], torch.tensor(0.5))
    # yuva düzeni: hucum 0–10, hedef 11–21, top 22
    assert o["hucum"][0, :, 1].tolist() == list(range(11))
    assert o["hedef"][0, :, 1].tolist() == list(range(11, 22))
    assert torch.allclose(o["top"][:, 1], torch.tensor(22.0))
    ob = b[7]  # ikinci maçın pencereleri ofsetle doğru kareden başlamalı
    assert ob["mac"] == 1 and ob["savunma_gecmis"].shape == (20, 11, 2)
    assert torch.equal(ob["savunma_gecmis"], ob["hedef"][:20])
    assert (ob["top"][:, 2] == 0).all()
    assert ob["hucum"][0, 0, 0].item() == pytest.approx(0.1 * 10)   # M2'de 3. pencere, kare 10


def test_dataset_gecersiz_kurulum(tmp_path):
    sentetik_npz(tmp_path, "M1")
    with pytest.raises(ValueError):
        PencereVeriSeti(["M1"], klasor=tmp_path, kurulum="C")


def test_katlar_mac_sizintisi_yok():
    maclar = [f"M{i}" for i in range(7)]
    katlar = mac_disari_katlar(maclar)
    assert sorted(k["test"][0] for k in katlar) == sorted(maclar)
    for k in katlar:
        e, d, t = set(k["egitim"]), set(k["dogrulama"]), set(k["test"])
        assert not (e & d or e & t or d & t)
        assert e | d | t == set(maclar) and len(e) == 5


def test_normalize_tersinir():
    xy = torch.tensor([[0.0, 0.0], [105.0, 68.0], [52.5, 34.0]])
    assert torch.allclose(normalize(xy)[1], torch.tensor([1.0, 1.0]))
    assert torch.allclose(denormalize(normalize(xy)), xy)
    np.testing.assert_allclose(denormalize(normalize(xy.numpy())), xy.numpy(), rtol=1e-6)


def test_gorunur_yoksa_mask_ve_esik_filtresi(tmp_path):
    sentetik_npz(tmp_path, "M1", eksik_yuva=13)
    a = PencereVeriSeti(["M1"], klasor=tmp_path)
    y = a.yigin()
    assert torch.equal(y["gorunur"], y["mask"])            # IDSSE: gorunur = mask
    # PFF benzeri: ilk segmentte savunmanın yarısı ESTIMATED
    d = dict(np.load(tmp_path / "M1.npz"))
    gor = d["mask"].copy()
    gor[:60, 14:19] = False                                # (yuva 13 zaten eksik)
    np.savez(tmp_path / "M2.npz", gorunur=gor, **d)
    b = PencereVeriSeti(["M2"], klasor=tmp_path)
    oran = b.gorunur_orani()
    np.testing.assert_allclose(oran, [0.5, 0.5, 0.5, 1.0, 1.0])   # 10 veri olan yuvadan 5'i görünür
    assert len(PencereVeriSeti(["M2"], klasor=tmp_path, gorunur_esik=0.7)) == 2
    assert len(PencereVeriSeti(["M2"], klasor=tmp_path, gorunur_esik=0.5)) == 5


def test_tembel_yigin_ayni_batch(tmp_path):
    from ghostdef.egitim import TembelYigin, boyut, dilim
    sentetik_npz(tmp_path, "M1")
    ds = PencereVeriSeti(["M1"], klasor=tmp_path, kurulum="B")
    t, tam = TembelYigin(ds, "cpu"), ds.yigin()
    assert boyut(t) == boyut(tam) == 5
    idx = torch.tensor([4, 0, 2])
    a, b = dilim(t, idx), dilim(tam, idx)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_tembel_yigin_birlesik(tmp_path):
    from ghostdef.egitim import TembelYigin, boyut, dilim
    sentetik_npz(tmp_path, "M1")
    sentetik_npz(tmp_path, "M2", seg_uzunluk=[70])
    d1, d2 = PencereVeriSeti(["M1"], klasor=tmp_path), PencereVeriSeti(["M2"], klasor=tmp_path)
    t = TembelYigin([d1, d2], "cpu")
    assert boyut(t) == len(d1) + len(d2) == 5 + 5
    b = dilim(t, torch.tensor([7, 1]))
    beklenen = {k: torch.cat([d1.yigin([1])[k], d2.yigin([2])[k]]) for k in b}
    assert all(torch.equal(b[k], beklenen[k]) for k in b)


def test_top_sahibi_hesapla():
    from ghostdef.data.pencere import top_sahibi_hesapla
    L = 10
    hucum = np.zeros((2, L, 11, 2)); hucum[..., 0] = np.arange(11) * 10.0   # yuvalar 10 m arayla
    top = np.zeros((2, L, 2)); top[..., 0] = 20.0   # yuva 2'nin üstünde
    mask = np.ones((2, L, 23), dtype=bool)
    top[1, :2, 0] = 40.0   # örnek 1: yuva 4'te yalnız 2 kare, sonra yuva 2 → 4 sahip değil
    s = top_sahibi_hesapla(hucum, top, mask, k=3)
    assert s.shape == (2, 11) and s[0].tolist() == [i == 2 for i in range(11)]
    assert s[1].tolist() == [i == 2 for i in range(11)]
    assert top_sahibi_hesapla(hucum, top, mask, k=2)[1, 4]          # k=2 → 4 de sahip
    assert top_sahibi_hesapla(hucum, top, mask)[1, 4]               # varsayılan K=1
    m2 = mask.copy(); m2[0, :, 2] = False                           # geçersiz hücumcu sahip olamaz (yuva 1/3 de 10 m uzakta)
    assert not top_sahibi_hesapla(hucum, top, m2, k=3)[0].any()
    m3 = mask.copy(); m3[0, :, 22] = False                          # top yok → kimse
    assert not top_sahibi_hesapla(hucum, top, m3)[0].any()


def test_dataset_top_sahibi_alani(tmp_path):
    sentetik_npz(tmp_path, "M1")
    o = PencereVeriSeti(["M1"], klasor=tmp_path)[0]
    assert o["top_sahibi"].shape == (11,) and o["top_sahibi"].dtype == torch.bool
