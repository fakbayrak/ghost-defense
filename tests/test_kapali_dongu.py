"""Kademe 2 kapalı döngü: HayaletDifuzyon `bilinen=` (zamansal doldurma) ve scripts/kapali_dongu.py (plan 2026-12-17-kademe2-kapali-dongu.md)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ghostdef.egitim import ortak_uret
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from test_lstm import L, sentetik_yigin
from test_transformer import KUCUK

_sc = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_sc))
_spec = importlib.util.spec_from_file_location("kapali_dongu", _sc / "kapali_dongu.py")
kd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kd)


def model(ortak=False, **k):
    torch.manual_seed(0)
    m = HayaletDifuzyon("A", **{**KUCUK, "K": 2, "S": 3, "T": 20, "ortak": ortak, **k})
    torch.nn.init.normal_(m.cikis.weight, std=0.1)
    return m.eval()


def yigin(ortak):
    y = sentetik_yigin()
    if ortak:
        y["top_sahibi"] = torch.zeros(8, 11, dtype=torch.bool)
        y["uret"] = ortak_uret(y)
    return y


@pytest.mark.parametrize("ortak", [False, True])
def test_bilinen_yok_ayni_cikti_ve_bos_maske_yaklasik(ortak):
    m, y = model(ortak), yigin(ortak)
    na = 22 if ortak else 11
    torch.manual_seed(1)
    a = m(y)
    torch.manual_seed(1)
    assert torch.equal(a, m(y, bilinen=None))
    torch.manual_seed(1)
    b = m(y, bilinen=(torch.zeros(8, L, na, 2), torch.zeros(8, L, dtype=torch.bool)))   # hiçbir kare bilinmiyor
    assert torch.allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("ortak", [False, True])
@pytest.mark.parametrize("saha", [False, True])
def test_bilinen_kareler_korunur_ve_tohumla_tekrar(ortak, saha):
    m, y = model(ortak, saha_izdusum=saha), yigin(ortak)
    na = 22 if ortak else 11
    konum = torch.rand(8, L, na, 2) * torch.tensor([105.0, 68.0])
    maske = torch.zeros(8, L, dtype=torch.bool)
    maske[:, :20] = True
    torch.manual_seed(2)
    a = m(y, bilinen=(konum, maske))
    torch.manual_seed(2)
    assert torch.equal(a, m(y, bilinen=(konum, maske)))
    u = y["uret"][:, None, None, :, None].expand(-1, a.shape[1], 20, -1, 2) if ortak else True
    hedef = konum[:, None, :20].expand(-1, a.shape[1], -1, -1, -1)
    if ortak:
        assert torch.equal(torch.where(u, a[:, :, :20], 0.0), torch.where(u, hedef, 0.0))
    else:
        assert torch.equal(a[:, :, :20], hedef)
    assert torch.isfinite(a).all()
    assert a.shape[3] == na


def test_bilinen_gecersiz_kullanim():
    m, y = model(), yigin(False)
    with pytest.raises(ValueError):
        m(y, bilinen=(torch.zeros(8, L, 22, 2), torch.zeros(8, L, dtype=torch.bool)))   # ajan sayısı uyuşmuyor
    with pytest.raises(ValueError):
        m.train()(y, bilinen=(torch.zeros(8, L, 11, 2), torch.zeros(8, L, dtype=torch.bool)))


@pytest.mark.parametrize("ortak", [False, True])
def test_kapali_dongu_dikis_ve_bilinen_gecmis(ortak):
    n = 80
    rng = np.random.default_rng(0)
    pos = (rng.random((n, 23, 2)) * [105, 68] + np.cumsum(rng.normal(0, 0.1, (n, 1, 2)), 0)).astype(np.float32)
    mask, gor, tz = np.ones((n, 23), bool), np.ones((n, 23), bool), np.zeros(n, np.float32)
    m = model(ortak)
    m.K = 1
    iz, M, dk = kd.kapali(m, ortak, pos, mask, gor, tz, 3, "cpu", 0)
    assert iz.shape == (3, n, 22, 2) and np.isfinite(iz).all() and dk == [30, 50]
    assert M[:, 11:].all() and M[:, :11].any() == ortak
    ac = kd.acik(m, ortak, pos, mask, gor, tz, 3, "cpu", 0)
    assert ac.shape == iz.shape and np.isfinite(ac).all()
    if not ortak:   # hücum gerçek kalır
        assert np.allclose(iz[:, :, :11], pos[None, :, :11])


@pytest.mark.parametrize("ortak", [False, True])
def test_yumusak_yontem_ve_sert_farki(ortak):
    """sert=False: çıktı bilinen kareyi yapıştırmaz (yönlendirme yaklaşık); yöntemler sonlu ve aynı biçimde."""
    m, y = model(ortak), yigin(ortak)
    na = 22 if ortak else 11
    konum = torch.rand(8, L, na, 2) * torch.tensor([105.0, 68.0])
    maske = torch.zeros(8, L, dtype=torch.bool)
    maske[:, :20] = True
    torch.manual_seed(2)
    sert = m(y, bilinen=(konum, maske))
    for kw in (dict(sert=False), dict(sert=False, artan=True)):
        torch.manual_seed(2)
        a = m(y, bilinen=(konum, maske), **kw)
        assert a.shape == sert.shape and torch.isfinite(a).all()
        assert not torch.equal(a[:, :, :20], sert[:, :, :20])


@pytest.mark.parametrize("yontem", ["A", "B2", "B4", "C", "sert"])
def test_kapali_dongu_yontemler(yontem):
    n = 80
    rng = np.random.default_rng(1)
    pos = (rng.random((n, 23, 2)) * [105, 68]).astype(np.float32)
    m = model(True)
    m.K = 1
    iz, M, dk = kd.kapali(m, True, pos, np.ones((n, 23), bool), np.ones((n, 23), bool), np.zeros(n, np.float32), 2, "cpu", 0, yontem)
    assert iz.shape == (2, n, 22, 2) and np.isfinite(iz).all()
    assert 30 in dk and len(dk) == 2
