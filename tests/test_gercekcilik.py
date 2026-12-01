"""ghostdef.gercekcilik: bilinen hız/ivme, çarpışma, saha dışı, genişlik/derinlik, W1 (plan 2026-11-30)."""
import pytest
import torch

from ghostdef import gercekcilik as gc

B, T, N = 2, 6, 11


def sabit_hiz(vx=5.0):
    """Saha içinde 11 oyuncu, y'de 2 m arayla, x'te vx m/s ile koşuyor → [B,T,N,2]."""
    zaman = torch.arange(T) * gc.DT
    x = 30 + vx * zaman[:, None].expand(T, N)
    y = 10 + 2.0 * torch.arange(N)[None].expand(T, N)
    return torch.stack([x, y], -1)[None].expand(B, -1, -1, -1).clone()


def tam_maske():
    return torch.ones(B, T, N, dtype=torch.bool)


def test_hiz_ivme_mesafe():
    t, m = sabit_hiz(5.0), tam_maske()
    assert torch.allclose(gc.hiz(t, m), torch.tensor(5.0), atol=1e-4)
    assert gc.hiz(t, m).numel() == B * (T - 1) * N
    assert gc.ivme(t, m).abs().max() < 1e-3
    assert torch.allclose(gc.mesafe(t, m), torch.tensor(5.0 * (T - 1) * gc.DT), atol=1e-4)


def test_maske_ardisik_kare_ister():
    t, m = sabit_hiz(), tam_maske()
    m[:, 2, 0] = False                         # oyuncu 0'ın 3. karesi eksik → 2 hız, 3 ivme düşer
    assert gc.hiz(t, m).numel() == B * ((T - 1) * N - 2)
    assert gc.ivme(t, m).numel() == B * ((T - 2) * N - 3)


def test_genislik_derinlik_kaleci_haric():
    t, m = sabit_hiz(), tam_maske()
    t[..., 0, 0] = 1.0                         # kaleci kalede: derinliğe girmemeli
    g, d = gc.genislik_derinlik(t, m)
    assert torch.allclose(g, torch.tensor(2.0 * (N - 2)))   # yuva 1–10 → y aralığı 18 m
    assert torch.allclose(d, torch.tensor(0.0))


def test_carpisma_ve_saha_disi():
    t, m = sabit_hiz(), tam_maske()
    assert gc.carpisma_orani(t, m) == 0
    t[..., 1, 1] = t[..., 2, 1] + 0.5          # oyuncu 1 ile 2 arası 0,5 m → 55 çiftin 1'i
    assert gc.carpisma_orani(t, m) == pytest.approx(1 / 55)
    assert gc.saha_disi_orani(t, m) == 0
    t[..., 3, 0] = -1.0                        # bir oyuncu kale çizgisinin arkasında
    assert gc.saha_disi_orani(t, m) == pytest.approx(1 / N)


def test_olc_k_ornek_ve_w1():
    t, m = sabit_hiz(), tam_maske()
    gercek = gc.dagilimlar(t, m)
    s = gc.olc(torch.stack([t, t], 1), m, gercek)   # K=2 özdeş örnek → gerçekle aynı dağılım
    assert all(s[f"{a}_W1"] == pytest.approx(0, abs=1e-5) for a in gc.DAGILIMLAR)
    assert s["hiz_ort"] == pytest.approx(5.0, abs=1e-4) and s["hiz_asim"] == 0
    yavas = gc.olc(sabit_hiz(3.0), m, gercek)
    assert yavas["hiz_W1"] == pytest.approx(2.0, abs=1e-4)
