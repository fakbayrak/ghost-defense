"""Gerçekçilik ölçütleri (plan docs/plans/2026-11-30-gercekcilik-olcutleri.md). Metre, 10 Hz.

Şekiller `metrikler` ile aynı: tahmin [B,K,T,N,2] (deterministikte K=1; [B,T,N,2] de kabul edilir), mask [B,T,N] bool.
Her örnek (K) ayrı bir yörünge sayılır: dağılımlar örnekler üzerinden birleştirilir. Yalnız geçerli oyuncu-kareler girer;
hız iki, ivme üç ardışık geçerli kare ister. Yuva 0 = kaleci (şablon); takım genişliği/derinliği yalnız saha oyuncuları.
"""
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from .data.ortak_format import SAHA_X, SAHA_Y

DT = 0.1
CARPISMA_M = 1.0   # bizim seçimimiz (plan), literatür değeri değil
# IDSSE gerçek savunmacılarının %99,9 yüzdeliği (7 maç, `scripts/gercekcilik.py --esik`, 2026-11-30)
HIZ_ESIK, IVME_ESIK = 8.21, 9.49
# Metrica gerçek savunmacılarının %99,9 yüzdeliği (3 maç, `--esik --veri metrica`, 2026-12-01); ivme kuyruğu izleme
# sıçramalarıyla kalın (medyan 1,2, %99 5,3 m/s² — IDSSE'den sakin), eşik bu yüzden yüksek.
HIZ_ESIK_METRICA, IVME_ESIK_METRICA = 8.15, 25.54
DAGILIMLAR = ("hiz", "ivme", "mesafe", "genislik", "derinlik")


def _5b(t):
    return t[:, None] if t.dim() == 4 else t


def _m(mask, K):
    return mask[:, None].expand(-1, K, -1, -1)


def hiz(t, mask) -> torch.Tensor:
    """Geçerli ardışık kare çiftlerindeki hızlar (m/s), düz."""
    t = _5b(t)
    v = torch.linalg.norm(t[:, :, 1:] - t[:, :, :-1], dim=-1) / DT
    return v[_m(mask[:, 1:] & mask[:, :-1], t.shape[1])]


def ivme(t, mask) -> torch.Tensor:
    t = _5b(t)
    a = torch.linalg.norm(t[:, :, 2:] - 2 * t[:, :, 1:-1] + t[:, :, :-2], dim=-1) / DT ** 2
    return a[_m(mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2], t.shape[1])]


def mesafe(t, mask) -> torch.Tensor:
    """Oyuncu başına kat edilen mesafe (geçerli adımlar toplamı); en az bir geçerli adımı olan oyuncular."""
    t = _5b(t)
    m = _m(mask[:, 1:] & mask[:, :-1], t.shape[1])
    adim = torch.linalg.norm(t[:, :, 1:] - t[:, :, :-1], dim=-1) * m
    return adim.sum(2)[m.any(2)]


def genislik_derinlik(t, mask):
    """Kare başına saha oyuncularının (yuva 1–10) y aralığı (genişlik) ve x aralığı (derinlik); ≥2 geçerli oyuncu."""
    t, m = _5b(t)[..., 1:, :], _m(mask, _5b(t).shape[1])[..., 1:]
    ic = m[..., None]
    buyuk = torch.where(ic, t, torch.full_like(t, -1e9)).amax(3)
    kucuk = torch.where(ic, t, torch.full_like(t, 1e9)).amin(3)
    gecerli = m.sum(3) >= 2
    aralik = (buyuk - kucuk)[gecerli]
    return aralik[:, 1], aralik[:, 0]


def carpisma_orani(t, mask) -> float:
    """İki savunmacının (her ikisi geçerli) CARPISMA_M'den yakın olduğu çiftlerin oranı; K başına döngü (bellek)."""
    t = _5b(t)
    ust = torch.triu(torch.ones(t.shape[3], t.shape[3], dtype=torch.bool, device=t.device), 1)
    cift = mask[..., :, None] & mask[..., None, :] & ust               # [B,T,N,N]
    yakin = sum(((torch.cdist(t[:, k], t[:, k]) < CARPISMA_M) & cift).sum() for k in range(t.shape[1]))
    return float(yakin / (cift.sum() * t.shape[1]).clamp_min(1))


def saha_disi_orani(t, mask) -> float:
    t = _5b(t)
    disari = (t[..., 0] < 0) | (t[..., 0] > SAHA_X) | (t[..., 1] < 0) | (t[..., 1] > SAHA_Y)
    return float(disari[_m(mask, t.shape[1])].float().mean())


def dagilimlar(t, mask) -> dict:
    g, d = genislik_derinlik(t, mask)
    return {"hiz": hiz(t, mask), "ivme": ivme(t, mask), "mesafe": mesafe(t, mask), "genislik": g, "derinlik": d}


def w1(a, b) -> float:
    return float(wasserstein_distance(a.float().cpu().numpy(), b.float().cpu().numpy()))


def olc(t, mask, gercek: dict | None = None) -> dict:
    """Tüm ölçütler (Python float). `gercek` = gerçek yörüngenin `dagilimlar`ı → her dağılım için W1."""
    dg = dagilimlar(t, mask)
    s = {f"{a}_ort": float(v.float().mean()) for a, v in dg.items()}
    if gercek is not None:
        s |= {f"{a}_W1": w1(dg[a], gercek[a]) for a in DAGILIMLAR}
    s |= {"hiz_asim": float((dg["hiz"] > HIZ_ESIK).float().mean()),
          "ivme_asim": float((dg["ivme"] > IVME_ESIK).float().mean()),
          "carpisma": carpisma_orani(t, mask), "saha_disi": saha_disi_orani(t, mask)}
    return s


def esik(hizlar: np.ndarray, ivmeler: np.ndarray, q: float = 99.9) -> tuple:
    return float(np.percentile(hizlar, q)), float(np.percentile(ivmeler, q))
