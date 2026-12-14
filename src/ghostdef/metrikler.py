"""Yörünge metrikleri (metre). Maskeli: eksik yuva hiçbir ortalamaya girmez.

Şekiller: tahmin [B,K,T,N,2] (deterministik model için K=1; [B,T,N,2] de kabul edilir),
gercek [B,T,N,2], mask [B,T,N] bool.

- ADE / FDE: tüm geçerli (oyuncu, kare) üzerinden ortalama hata; K>1 ise örnekler üzerinden de
  ortalama (beklenen hata). FDE yalnız son kare.
- minADE_K / minFDE_K: her oyuncu için en iyi örnek ayrı seçilir (oyuncular farklı örneklerden
  gelebilir → sahne tutarlılığını ölçmez).
- minSADE_K / minSFDE_K: her pencere için takımın tamamına en iyi TEK örnek (sahne düzeyi; Weng vd. 2023 JADE).
- ortADE: örneklerin ortalamasının ADE'si (üretken modeli deterministikle adil kıyas). K=1'de = ADE.
- APD: çeşitlilik — örnek çiftleri arası ortalama uzaklık (geçerli oyuncu-kare üzerinden). K=1'de 0.
"""
import numpy as np
import torch
from scipy.stats import rankdata


def _hazirla(tahmin, gercek, mask):
    if tahmin.dim() == 4:
        tahmin = tahmin[:, None]
    hata = torch.linalg.norm(tahmin - gercek[:, None], dim=-1)  # [B,K,T,N]
    w = mask[:, None].to(hata.dtype).expand_as(hata)
    return torch.where(w > 0, hata, torch.zeros_like(hata)), w


def _bol(pay, payda):
    return pay / payda.clamp_min(1)


def ade(tahmin, gercek, mask):
    h, w = _hazirla(tahmin, gercek, mask)
    return _bol(h.sum(), w.sum())


def fde(tahmin, gercek, mask):
    return ade(_son(tahmin), gercek[:, -1:], mask[:, -1:])


def min_ade(tahmin, gercek, mask):
    h, w = _hazirla(tahmin, gercek, mask)
    oyuncu = _bol(h.sum(2), w.sum(2))            # [B,K,N]
    gecerli = w[:, 0].sum(1) > 0                 # [B,N]
    return oyuncu.min(1).values[gecerli].mean()


def min_fde(tahmin, gercek, mask):
    return min_ade(_son(tahmin), gercek[:, -1:], mask[:, -1:])


def min_sade(tahmin, gercek, mask):
    h, w = _hazirla(tahmin, gercek, mask)
    sahne = _bol(h.sum((2, 3)), w.sum((2, 3)))   # [B,K]
    gecerli = w[:, 0].sum((1, 2)) > 0            # [B]
    return sahne.min(1).values[gecerli].mean()


def min_sfde(tahmin, gercek, mask):
    return min_sade(_son(tahmin), gercek[:, -1:], mask[:, -1:])


def ort_ade(tahmin, gercek, mask):
    return ade(tahmin.mean(1) if tahmin.dim() == 5 else tahmin, gercek, mask)


def apd(tahmin, gercek, mask):
    if tahmin.dim() == 4 or tahmin.shape[1] == 1:
        return torch.zeros(())
    K = tahmin.shape[1]
    w = mask.to(tahmin.dtype)                     # [B,T,N]
    toplam = sum((torch.linalg.norm(tahmin[:, i:i + 1] - tahmin[:, i + 1:], dim=-1) * w[:, None]).sum()
                 for i in range(K - 1))          # çift başına döngü: [B,K,K,T,N] belleğe sığmaz
    return _bol(toplam, w.sum() * K * (K - 1) / 2)


def _son(tahmin):
    return tahmin[..., -1:, :, :]


def hepsi(tahmin, gercek, mask) -> dict:
    """Tüm metrikler, Python float olarak."""
    fonks = dict(ADE=ade, FDE=fde, minADE=min_ade, minFDE=min_fde, minSADE=min_sade, minSFDE=min_sfde,
                 ortADE=ort_ade, APD=apd)
    return {ad: float(f(tahmin, gercek, mask)) for ad, f in fonks.items()}


# --- İkili olasılık metrikleri (pas modeli; NumPy, p = P(y=1), y ∈ {0,1}) ---

def log_loss(p, y, eps=1e-7):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def roc_auc(p, y):
    """Mann–Whitney U / rütbe tabanlı; eşit tahminlerde ortalama rütbe. Tek sınıf varsa NaN."""
    p, y = np.asarray(p, float), np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def guvenilirlik(p, y, kutu=15):
    """Eşit genişlikli kutular: (ort. tahmin, gözlenen oran, sayı); boş kutular atlanır."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    k = np.minimum((p * kutu).astype(int), kutu - 1)
    sayi = np.bincount(k, minlength=kutu)
    dolu = sayi > 0
    ort_p = np.bincount(k, weights=p, minlength=kutu)[dolu] / sayi[dolu]
    oran = np.bincount(k, weights=y, minlength=kutu)[dolu] / sayi[dolu]
    return ort_p, oran, sayi[dolu]


def ece(p, y, kutu=15):
    ort_p, oran, sayi = guvenilirlik(p, y, kutu)
    return float(np.sum(sayi * np.abs(ort_p - oran)) / sayi.sum())


def pas_hepsi(p, y) -> dict:
    return dict(log_loss=log_loss(p, y), brier=brier(p, y), roc_auc=roc_auc(p, y), ece=ece(p, y))


def mac_bootstrap(p, y, mac, metrik, n=1000, tohum=0):
    """Maçları yerine koyarak örnekleyen %95 güven aralığı (alt, üst); metrik(p, y) -> float.
    Tek sınıflı (metriği NaN) örneklemler atlanır."""
    p, y, mac = np.asarray(p), np.asarray(y), np.asarray(mac)
    idx = {m: np.flatnonzero(mac == m) for m in np.unique(mac)}
    maclar = list(idx)
    rng = np.random.default_rng(tohum)
    deg = []
    for _ in range(n):
        i = np.concatenate([idx[m] for m in rng.choice(maclar, len(maclar))])
        deg.append(metrik(p[i], y[i]))
    alt, ust = np.nanpercentile(deg, [2.5, 97.5])
    return float(alt), float(ust)
