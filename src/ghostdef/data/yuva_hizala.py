"""Pencereler arası Macar örtüşme yuva hizalaması.

Ardışık kayan pencereler (varsayılan 5 s = 50 kare, adım 1 s = 10 kare → 40 örtüşen kare) Hann ağırlığıyla
birleştirilmeden önce, saha oyuncusu yuvalarının (1..10; kaleci 0 sabit) pencere geçişlerinde yer değiştirmesini
önlemek için `linear_sum_assignment` ile ardışık permütasyon üretir.
Hem `scripts/gsr_goruntu_aktar.py` hem de video servisi / `video_hayalet.py` tarafından ortak kullanılır.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .gsr_on import ADIM


def yuva_hizala(pos_w: np.ndarray, adim: int = ADIM) -> np.ndarray:
    """pos_w [W, L, N, 2] → perms [W, N]: yuva 0 (kaleci) sabit, 1..N-1 örtüşen `L - adim` karede Macar ile hizalı.

    NaN içeren örtüşen karelerde uzaklık ortalaması `nanmean` ile alınır; tamamen NaN olan çiftler 1e6 maliyet alır.
    """
    pos_w = np.asarray(pos_w)
    if pos_w.ndim != 4 or pos_w.shape[-1] != 2:
        raise ValueError(f"pos_w [W, L, N, 2] olmalı, gelen şekil: {pos_w.shape}")
    W, L, N, _ = pos_w.shape
    if W == 0:
        return np.empty((0, N), dtype=int)
    if adim <= 0 or adim >= L:
        raise ValueError(f"adim (={adim}) 1..{L - 1} aralığında olmalı")
    perms = [np.arange(N, dtype=int)]
    cur = pos_w[0]
    ortus = L - adim
    for w in range(1, W):
        nxt = pos_w[w]
        if N <= 1:
            perms.append(np.arange(N, dtype=int))
            cur = nxt
            continue
        fark = cur[adim:, 1:, None, :] - nxt[:ortus, None, 1:, :]
        d = np.linalg.norm(fark, axis=-1)
        if np.isnan(d).any():
            with np.errstate(all="ignore"):
                maliyet = np.nanmean(d, axis=0)
            maliyet = np.where(np.isfinite(maliyet), maliyet, 1e6)
        else:
            maliyet = d.mean(0)
        _, col = linear_sum_assignment(maliyet)
        p = np.r_[0, col + 1]
        perms.append(p)
        cur = nxt[:, p]
    return np.array(perms, dtype=int)


def perm_uygula(arr: np.ndarray, perms: np.ndarray) -> np.ndarray:
    """arr [W, L, N, ...] veya [W, N] → pencere başına yuva permütasyonu uygulanmış dizi."""
    if len(perms) == 0:
        return arr.copy()
    if arr.ndim == 2:
        return np.stack([arr[w, perms[w]] for w in range(len(perms))])
    return np.stack([arr[w][:, perms[w]] for w in range(len(perms))])
