"""Pas ↔ işlenmiş segment köprüsü (plan 2026-12-14-pas-modeli, P3): pas karesi eşleme ve savunmacı yuvalarını değiştirme.

Pas tablosu `ghostdef.data.pas` (yuva 0–10 pasörün takımı, 11–21 rakip, hücum +x, metre); işlenmiş segmentler
`data/processed/pff/*.npz` (10 Hz, 0–10 hücum = top sahibi, 11–21 savunma). İkisi de metre ve aynı çerçevede (hücum +x).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .pencere import GECMIS, GELECEK

L = GECMIS + GELECEK
DT_AZAMI = 0.05          # s; en yakın 10 Hz karesi (10 Hz ızgarada en çok yarım adım)
NEDEN = ["tamam", "segment_disi", "takim_farkli", "kisa_segment"]


def kare_esle(period, t, segment_id, seg_hucum, p_period, p_t, p_takim, dt_azami: float = DT_AZAMI):
    """Her pasın en yakın işlenmiş karesi. Dönüş: (kare [P] (-1 = eşlenmedi), neden [P] int; `NEDEN` indisi).
    segment_disi: aynı dönemde |dt| > dt_azami (ölü top / segment boşluğu); takim_farkli: karenin segmentinin hücum takımı
    pasörün takımı değil; kisa_segment: segment < L kare (5 s pencere kurulamaz → hayalet üretilemez)."""
    anahtar = np.asarray(period, np.float64) * 1e5 + np.asarray(t, np.float64)   # (dönem, süre) tek eksen; sıralı olmalı
    assert np.all(np.diff(anahtar) >= 0), "kareler dönem + süre sırasında olmalı"
    pa = np.asarray(p_period, np.float64) * 1e5 + np.asarray(p_t, np.float64)
    i = np.clip(np.searchsorted(anahtar, pa), 1, len(anahtar) - 1)
    i = np.where(np.abs(anahtar[i - 1] - pa) <= np.abs(anahtar[i] - pa), i - 1, i)
    uzak = np.abs(anahtar[i] - pa) > dt_azami + 1e-6
    seg = np.asarray(segment_id)[i]
    uzunluk = np.bincount(segment_id)[seg]
    neden = np.zeros(len(pa), int)
    neden[uzak] = 1
    neden[~uzak & (np.asarray(seg_hucum)[seg] != np.asarray(p_takim))] = 2
    neden[~uzak & (neden == 0) & (uzunluk < L)] = 3
    return np.where(neden == 0, i, -1), neden


def savunma_degistir(d: dict, xy, var, gorunur=None) -> dict:
    """Pas tablosu `d`'nin (satır sayısı P) rakip yuvalarını (11–21) xy [P,11,2], var [P,11] ile değiştirir (kopya döner).
    xy yuvaları şablon sırasında, yuva 0 = kaleci. Boş yuva NaN. `gorunur` yoksa görünür = True."""
    o = {k: v.copy() for k, v in d.items()}
    o["oyuncu_xy"][:, 11:] = np.where(var[..., None], xy, np.nan)
    o["oyuncu_var"][:, 11:] = var
    o["oyuncu_gorunur"][:, 11:] = var if gorunur is None else (gorunur & var)
    o["oyuncu_kaleci"][:, 11:] = False
    o["oyuncu_kaleci"][:, 11] = var[:, 0]
    return o


def savunmasiz(d: dict) -> dict:
    """Rakip yuvaları tümüyle maskeli (savunmacı yok) kopya."""
    P = len(d["etiket"])
    return savunma_degistir(d, np.zeros((P, 11, 2)), np.zeros((P, 11), bool))


def hizalama_farki(a, a_var, b, b_var, a_gor=None):
    """Satır satır iki oyuncu kümesi arasında en uygun eşleşmeyle (Macar) oyuncu başına uzaklıklar.
    a [P,n,2], b [P,m,2] (var maskeleriyle); a_gor [P,n] a oyuncusunun görünürlüğü. Dönüş: (uzaklık, a görünür mü) 1B diziler."""
    a_gor = np.ones(a_var.shape, bool) if a_gor is None else a_gor
    u, g = [], []
    for r in range(len(a)):
        x, y = a[r][a_var[r]], b[r][b_var[r]]
        if len(x) == 0 or len(y) == 0:
            continue
        D = np.linalg.norm(x[:, None] - y[None], axis=-1)
        i, j = linear_sum_assignment(D)
        u.append(D[i, j])
        g.append(a_gor[r][a_var[r]][i])
    return (np.concatenate(u), np.concatenate(g)) if u else (np.zeros(0), np.zeros(0, bool))
