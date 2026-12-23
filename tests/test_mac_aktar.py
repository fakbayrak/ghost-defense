"""mac_aktar: geri döndürme, yuva → oyuncu eşlemesi, savunmayan oyuncuda hayalet NaN (sentetik veri)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mac_aktar import (geri_dondur, hayalet_yerlestir, hucum_hayaleti, mutlak_oyuncu_dizileri, segment_donusu,  # noqa: E402
                       tam_cizgi, zaman_yerlestir)

from ghostdef.data.ortak_format import dondur_180  # noqa: E402


def _sentetik():
    # 2 segment (2 kare); seg 0 ev hücum, seg 1 deplasman hücum; ev sahibi 1. periyotta +x'e hücum (yon[1]=True)
    # → seg 0 döndürülmemiş, seg 1 (deplasman hücum, ev savunma, ev solda...) döndürülmüş: yon[1] != (1==0) → True.
    n, S = 4, 2
    pos = np.zeros((n, 23, 2), np.float32)
    pos[..., 0] = np.arange(23)[None] + 10
    pos[..., 1] = 5
    so = np.full((S, 22), -1, np.int16)
    so[0] = np.arange(22)
    so[1] = np.arange(22)[::-1].copy()          # yuva sırası segmentten segmente değişir
    mask = np.ones((n, 23), bool)
    mask[0, 3] = False
    d = dict(pos=pos, mask=mask, top_z=np.ones(n, np.float32), segment_id=np.array([0, 0, 1, 1]),
             period=np.ones(n, np.int8), seg_hucum_takim=np.array([0, 1], np.int8), seg_oyuncu=so)
    return d


def test_segment_donusu_ve_geri_dondurme():
    d = _sentetik()
    donen = segment_donusu(d, {1: True})
    assert donen.tolist() == [False, True]
    ab = geri_dondur(d["pos"], d["segment_id"], donen)
    assert np.array_equal(ab[:2], d["pos"][:2])
    assert np.allclose(ab[2:], dondur_180(d["pos"][2:]))
    assert np.allclose(geri_dondur(ab, d["segment_id"], donen), d["pos"])  # iki kez uygulanınca özdeş


def test_yuva_oyuncu_eslemesi_ve_hayalet_nan():
    d = _sentetik()
    donen = segment_donusu(d, {1: True})
    hay = {s: np.full((2, 11, 2), 7.0, np.float32) for s in (0, 1)}
    xy, top, h, oy = mutlak_oyuncu_dizileri(d, d["pos"], donen, hay)
    assert len(oy) == 22
    # seg 1'de yuva j oyuncu 21-j; döndürme geri alınmış: oyuncu 21 (yuva 0) x = 105 - 10
    assert np.isclose(xy[2, 21, 0], 105 - 10)
    assert np.isclose(xy[0, 5, 0], 15)                      # seg 0 döndürülmemiş
    assert np.isnan(xy[0, 3]).all()                         # maskeli oyuncu NaN
    # seg 0: hücum ev (oyuncu 0-10), savunan oyuncu 11-21: hayalet var, hücumcuda NaN
    assert np.isfinite(h[0, 11:]).all() and np.isnan(h[0, :11]).all()
    # seg 1: savunan yuvalar 11-21 = oyuncu 10..0
    assert np.isfinite(h[2, :11]).all() and np.isnan(h[2, 11:]).all()
    assert np.isclose(h[2, 0, 0], 105 - 7)                  # hayalet de mutlağa döndü


def test_zaman_yerlestirme_ve_canli_bayragi():
    # tam çizgi: period 1 (t 0..0.9) + period 2 (t 0..0.4), 10 Hz; segment period 1'de 0.3-0.5 ve period 2'de 0.1-0.2
    tam_p = np.r_[np.ones(10, int), np.full(5, 2)]
    tam_t = np.r_[np.arange(10), np.arange(5)] / 10
    per = np.array([1, 1, 1, 2, 2])
    t = np.array([0.3, 0.4, 0.5, 0.1, 0.2], np.float32)
    idx, fark = zaman_yerlestir(tam_p, tam_t, per, t, 10.0)
    assert idx.tolist() == [3, 4, 5, 11, 12] and fark < 1e-6
    canli = np.zeros(15)
    canli[idx] = 1
    assert canli.sum() == 5 and canli[[0, 6, 10, 13]].sum() == 0
    a = tam_cizgi(15, idx, np.ones((5, 2, 2), np.float32))
    assert np.isfinite(a[idx]).all() and np.isnan(a[[0, 6, 14]]).all()
    with pytest.raises(AssertionError):                   # tam çizgide karşılığı olmayan kare kabul edilmez
        zaman_yerlestir(tam_p, tam_t, per, np.array([0.3, 0.4, 0.5, 0.1, 0.9], np.float32), 10.0)


def test_hayalet_hucum_yalniz_uretilene_yazilir():
    n = 60
    h = np.full((n, 11, 2), 3.0, np.float32)
    uret = np.zeros((n, 11), bool)
    uret[:, 2:5] = True                                    # 0 ve 1: topa sahip / üretilmeyen
    out = hucum_hayaleti(h, uret, 5)
    assert np.isfinite(out[5:-5, 2:5]).all() and np.isnan(out[5:-5, [0, 1, 5, 10]]).all()
    assert np.isnan(out[:5]).all() and np.isnan(out[-5:]).all()
    assert hucum_hayaleti(h[:49], uret[:49], 5) is None    # 50 kareden kısa segment
    # yuva → oyuncu: seg 1'de yuvalar tersine, hücum hayaleti mutlağa döner (slot0=0)
    d = _sentetik()
    donen = segment_donusu(d, {1: True})
    pmap = {i: i for i in range(22)}
    hy = hayalet_yerlestir(d, {1: np.full((2, 11, 2), 7.0, np.float32)}, donen, pmap, 0)
    assert np.isfinite(hy[2:, 11:]).all() and np.isnan(hy[:2]).all() and np.isnan(hy[2:, :11]).all()
    assert np.isclose(hy[2, 21, 0], 105 - 7)
