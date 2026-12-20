import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import video_degerlendir as vd  # noqa: E402


def test_hayalet_farki():
    t = torch.rand(3, 4, 6, 11, 2) * 50
    m = torch.ones(3, 6, 11, dtype=torch.bool)
    assert vd.hayalet_farki(t, t, m) == (0.0, 0.0)                       # birebir girdi → 0
    k = t + torch.tensor([3.0, 4.0])                                      # 5 m kaydırma
    o, e = vd.hayalet_farki(t, k, m)
    assert abs(o - 5) < 1e-4 and abs(e - 5) < 1e-4
    m2 = m.clone(); m2[:, :, 5:] = False                                  # maskeli yuvalar girmez
    k2 = k.clone(); k2[:, :, :, 5:] += 100
    assert abs(vd.hayalet_farki(t, k2, m2)[0] - 5) < 1e-4
    assert np.isnan(vd.hayalet_farki(t, k, torch.zeros_like(m))[0])
    # K'ya göre: örnek sırası farklıysa eşleşen fark büyür, ortalama hayalet farkı 0 kalır
    assert vd.hayalet_farki(t, t.flip(1), m)[0] < 1e-5 and vd.hayalet_farki(t, t.flip(1), m)[1] > 1


def test_kat_haritasi_kimlik_ve_uygula():
    # PFF düzenine eşit şablonla harita kimliğe yakın değilse bile uygula() boyutları/maskeyi korumalı
    if not (vd.GSR / "etiket" / "021.npz").exists():
        return
    z = np.load(vd.GSR / "etiket" / "021.npz", allow_pickle=True)
    d = {a: z[a] for a in ("pos", "mask", "gorunur", "rol", "segment_id")}
    from ghostdef.data.gsr_on import sablon_bilgi
    eski, bos = vd.kat_haritasi(d, sablon_bilgi().sablon)
    y = vd.yigin(vd.uygula(d, eski, bos))
    assert y["hucum"].shape[1:] == (50, 11, 2) and y["hedef"].shape[2] == 11 and len(y["segment"]) == 26
    assert (eski[:, 22] == 22).all() and not bos[:, 22].any()             # top yuvası sabit
