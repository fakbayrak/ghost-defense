import json

import numpy as np
import pandas as pd

from ghostdef.data import gsr


def _ann(i, kare, tid, cat, rol, takim, x, y):
    a = {"id": f"{i}", "image_id": f"im{kare}", "track_id": tid, "category_id": cat,
         "attributes": {"role": rol, "jersey": None, "team": takim},
         "bbox_pitch": {"x_bottom_middle": x, "y_bottom_middle": y}}
    return a


def _json(n_kare=26):
    an = []
    for k in range(n_kare):  # 25 Hz: x her karede 0,1 m artar
        an += [_ann(f"p{k}", k, 1, 1, "player", "left", k * 0.1, -10.0),
               _ann(f"g{k}", k, 2, 2, "goalkeeper", "right", 50.0, 0.0),
               _ann(f"h{k}", k, 3, 3, "referee", None, 0.0, 0.0),
               _ann(f"b{k}", k, 4, 4, "ball", None, 1.0, 2.0)]
    an.append({"id": "x", "image_id": "im0", "category_id": 5, "lines": {}})  # saha çizgisi: ayıklanır
    return json.dumps({"images": [{"image_id": f"im{k}"} for k in range(n_kare)], "annotations": an})


def test_koordinat_donusumu():
    x, y = gsr.metreye(0.0, -34.0)  # orta, üst çizgi → x 52,5 ; y 68 (y yukarı)
    assert (x, y) == (52.5, 68.0)


def test_kategori_ayiklama_ve_rol():
    t, n = gsr.etiket_tablosu(_json())
    assert n == 26 and set(t.rol) == {"oyuncu", "kaleci", "top"}  # hakem + çizgi yok
    ham = gsr.ham_mac(t, n, "t", hz=None)
    assert ham.oyuncu_id == [1, 2] and ham.oyuncu_rol == ["oyuncu", "kaleci"]
    assert list(ham.oyuncu_takim) == [0, 1] and ham.xy.shape == (26, 2, 2)
    np.testing.assert_allclose(ham.xy[0, 0], [52.5, 44.0])
    np.testing.assert_allclose(ham.top[0, :2], [53.5, 32.0])
    assert ham.gorunur.all()


def test_ornekleme_10hz_ve_gorunmez():
    t, n = gsr.etiket_tablosu(_json(26))
    t = t[~((t.track_id == 1) & (t.kare.isin([10, 11, 12])))]  # oyuncu 1 bu karelerde kadraj dışı
    ham = gsr.ham_mac(t, n, "t", hz=10.0)
    assert ham.fps == 10.0 and len(ham.t) == 11  # 0–1,0 s, 26 kare → 11 örnek
    np.testing.assert_allclose(np.diff(ham.t), 0.1, atol=1e-6)
    np.testing.assert_allclose(ham.xy[1, 0, 0], 52.5 + 2.5 * 0.1, atol=1e-4)  # t=0,1 s → kare 2,5 ara değeri
    assert not ham.gorunur[ham.t == 0.4, 0].any()  # kare 10 → görünmez
    assert ham.gorunur[0].all()


def test_tahmin_tablosu_ve_hata():
    n = pd.DataFrame(dict(image_id=[7, 7, 7], role=["player", "referee", "player"], team=["left", None, "right"],
                          track_id=[5, 6, 8], pitch_x_bottom_middle=[0.0, 1.0, 40.0], pitch_y_bottom_middle=[-10.0, 0.0, 0.0]))
    k = pd.DataFrame(dict(id=[7], frame=[0]))
    tah, nk = gsr.tahmin_tablosu(n, k)
    assert nk == 1 and len(tah) == 2  # hakem yok
    et, _ = gsr.etiket_tablosu(_json(1))
    h, es, n_et = gsr.konum_hatasi(et, tah)
    # etiket: left oyuncu (0,-10) ✓ 0 m; right kaleci ↔ right oyuncu rol farkı → eşleşmez; top sayılmaz
    assert n_et == 2 and es == 1 and h[0] < 1e-6
