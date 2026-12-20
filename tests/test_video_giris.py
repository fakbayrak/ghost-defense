import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ghostdef.data import video_giris as vg

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import video_hayalet as vh  # noqa: E402


def _ham(n_kare=6):
    """6 kare: 0-2 geniş açı (8 oyuncu içeride), 3 kalibrasyon yok, 4 yarısı saha dışı, 5 az oyuncu."""
    sat, kareler = [], []
    ic = {0: 8, 1: 8, 2: 8, 3: 8, 4: 8, 5: 3}
    for k in range(n_kare):
        for i in range(ic[k]):
            sat.append(dict(image_id=k, role="player", pitch_x_bottom_middle=float(i), pitch_y_bottom_middle=0.0, bbox_conf=0.9))
        if k == 4:
            for i in range(4):
                sat.append(dict(image_id=k, role="player", pitch_x_bottom_middle=1e5, pitch_y_bottom_middle=0.0, bbox_conf=0.9))
    par = "{'tilt_degrees': 70.0, 'position_meters': [0, 50, -10]}"
    kareler = pd.DataFrame(dict(id=range(n_kare), frame=range(n_kare), parameters=[par, par, par, "{}", par, par]))
    return pd.DataFrame(sat), kareler


def test_genis_aci_neden():
    nesne, kareler = _ham()
    neden = vg.genis_aci_neden(vg.kare_ozellikleri(nesne, kareler))
    assert neden.tolist() == ["", "", "", "kalibrasyon_yok", "saha_disi_orani", "az_oyuncu"]


def test_egim_esigi():
    nesne, kareler = _ham()
    kareler.loc[0, "parameters"] = "{'tilt_degrees': 20.0, 'position_meters': [0, 50, -10]}"
    assert vg.genis_aci_neden(vg.kare_ozellikleri(nesne, kareler))[0] == "kamera_egimi"


def test_parcala_kesme_bosluk_ve_kisa():
    n = 400
    neden = np.full(n, "", dtype=object)
    neden[100:105] = "az_oyuncu"          # 5 karelik kopukluk → kapanır
    neden[200:260] = "az_oyuncu"          # uzun → atılır
    neden[330:400] = "kalibrasyon_yok"
    p = vg.parcala(neden, [150], bosluk=12, min_kare=50)
    assert p.bas.iloc[0] == 0 and p.bit.iloc[-1] == n and (p.bas.iloc[1:].to_numpy() == p.bit.iloc[:-1].to_numpy()).all()   # tam kaplama
    assert p[["bas", "bit", "tur"]].values.tolist()[:2] == [[0, 150, "parca"], [150, 200, "parca"]]   # kopukluk bölmedi, kesme böldü
    atilan = p[p.tur == "atildi"]
    assert atilan.neden.tolist() == ["az_oyuncu", "kalibrasyon_yok"]
    assert p.tur.tolist()[2:] == ["atildi", "parca", "atildi"] and p.iloc[3].bit - p.iloc[3].bas == 70
    assert (vg.parcala(neden, [150], min_kare=80).tur == "kisa").sum() == 2          # 50 ve 70 kare < 80 (0-150 hâlâ parça)


def test_top_tablosu_ve_suz():
    nesne, kareler = _ham()
    top = pd.DataFrame([dict(image_id=k, role="ball", pitch_x_bottom_middle=x, pitch_y_bottom_middle=0.0, bbox_conf=c)
                        for k, x, c in [(0, 0.1, 0.5), (0, 0.2, 0.9), (1, 0.3, 0.8), (2, 50.0, 0.8), (3, 1.2, 0.8)]])
    t = vg.top_tablosu(pd.concat([nesne, top]), kareler, np.array([True, True, True, False, True, True]))
    assert t.kare.tolist() == [0, 1, 2] and abs(t.x.iloc[0] - (0.2 + 52.5)) < 1e-9 and (t.rol == "top").all()   # en güvenli, geniş açı karesi
    s, at = vg.top_suz(t)                                    # 2. tespit 1 karede 50 m → ~1200 m/s: atılır
    assert at == 1 and s.kare.tolist() == [0, 1]


def test_pencere_ele_ve_bolumler():
    xy = np.full((200, 2), 5.0)
    xy[120:140] = np.nan
    liste = dict(baslar=[0, 10, 70, 80, 90], hucum=[0, 0, 1, 1, 1])
    o = vg.pencere_ele(liste, dict(xy=xy), 50)
    assert o["baslar"] == [0, 10, 70] and o["hucum"] == [0, 0, 1] and o["elenen_top_eksik"] == 2   # 80, 90: [120,140) NaN içeriyor
    assert vg.boluklere_ayir([0, 10, 20, 40, 50, 60], [0, 0, 1, 1, 1, 1], [True, True, True, True, False, True], 10) == [[0, 1], [2], [3], [5]]


def test_birlestir_ve_merkez_pencere():
    L = vh.L
    rel = [0, 10, 20]
    tahmin = np.stack([np.full((L, 1, 2), float(w)) for w in range(3)])
    h = vh.birlestir(tahmin, rel, rel[-1] + L)
    assert h.shape == (L + 20, 1, 2) and h[0, 0, 0] == 0.0 and h[-1, 0, 0] == 2.0       # kenarlarda tek pencere
    assert 0.0 < h[25, 0, 0] < 2.0 and np.all(np.diff(h[:, 0, 0]) >= -1e-9)           # ortada ağırlıklı geçiş, monoton
    mw = vh.merkez_pencere(rel, rel[-1] + L)
    assert mw[0] == 0 and mw[-1] == 2 and (np.diff(mw) >= 0).all()
