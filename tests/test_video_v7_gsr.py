import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import video_v7_gsr as v7  # noqa: E402


def test_takim_esle_etikete_ters_ve_duz():
    et = pd.DataFrame([
        dict(kare=0, track_id=1, takim=0, rol="oyuncu", x=20.0, y=30.0),
        dict(kare=0, track_id=2, takim=1, rol="oyuncu", x=80.0, y=30.0),
        dict(kare=0, track_id=-1, takim=-1, rol="top", x=20.5, y=30.0),
    ])
    tah_ters = pd.DataFrame([
        dict(kare=0, track_id=10, takim=1, rol="oyuncu", x=20.3, y=30.1),
        dict(kare=0, track_id=20, takim=0, rol="oyuncu", x=79.8, y=29.9),
        dict(kare=0, track_id=-1, takim=-1, rol="top", x=20.6, y=30.0),
    ])
    hizali, ters_mi = v7.takim_esle_etikete(et, tah_ters)
    assert ters_mi is True
    assert hizali.loc[hizali.track_id == 10, "takim"].iloc[0] == 0
    assert hizali.loc[hizali.track_id == 20, "takim"].iloc[0] == 1
    assert hizali.loc[hizali.rol == "top", "takim"].iloc[0] == -1

    hizali2, ters_mi2 = v7.takim_esle_etikete(et, hizali)
    assert ters_mi2 is False
    assert hizali2.loc[hizali2.track_id == 10, "takim"].iloc[0] == 0


def test_top_hatasi_ve_pencere_bas():
    et = pd.DataFrame([
        dict(kare=0, track_id=-1, takim=-1, rol="top", x=10.0, y=20.0),
        dict(kare=1, track_id=-1, takim=-1, rol="top", x=11.0, y=20.0),
        dict(kare=2, track_id=-1, takim=-1, rol="top", x=12.0, y=20.0),
        dict(kare=3, track_id=-1, takim=-1, rol="top", x=13.0, y=20.0),
    ])
    tah = pd.DataFrame([
        dict(kare=0, track_id=-1, takim=-1, rol="top", x=10.3, y=20.4),  # 0.5 m
        dict(kare=2, track_id=-1, takim=-1, rol="top", x=13.0, y=20.0),  # 1.0 m
    ])
    o = v7.top_hatasi_olc(et, tah)
    assert o["top_etiket_kare_25hz"] == 4
    assert o["top_ortak_kare_25hz"] == 2
    assert o["top_kapsama_25hz"] == 0.5
    assert np.isclose(o["top_medyan_m_25hz"], 0.75)

    d = {"segment_id": np.repeat([0, 1, 2], 5), "t": np.r_[np.arange(5) / 10.0, (10 + np.arange(5)) / 10.0, (25 + np.arange(5)) / 10.0]}
    assert list(v7._pencere_bas_kareleri(d)) == [0, 10, 25]
    assert v7.klip_listesi_sec("dev", v7.VARS_ETIKET_ZIP) == ["021", "022", "023"]
    assert v7.klip_listesi_sec("test", v7.VARS_ETIKET_ZIP, ["21", "22"]) == ["021", "022"]
    test_klip = v7.klip_listesi_sec("test", v7.VARS_ETIKET_ZIP)
    assert len(test_klip) == 54 and "021" not in test_klip and "096" not in test_klip
