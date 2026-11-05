"""StatsBomb 360 okuyucusu için sentetik dosyalarla birim testler (ham veri gerektirmez)."""
import json

import numpy as np
import pytest

from ghostdef.data import statsbomb as sb

EV, DEP, MAC = 1, 2, 999


@pytest.fixture
def kok(tmp_path):
    (tmp_path / "matches" / "43").mkdir(parents=True)
    (tmp_path / "events").mkdir()
    (tmp_path / "three-sixty").mkdir()
    (tmp_path / "matches" / "43" / "106.json").write_text(json.dumps([{
        "match_id": MAC, "match_date": "2022-11-20",
        "home_team": {"home_team_id": EV, "home_team_name": "Ev"},
        "away_team": {"away_team_id": DEP, "away_team_name": "Dep"}}]), encoding="utf-8")
    olaylar = [
        {"id": "a", "period": 1, "timestamp": "00:01:02.500", "type": {"name": "Pass"},
         "team": {"id": DEP}, "location": [60.0, 40.0]},
        {"id": "b", "period": 2, "timestamp": "00:00:10.000", "type": {"name": "Carry"},
         "team": {"id": EV}, "location": [102.0, 18.0]},
    ]
    kareler = [
        {"event_uuid": "a", "visible_area": [0, 0, 120, 0, 120, 80, 0, 80, 0, 0],
         "freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [60.0, 40.0]},
                          {"teammate": False, "actor": False, "keeper": True, "location": [118.0, 40.0]}]},
        {"event_uuid": "b", "visible_area": [60, 0, 120, 0, 120, 40, 60, 40, 60, 0],
         "freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [102.0, 18.0]}]},
        {"event_uuid": "yok", "visible_area": [], "freeze_frame": []},
    ]
    (tmp_path / "events" / f"{MAC}.json").write_text(json.dumps(olaylar), encoding="utf-8")
    (tmp_path / "three-sixty" / f"{MAC}.json").write_text(json.dumps(kareler), encoding="utf-8")
    return tmp_path


def test_metreye_sabit_cizgiler():
    p = sb.metreye(np.array([[0, 0], [60, 40], [120, 80], [18, 40], [102, 18]]))
    np.testing.assert_allclose(p[0], [0, 68])             # sol üst → sol üst (y yukarı)
    np.testing.assert_allclose(p[1], [52.5, 34])          # orta nokta
    np.testing.assert_allclose(p[2], [105, 0])
    np.testing.assert_allclose(p[3, 0], 16.5)             # ceza sahası çizgisi 18 yd → 16,5 m
    np.testing.assert_allclose(p[4], [88.5, 68 - 13.84])  # karşı ceza sahası köşesi


def test_metreye_saha_disi_dogrusal():
    p = sb.metreye(np.array([[-8.0, -4.0], [128.0, 84.0]]))
    np.testing.assert_allclose(p[0], [-7.0, 68 + 3.4])
    np.testing.assert_allclose(p[1], [112.0, -3.4])


def test_yukle_360(kok):
    d = sb.yukle_360(MAC, kok)
    assert d["atlanan_kare"] == 1
    assert list(d["olay_takim"]) == [1, 0] and list(d["period"]) == [1, 2]
    np.testing.assert_allclose(d["t"], [62.5, 10.0])
    assert list(d["nokta_kare"]) == [0, 0, 1]
    np.testing.assert_allclose(d["nokta_xy"][0], [52.5, 34])
    assert d["aktor"].tolist() == [True, False, True] and d["kaleci"].tolist() == [False, True, False]
    alanlar = [sb.poligon_alani(d["poligon_xy"][d["poligon_bas"][i]:d["poligon_bas"][i + 1]]) for i in range(2)]
    np.testing.assert_allclose(alanlar, [105 * 68, 52.5 * 34])


def test_mutlaga_180_derece():
    xy = np.array([[10.0, 20.0], [100.0, 60.0]], dtype=np.float32)
    out = sb.mutlaga(xy, np.array([True, False]))
    np.testing.assert_allclose(out, [[95.0, 48.0], [100.0, 60.0]])
