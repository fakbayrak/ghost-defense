import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ghostdef.data import gsr, gsr_on, video_giris as vg, video_onuc as vo
from ghostdef.data.pnlcalib.utils_calib import pan_tilt_roll_to_orientation

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import video_hayalet_v7 as vh7  # noqa: E402


def _satir(kare, tid, takim, rol, x, y):
    return dict(kare=kare, track_id=tid, takim=takim, rol=rol, x=x, y=y)


def test_min_sahip_pay_eleme_ve_komsu_duzeltme():
    # 70 kare (10 Hz) → 3 aday pencere: b=0, b=10, b=20
    # - b=0..49: takım 0 net (kare 2..6'da takım 0 → 5 temas)
    # - b=10..59: kare 55..59'da karışık temas: 2x takım 0, 3x takım 1 (b=10'da 0:2 vs 1:3 -> %60!)
    # - b=20..69: kare 62..69'da takım 0 net
    # Ayrıca b=0 penceresi 5x 0 + 2x 0 + 3x 1 = 7/10 = %70 (kesin 0)
    # b=20 penceresi 2x 0 + 3x 1 + 8x 0 = 10/13 = %77 (kesin 0)
    T = 70
    sat = [
        _satir(k, 1, 0, "kaleci", 8.0, 34.0) for k in range(T)
    ] + [
        _satir(k, 2, 1, "kaleci", 97.0, 34.0) for k in range(T)
    ] + [
        _satir(k, 3, 0, "oyuncu", 30.0, 34.0) for k in range(T)
    ] + [
        _satir(k, 4, 1, "oyuncu", 70.0, 34.0) for k in range(T)
    ]
    # Topu varsayılan olarak uzak koy
    top_xy = np.tile([50.0, 10.0], (T, 1))
    # b=0..9: takım 0'a 5 temas
    top_xy[2:7] = [30.2, 34.0]
    # b=10..49: takım 1'e 3 temas, takım 0'a 2 temas (10..49 içinde 1'in payı 3/5=0.60)
    # ama b=0..49 toplamda 0=7, 1=3 (0.70)
    top_xy[12:15] = [70.2, 34.0]
    top_xy[16:18] = [30.2, 34.0]
    # b=50..59: sadece 1'e 0 temas, b=60..69: takım 0'a 8 temas
    top_xy[60:68] = [30.2, 34.0]
    # b=10..59: [12..14]=1(3), [16..17]=0(2) -> 3/5 = 0.60 (< 0.65, ama b=0 ve b=20 kesin takım 0!)
    # b=20..69: [60..67]=0(8) -> 8/8 = 1.0 (kesin 0)
    for k in range(T):
        sat.append(_satir(k, 99, -1, "top", float(top_xy[k, 0]), float(top_xy[k, 1])))
    ham = gsr.ham_mac(pd.DataFrame(sat), T, "pay", hz=None)
    ham.fps = 10.0
    ham.t = np.arange(T) / 10.0
    top = gsr_on.top_hazirla(ham)

    # Geriye dönük uyumluluk: min_sahip_pay=0.0 eski davranışı korur (b=10 takım 1 seçer!)
    eski = gsr_on.pencere_listesi(ham, top, min_temas_kare=3)
    assert eski["baslar"] == [0, 10, 20]
    assert eski["hucum"] == [0, 1, 0]
    assert "elenen_kararsiz_sahip" not in eski

    # min_sahip_pay=0.65: b=10 iki kesin takım-0 komşusu arasında olduğu için 0'a düzeltilir
    yeni = gsr_on.pencere_listesi(ham, top, min_temas_kare=3, min_sahip_pay=0.65)
    assert yeni["baslar"] == [0, 10, 20]
    assert yeni["hucum"] == [0, 0, 0]
    assert yeni["duzeltilen_kararsiz_sahip"] == 1
    assert yeni["elenen_kararsiz_sahip"] == 0

    # Tek pencerede kararsız temas (3 vs 2 = 0.60, komşu yok) elenir
    T1 = 50
    sat1 = [
        _satir(k, 1, 0, "kaleci", 8.0, 34.0) for k in range(T1)
    ] + [
        _satir(k, 3, 0, "oyuncu", 30.0, 34.0) for k in range(T1)
    ] + [
        _satir(k, 4, 1, "oyuncu", 70.0, 34.0) for k in range(T1)
    ]
    tx1 = np.tile([50.0, 10.0], (T1, 1))
    tx1[5:8] = [70.2, 34.0]
    tx1[10:12] = [30.2, 34.0]
    for k in range(T1):
        sat1.append(_satir(k, 99, -1, "top", float(tx1[k, 0]), float(tx1[k, 1])))
    ham1 = gsr.ham_mac(pd.DataFrame(sat1), T1, "tek", hz=None)
    ham1.fps = 10.0
    ham1.t = np.arange(T1) / 10.0
    res1 = gsr_on.pencere_listesi(ham1, gsr_on.top_hazirla(ham1), min_temas_kare=3, min_sahip_pay=0.65)
    assert res1["baslar"] == [] and res1["elenen_kararsiz_sahip"] == 1

    # Geçersiz eşik hata verir
    with pytest.raises(ValueError):
        gsr_on.pencere_listesi(ham1, gsr_on.top_hazirla(ham1), min_sahip_pay=1.2)


def test_homografiden_egim_ve_kare_ozellikleri():
    for pan_d, tilt_d in [(0, 68), (5, 65), (-20, 74)]:
        R = pan_tilt_roll_to_orientation(np.deg2rad(pan_d), np.deg2rad(tilt_d), 0.0).T
        cp = dict(
            x_focal_length=2800.0,
            y_focal_length=2800.0,
            principal_point=[960.0, 540.0],
            position_meters=[0.0, 85.0, -25.0],
            rotation_matrix=R.tolist(),
        )
        H = vo.kamera_param_to_H(cp)
        est = vh7.homografiden_egim_derece(H, 1920, 1080)
        assert abs(est - tilt_d) < 0.05

    R = pan_tilt_roll_to_orientation(0.0, np.deg2rad(68.0), 0.0).T
    H_ok = vo.kamera_param_to_H(
        dict(
            x_focal_length=2800.0,
            y_focal_length=2800.0,
            principal_point=[960.0, 540.0],
            position_meters=[0.0, 85.0, -25.0],
            rotation_matrix=R.tolist(),
        )
    )
    sat = []
    for k in (0, 1):
        for i in range(8):
            sat.append(_satir(k, i, i % 2, "oyuncu", 20.0 + i * 5.0, 30.0))
    for i in range(3):
        sat.append(_satir(2, i, 0, "oyuncu", 20.0 + i * 5.0, 30.0))
    sonuc = vo.OnucSonuc(
        klip_id="test",
        fps=25.0,
        n_kare=3,
        tablo=pd.DataFrame(sat),
        kalib_ok=np.array([True, False, True]),
        reproj_skor=np.array([1.0, np.nan, 1.0], dtype=np.float32),
        H_img2pitch=np.stack([H_ok, np.full((3, 3), np.nan), H_ok]),
        sure_ozet={},
        meta=dict(genislik=1920, yukseklik=1080),
    )
    oz = vh7.kare_ozellikleri_onuc(sonuc)
    neden = vg.genis_aci_neden(oz)
    assert neden.tolist() == ["", "kalibrasyon_yok", "az_oyuncu"]


def test_sahne3d_dogrula_ve_kalite():
    n = 10
    xy = np.tile(np.linspace(10.0, 90.0, 22), (n, 1))
    xy2 = np.stack([xy, np.full_like(xy, 34.0)], axis=-1)
    js = dict(
        mac="test",
        segment=0,
        hz=10.0,
        saha=[105, 68],
        oyuncular=[dict(takim="hucum" if i < 11 else "savunma", rol="GK" if i in (0, 11) else "CM", id=str(i)) for i in range(22)],
        t=np.round(np.arange(n) / 10.0, 2).tolist(),
        xy=np.round(xy2.reshape(n, 44), 2).tolist(),
        maske=[[1] * 22 for _ in range(n)],
        top=[[50.0, 34.0, 0.0] for _ in range(n)],
        hayalet=np.round(xy2[:, 11:22].reshape(n, 22), 2).tolist(),
        hayalet_hucum=np.round(xy2[:, :11].reshape(n, 22), 2).tolist(),
        hayalet_hucum_uretilen=[[0] * 11 for _ in range(n)],
    )
    assert vh7.sahne3d_dogrula(js) == []
    kal = vh7.sahne_kalite_olcutleri(js)
    assert kal["dogrula_ok"] is True
    assert kal["saha_disi_oyuncu"] == 0.0 and kal["saha_disi_top"] == 0.0
    assert kal["oyuncu_ters_yon_180"] == 0 and kal["top_hiz_40_asim"] == 0

    bozuk = dict(js, hayalet_hucum=None)
    assert any("hayalet_hucum_uretilen" in h for h in vh7.sahne3d_dogrula(bozuk))
