from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from ghostdef.data import gsr, gsr_on, video_giris as vg, video_onuc as vo
from ghostdef.data.ortak_format import SAHA_X, SAHA_Y, HamMac
from ghostdef.data.pnlcalib.utils_calib import (
    pan_tilt_roll_to_orientation,
    rotation_matrix_to_pan_tilt_roll,
)


def _sentetik_cam_params(pan_deg=0.0, tilt_deg=75.0, roll_deg=0.0, fx=3500.0, pos=(0.0, 55.0, -12.0), w=1920, h=1080):
    R = pan_tilt_roll_to_orientation(np.deg2rad(pan_deg), np.deg2rad(tilt_deg), np.deg2rad(roll_deg)).T
    return {
        "pan_degrees": float(pan_deg),
        "tilt_degrees": float(tilt_deg),
        "roll_degrees": float(roll_deg),
        "x_focal_length": float(fx),
        "y_focal_length": float(fx),
        "principal_point": [w / 2.0, h / 2.0],
        "position_meters": list(pos),
        "rotation_matrix": R.tolist(),
    }


def _dunya_to_piksel(cp: dict, pnl_xyz: np.ndarray) -> np.ndarray:
    K = np.array(
        [
            [cp["x_focal_length"], 0.0, cp["principal_point"][0]],
            [0.0, cp["y_focal_length"], cp["principal_point"][1]],
            [0.0, 0.0, 1.0],
        ]
    )
    R = np.asarray(cp["rotation_matrix"], dtype=float)
    pos = np.asarray(cp["position_meters"], dtype=float)
    It = np.eye(4)[:3]
    It[:, 3] = -pos
    P = K @ (R @ It)
    hom = np.hstack([pnl_xyz, np.ones((len(pnl_xyz), 1))])
    q = (P @ hom.T).T
    return q[:, :2] / q[:, 2:3]


# ---------------------------------------------------------------- 1. Geometri & eksen
def test_rotation_roundtrip_ve_eksen_gsr_uyumu():
    cp = _sentetik_cam_params(pan_deg=-5.0, tilt_deg=78.0, roll_deg=1.5, fx=3600.0, pos=(1.0, 56.0, -11.5))
    R = np.asarray(cp["rotation_matrix"], dtype=float)
    pan, tilt, roll = rotation_matrix_to_pan_tilt_roll(R)
    R_rec = pan_tilt_roll_to_orientation(pan, tilt, roll).T
    np.testing.assert_allclose(R_rec, R, atol=1e-10)

    H = vo.kamera_param_to_H(cp)
    assert H is not None

    pnl_pts = np.array([[0.0, 0.0, 0.0], [-20.0, -10.0, 0.0], [18.0, 12.0, 0.0], [30.0, -5.0, 0.0]])
    uv = _dunya_to_piksel(cp, pnl_pts)
    ortak = vo.nokta_izdusum(H, uv)
    bek_x, bek_y = gsr.metreye(pnl_pts[:, 0], pnl_pts[:, 1])
    np.testing.assert_allclose(ortak[:, 0], bek_x, atol=1e-6)
    np.testing.assert_allclose(ortak[:, 1], bek_y, atol=1e-6)


# ---------------------------------------------------------------- 2. Anahtar-kare ara değer & aykırı atma
@pytest.mark.parametrize("param_modu", ["param", "homografi"])
@pytest.mark.parametrize("enterpolasyon", ["pchip", "dogrusal"])
def test_kalibrasyon_aradeger_ve_aykiri_eleme(param_modu, enterpolasyon):
    n_kare = 26
    indisler = vo.anahtar_kare_indisleri(n_kare, adim=5)
    assert indisler == [0, 5, 10, 15, 20, 25]

    anahtar = {}
    for k in indisler:
        pan = -4.0 + 0.3 * k
        cp = _sentetik_cam_params(pan_deg=pan, tilt_deg=78.0, roll_deg=0.2, fx=3600.0, pos=(0.0, 56.0, -11.5))
        anahtar[k] = {"cam_params": cp, "rep_err": 1.8}

    # k=10 aşırı pan/konum sıçraması (aykırı), k=20 yüksek rep_err (kapıda elenir)
    anahtar[10] = {
        "cam_params": _sentetik_cam_params(pan_deg=35.0, tilt_deg=78.0, roll_deg=0.2, fx=3600.0, pos=(40.0, 56.0, -11.5)),
        "rep_err": 2.0,
    }
    anahtar[20] = {
        "cam_params": _sentetik_cam_params(pan_deg=-4.0 + 0.3 * 20, tilt_deg=78.0, roll_deg=0.2, fx=3600.0),
        "rep_err": 50.0,
    }

    H_tum, ok, reproj, ozet = vo.kalibrasyon_zamansal_tamamla(
        n_kare,
        anahtar,
        1920,
        1080,
        kalib_adim=5,
        param_modu=param_modu,
        enterpolasyon=enterpolasyon,
        yumusatma_pencere=5,
    )
    assert ok.all()
    assert ozet["anahtar_ham_ok"] == 5
    assert ozet["aykiri_atilan"] == 1
    assert ozet["anahtar_temiz"] == 4
    assert np.all(np.isfinite(reproj))

    # Ara kare k=10'da aykırı değil, düzgün ara değerlenmiş kamera beklenir
    cp_gercek10 = _sentetik_cam_params(pan_deg=-4.0 + 0.3 * 10, tilt_deg=78.0, roll_deg=0.2, fx=3600.0, pos=(0.0, 56.0, -11.5))
    uv = _dunya_to_piksel(cp_gercek10, np.array([[0.0, 0.0, 0.0], [10.0, 5.0, 0.0]]))
    est = vo.nokta_izdusum(H_tum[10], uv)
    bx, by = gsr.metreye(np.array([0.0, 10.0]), np.array([0.0, 5.0]))
    np.testing.assert_allclose(est, np.c_[bx, by], atol=0.5)

    # Tümü geçersiz -> güvenli False dönüşü
    H_bos, ok_bos, _, ozet_bos = vo.kalibrasyon_zamansal_tamamla(10, {0: None, 5: None}, 1920, 1080)
    assert not ok_bos.any() and np.isnan(H_bos).all() and ozet_bos["anahtar_temiz"] == 0


# ---------------------------------------------------------------- 3. Çift dedektör top birleştirme & kinematik seçim
def test_top_birlestir_ve_kinematik_sec():
    # İki örtüşen kutu (IoU > 0.5) tek kutuya iner; düşük güvenli (0.10) düşer
    a = np.array([[100, 100, 112, 112, 0.40], [500, 500, 512, 512, 0.10]], dtype=np.float32)
    b = np.array([[101, 101, 113, 113, 0.65], [300, 200, 312, 212, 0.35]], dtype=np.float32)
    bir = vo.top_adaylari_birlestir(a, b, conf_esik=0.15, nms_iou=0.5)
    assert len(bir) == 2
    assert bir[0, 4] == pytest.approx(0.65)

    # Saha koordinatı birebir piksel = metre (H = identity)
    H_id = np.tile(np.eye(3), (6, 1, 1))
    adaylar = [
        np.array([[39, 33, 41, 35, 0.70]], dtype=np.float32),  # (40, 34)
        np.array([[40, 33, 42, 35, 0.65]], dtype=np.float32),  # (41, 34) -> 25 m/s @25fps
        # k=2: sahte uzak top (80, 34) conf=0.45 (<0.55) ve gerçek yakın top (42, 34) conf=0.35
        np.array([[79, 33, 81, 35, 0.45], [41, 33, 43, 35, 0.35]], dtype=np.float32),
        # k=3: yalnız sahte sıçrama (90, 34) conf=0.40 -> reddedilmeli
        np.array([[89, 33, 91, 35, 0.40]], dtype=np.float32),
        # k=4: yüksek güvenli yeniden yakalama (60, 34) conf=0.80 -> kabul edilmeli
        np.array([[59, 33, 61, 35, 0.80]], dtype=np.float32),
        # k=5: aşırı saha dışı (200, 34) conf=0.90 -> reddedilmeli
        np.array([[199, 33, 201, 35, 0.90]], dtype=np.float32),
    ]
    _, saha = vo.top_kinematik_sec(adaylar, H_id, fps=25.0, vmax_mps=45.0, yuksek_conf=0.55, saha_pay=10.0)
    assert saha[0, 0] == pytest.approx(40.0)
    assert saha[1, 0] == pytest.approx(41.0)
    assert saha[2, 0] == pytest.approx(42.0)
    assert np.isnan(saha[3]).all()
    assert saha[4, 0] == pytest.approx(60.0)
    assert np.isnan(saha[5]).all()


# ---------------------------------------------------------------- 4. Takım kümeleme & kaleci kanonikleştirme
def test_takim_kumele_ve_kaleci_kanoniklestirme():
    rng = np.random.default_rng(42)
    merkez0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    merkez1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    gom, ids = [], []
    for tid in (10, 11, 12):
        for _ in range(5):
            gom.append(merkez0 + 0.05 * rng.normal(size=4))
            ids.append(tid)
    for tid in (20, 21, 22):
        for _ in range(5):
            gom.append(merkez1 + 0.05 * rng.normal(size=4))
            ids.append(tid)
    # İz 10'da 1 aykırı kırpım -> iz ortalama L2 gömmesiyle diğer 10-12 ile aynı takımda kalır
    gom.append(merkez1.copy())
    ids.append(10)

    tmap = vo.takim_kumele(np.stack(gom), np.array(ids))
    assert tmap[10] == tmap[11] == tmap[12]
    assert tmap[20] == tmap[21] == tmap[22]
    assert tmap[10] != tmap[20]

    # Kısa gürültülü izler küme merkezini çalmak istediğinde uzunluk ağırlığı iki gerçek takımı ayırır
    merkez_gur = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    gom_w = [merkez0, merkez1] + [merkez_gur + 0.01 * rng.normal(size=4) for _ in range(10)]
    ids_w = [100, 200] + list(range(300, 310))
    agirlik = {100: 300.0, 200: 300.0} | {i: 2.0 for i in range(300, 310)}
    tmap_w = vo.takim_kumele(np.stack(gom_w), np.array(ids_w), iz_agirlik=agirlik)
    assert tmap_w[100] != tmap_w[200]

    # Bilerek ters etiketle: sol yarıdaki saha oyuncuları 1, sağ yarıdakiler 0
    df = pd.DataFrame(
        [
            dict(kare=0, track_id=10, takim=1, rol="oyuncu", x=25.0, y=30.0),
            dict(kare=0, track_id=11, takim=1, rol="oyuncu", x=35.0, y=40.0),
            dict(kare=0, track_id=20, takim=0, rol="oyuncu", x=70.0, y=30.0),
            dict(kare=0, track_id=21, takim=0, rol="oyuncu", x=80.0, y=40.0),
            dict(kare=0, track_id=91, takim=-1, rol="kaleci", x=6.0, y=34.0),
            dict(kare=0, track_id=92, takim=-1, rol="kaleci", x=99.0, y=34.0),
            dict(kare=0, track_id=-1, takim=-1, rol="top", x=40.0, y=34.0),
        ]
    )
    kan = vo.kaleci_ve_yon_kanoniklestir(df)
    tk_by_id = kan.set_index("track_id")["takim"].to_dict()
    assert tk_by_id[10] == 0 and tk_by_id[11] == 0
    assert tk_by_id[20] == 1 and tk_by_id[21] == 1
    assert tk_by_id[91] == 0 and tk_by_id[92] == 1
    assert tk_by_id[-1] == -1

    # govde_kirp sınır güvenliği
    kare = np.zeros((100, 100, 3), dtype=np.uint8)
    kare[:, :, 2] = 200  # BGR kırmızı
    crop = vo.govde_kirp(kare, (-10, 10, 40, 90))
    assert crop is not None and crop.shape[2] == 3 and crop[0, 0, 0] == 200  # RGB'ye döndü
    assert vo.govde_kirp(kare, (0, 0, 3, 5)) is None


# ---------------------------------------------------------------- 5. ham_mac şema, gsr_on akışı ve npz kayıt
def test_ham_mac_cevir_gsr_on_uyum_ve_npz_kayit(tmp_path):
    n_kare = 150  # 6 s @ 25 Hz -> 60 kare @ 10 Hz
    sat = []
    for k in range(n_kare):
        t_s = k / 25.0
        sat.append(dict(kare=k, track_id=1, takim=0, rol="kaleci", x=7.0, y=34.0))
        sat.append(dict(kare=k, track_id=2, takim=1, rol="kaleci", x=98.0, y=34.0))
        sat.append(dict(kare=k, track_id=3, takim=0, rol="oyuncu", x=30.0 + 0.5 * t_s, y=34.0))
        sat.append(dict(kare=k, track_id=4, takim=1, rol="oyuncu", x=70.0 - 0.3 * t_s, y=30.0))
        sat.append(dict(kare=k, track_id=-1, takim=-1, rol="top", x=30.4 + 0.5 * t_s, y=34.0))
    tablo = pd.DataFrame(sat)
    sonuc = vo.OnucSonuc(
        klip_id="sentetik_001",
        fps=25.0,
        n_kare=n_kare,
        tablo=tablo,
        kalib_ok=np.ones(n_kare, dtype=bool),
        reproj_skor=np.full(n_kare, 1.5, dtype=np.float32),
        H_img2pitch=np.tile(np.eye(3), (n_kare, 1, 1)),
        sure_ozet={"toplam_s": 1.2, "efektif_fps": 125.0},
        meta={"kaynak": "sentetik"},
    )

    # npz kaydet / yükle gidiş-dönüş
    npz_yol = vo.onuc_kaydet(tmp_path / "onuc.npz", sonuc)
    yuk = vo.onuc_yukle(npz_yol)
    assert yuk.klip_id == sonuc.klip_id
    assert yuk.n_kare == n_kare and yuk.fps == 25.0
    assert yuk.sure_ozet == sonuc.sure_ozet
    assert len(yuk.tablo) == len(sonuc.tablo)
    np.testing.assert_array_equal(yuk.kalib_ok, sonuc.kalib_ok)

    # ham_mac_cevir -> gsr.ham_mac ile birebir aynı yapı
    ham = vo.ham_mac_cevir(yuk, hz=10.0)
    ham_ref = gsr.ham_mac(tablo, n_kare, "sentetik_001", hz=10.0)
    assert isinstance(ham, HamMac)
    assert set(ham.__dict__.keys()) == set(ham_ref.__dict__.keys())
    assert ham.mac_id == ham_ref.mac_id and ham.fps == ham_ref.fps == 10.0
    assert ham.oyuncu_id == ham_ref.oyuncu_id
    assert ham.oyuncu_rol == ham_ref.oyuncu_rol
    np.testing.assert_array_equal(ham.oyuncu_takim, ham_ref.oyuncu_takim)
    np.testing.assert_allclose(ham.xy, ham_ref.xy, atol=1e-5)
    np.testing.assert_allclose(ham.top, ham_ref.top, atol=1e-5)

    # video_giris + gsr_on akışı sıfır yapıştırıcıyla çalışmalı
    top, liste = vg.parca_pencere_hazirla(ham, top_suz_etkin=True, yon_kilitle=True, min_temas_kare=3)
    assert len(liste["baslar"]) >= 1
    assert liste["takim0_sol"] is True
    assert liste["hucum"][0] == 0

    # Boş tablo güvenli dönüş
    bos = vo.OnucSonuc(
        klip_id="bos",
        fps=25.0,
        n_kare=10,
        tablo=pd.DataFrame(columns=["kare", "track_id", "takim", "rol", "x", "y"]),
        kalib_ok=np.zeros(10, dtype=bool),
        reproj_skor=np.full(10, np.nan, dtype=np.float32),
        H_img2pitch=np.full((10, 3, 3), np.nan),
        sure_ozet={},
        meta={},
    )
    bos_yol = vo.onuc_kaydet(tmp_path / "bos.npz", bos)
    bos_yuk = vo.onuc_yukle(bos_yol)
    ham_bos = vo.ham_mac_cevir(bos_yuk, hz=10.0)
    assert ham_bos.xy.shape[1] == 0 and np.isnan(ham_bos.top).all()


# ---------------------------------------------------------------- 6. KareKaynagi dizin okuma
def test_kare_kaynagi_dizin(tmp_path):
    d = tmp_path / "img1"
    d.mkdir()
    for i in range(6):
        img = np.full((60, 80, 3), i * 30, dtype=np.uint8)
        cv2.imwrite(str(d / f"{i:06d}.png"), img)
    kk = vo.KareKaynagi(d, baslangic_kare=1, bitis_kare=5, fps_varsayilan=25.0)
    assert kk.n_kare == 4 and kk.genislik == 80 and kk.yukseklik == 60
    kareler = list(kk.kareleri_oku())
    assert [g for g, _ in kareler] == [0, 1, 2, 3]
    assert int(kareler[0][1][0, 0, 0]) == 30
    sec = kk.secili_kareleri_oku([0, 3])
    assert sorted(sec.keys()) == [0, 3]
    assert int(sec[3][0, 0, 0]) == 120

    # Windows Türkçe karakterli (Unicode) dizinden okuma regresyon testi
    du = tmp_path / "Derin Öğrenme" / "img1"
    du.mkdir(parents=True)
    ok_enc, buf = cv2.imencode(".png", np.full((32, 48, 3), 90, dtype=np.uint8))
    assert ok_enc
    buf.tofile(str(du / "000001.png"))
    kku = vo.KareKaynagi(du)
    assert kku.n_kare == 1 and int(next(kku.kareleri_oku())[1][0, 0, 0]) == 90
