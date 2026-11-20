"""Metrica okuyucusunun ham veri gerektirmeyen parçaları: koordinat dönüşümü, sahiplik ve ölü top kuralları."""
import numpy as np
import pandas as pd
import pytest

from ghostdef.data import metrica


def olaylar(*satirlar):
    return pd.DataFrame(satirlar, columns=["kare_bas", "kare_bit", "takim", "tur", "alt_tur"])


def test_metreye_y_ters_cevrilir():
    x, y = metrica.metreye(np.array([0.0, 1.0, 0.5]), np.array([0.0, 1.0, 0.25]))
    np.testing.assert_allclose(x, [0.0, 105.0, 52.5])
    np.testing.assert_allclose(y, [68.0, 0.0, 51.0])   # sol üst (0,0) → y = 68


def test_sahiplik_ball_lost_ve_challenge_degistirmez():
    kare = np.arange(1, 21)
    donem = np.ones(20, dtype=np.int8)
    o = olaylar((1, 1, 0, "SET PIECE", "KICK OFF"), (1, 3, 0, "PASS", ""),
                (5, 5, 0, "BALL LOST", "INTERCEPTION"), (6, 6, 1, "CHALLENGE", ""),
                (8, 8, 1, "RECOVERY", ""), (12, 15, 1, "PASS", ""), (16, 16, 0, "CHALLENGE", ""))
    sahip, _ = metrica.sahiplik_ve_olu_top(kare, donem, o)
    assert (sahip[kare < 8] == 0).all()     # BALL LOST (0) ve CHALLENGE (1) sahipliği değiştirmedi
    assert (sahip[kare >= 8] == 1).all()    # RECOVERY belirledi; sonraki CHALLENGE değiştirmedi


def test_sahiplik_donem_basinda_sifirlanir():
    kare = np.arange(1, 11)
    donem = np.array([1] * 5 + [2] * 5, dtype=np.int8)
    o = olaylar((1, 1, 0, "PASS", ""), (8, 8, 1, "SET PIECE", "KICK OFF"))
    sahip, _ = metrica.sahiplik_ve_olu_top(kare, donem, o)
    np.testing.assert_array_equal(sahip, [0] * 5 + [-1, -1, 1, 1, 1])


def test_olu_top_araliklari():
    kare = np.arange(1, 41)
    donem = np.ones(40, dtype=np.int8)
    o = olaylar((3, 3, 0, "SET PIECE", "KICK OFF"), (3, 5, 0, "PASS", ""),
                (8, 10, 0, "BALL OUT", ""), (14, 14, 1, "SET PIECE", "THROW IN"),
                (20, 20, 0, "FAULT RECEIVED", ""), (24, 24, 0, "SET PIECE", "FREE KICK"),
                (28, 30, 0, "SHOT", "ON TARGET-GOAL"), (35, 35, 1, "SET PIECE", "KICK OFF"))
    _, olu = metrica.sahiplik_ve_olu_top(kare, donem, o)
    beklenen = (kare < 3) | ((kare >= 10) & (kare < 14)) | ((kare >= 20) & (kare < 24)) \
        | ((kare >= 30) & (kare < 35))
    np.testing.assert_array_equal(olu, beklenen)


def test_son_duran_top_yoksa_donem_sonuna_kadar_olu():
    kare = np.arange(1, 11)
    o = olaylar((1, 1, 0, "SET PIECE", ""), (5, 6, 1, "BALL OUT", ""))
    _, olu = metrica.sahiplik_ve_olu_top(kare, np.ones(10, dtype=np.int8), o)
    np.testing.assert_array_equal(olu, kare >= 6)


def test_bilinmeyen_mac():
    with pytest.raises(ValueError):
        metrica.mac_no("metrica_9")
