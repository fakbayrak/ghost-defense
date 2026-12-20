"""ghostdef.c2st birim testleri (plan 2026-12-19-c2st.md)."""
import numpy as np
import pytest
import torch

from ghostdef import c2st


def _sentetik_pencere(B=120, T=30, tohum=0, yari_sayisi=2):
    """Gerçekçi görünümlü sentetik pencereler (metre, 10 Hz); her yarıda dengeli segmentler."""
    rng = np.random.default_rng(tohum)
    # Oyuncu başlangıç konumları saha içinde
    sav_bas = rng.uniform([15, 8], [60, 60], size=(B, 1, 11, 2))
    huc_bas = rng.uniform([25, 8], [85, 60], size=(B, 1, 11, 2))
    top_bas = rng.uniform([25, 10], [85, 58], size=(B, 1, 2))

    # Düzgün hareket (sabit hız)
    t = np.arange(T)[None, :, None, None] * 0.1
    sav_v = rng.normal(0.0, 2.0, size=(B, 1, 11, 2))
    huc_v = rng.normal(0.0, 2.0, size=(B, 1, 11, 2))
    top_v = rng.normal(0.0, 4.0, size=(B, 1, 2))

    sav = sav_bas + sav_v * t
    huc = huc_bas + huc_v * t
    top_xy = top_bas + top_v * t[..., 0, :]
    top = np.concatenate([top_xy, np.zeros((B, T, 1))], axis=-1)
    mask = np.ones((B, T, 23), dtype=bool)
    yari = np.concatenate([np.ones(B // 2, dtype=np.int64), np.full(B - B // 2, 2, dtype=np.int64)])
    # Her yarıda 12 benzersiz segment (ardışık pencereler)
    seg_id = np.arange(B) // max(1, B // (yari_sayisi * 12))
    return (
        sav.astype(np.float32),
        huc.astype(np.float32),
        top.astype(np.float32),
        mask,
        seg_id.astype(np.int64),
        yari,
    )


def test_pencere_ozellikleri_sekil_grup_ve_nan_yok():
    sav, huc, top, mask, _, _ = _sentetik_pencere(B=12, T=30, tohum=1)
    # Bilerek NaN, Inf ve kapalı maske ekleyelim
    sav[0, 5, 3, 0] = np.nan
    sav[1, 10, 0, 1] = np.inf
    mask[2, :, 15] = False   # bir savunmacı tüm pencerede yok
    mask[3, :, 22] = False   # top tüm pencerede yok

    X, adlar, sekil_idx = c2st.pencere_ozellikleri(sav, huc, top, mask)
    assert X.shape == (12, len(c2st.OZELLIK_ADLARI))
    assert len(adlar) == len(c2st.KINEMATIK_ADLAR) + len(c2st.SEKIL_BAGLAM_ADLAR)
    assert np.isfinite(X).all()
    assert len(sekil_idx) == len(c2st.SEKIL_BAGLAM_ADLAR)
    assert set(sekil_idx.tolist()).isdisjoint(range(len(c2st.KINEMATIK_ADLAR)))
    for i, idx in enumerate(sekil_idx):
        assert adlar[idx] == c2st.SEKIL_BAGLAM_ADLAR[i]


def test_pencere_ozellikleri_bilinen_kinematik_ve_carpisma():
    B, T = 2, 30
    sav = np.zeros((B, T, 11, 2), dtype=np.float32)
    huc = np.full((B, T, 11, 2), 80.0, dtype=np.float32)
    top = np.full((B, T, 3), 50.0, dtype=np.float32)
    mask = np.ones((B, T, 23), dtype=bool)
    zaman = np.arange(T) * 0.1
    for j in range(11):
        sav[:, :, j, 0] = 30.0 + 4.0 * zaman[None, :]
        sav[:, :, j, 1] = 10.0 + 2.0 * j
    sav[1, :, 1, 1] = sav[1, :, 2, 1] + 0.5   # pencere 1'de yuva 1-2 arası çarpışma (1/55)
    sav[1, :, 0, 0] = -2.0                     # pencere 1'de kaleci saha dışı (1/11)

    X, adlar, _ = c2st.pencere_ozellikleri(sav, huc, top, mask)
    idx = {a: i for i, a in enumerate(adlar)}
    assert X[0, idx["hiz_ort"]] == pytest.approx(4.0, abs=1e-4)
    assert X[0, idx["ivme_ort"]] == pytest.approx(0.0, abs=1e-3)
    assert X[0, idx["mesafe_ort"]] == pytest.approx(4.0 * 2.9, abs=1e-4)
    assert X[0, idx["genislik_ort"]] == pytest.approx(18.0, abs=1e-4)
    assert X[0, idx["derinlik_ort"]] == pytest.approx(0.0, abs=1e-4)
    assert X[0, idx["carpisma_orani"]] == pytest.approx(0.0, abs=1e-5)
    assert X[1, idx["carpisma_orani"]] == pytest.approx(1 / 55, abs=1e-4)
    assert X[1, idx["saha_disi_orani"]] == pytest.approx(1 / 11, abs=1e-4)


def test_pencere_devresi_ve_kronolojik_bol(tmp_path):
    # segment 0: period 1 (60 kare), segment 1: period 2 (60 kare)
    seg = np.concatenate([np.zeros(60, dtype=np.int64), np.ones(60, dtype=np.int64)])
    per = np.concatenate([np.ones(60, dtype=np.int8), np.full(60, 2, dtype=np.int8)])
    np.savez(tmp_path / "m1.npz", segment_id=seg, period=per)
    p = c2st.pencere_devresi("m1", tmp_path, uzunluk=50, adim=10)
    assert np.array_equal(p, [1, 1, 2, 2])
    assert set(np.flatnonzero(p == 1)).isdisjoint(np.flatnonzero(p == 2))

    # Yedek yol: period 1/2 dışında ise segment sınırını koruyarak ikiye böler
    seg2 = np.repeat(np.arange(4, dtype=np.int64), 60)
    per2 = np.ones(len(seg2), dtype=np.int8)
    np.savez(tmp_path / "m2.npz", segment_id=seg2, period=per2)
    p2 = c2st.pencere_devresi("m2", tmp_path, uzunluk=50, adim=10)
    assert np.array_equal(p2, [1, 1, 1, 1, 2, 2, 2, 2])

    # Kronolojik bölme boşluk ve sıfır çakışma kontrolü
    s_tr, s_va = c2st._kronolojik_bol(100, oran=0.8, bosluk=4)
    assert s_tr.stop == 80 and s_va.start == 84 and s_va.stop == 100
    assert set(range(*s_tr.indices(100))).isdisjoint(range(*s_va.indices(100)))


def test_sentetik_ayni_ve_farkli_dagilim():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    sav_g, huc, top, mask, _, yari = _sentetik_pencere(B=600, T=30, tohum=7)
    sav_ayni, _, _, _, _, _ = _sentetik_pencere(B=600, T=30, tohum=8)

    X_g, _, sekil_idx = c2st.pencere_ozellikleri(sav_g, huc, top, mask)
    X_a, _, _ = c2st.pencere_ozellikleri(sav_ayni, huc, top, mask)

    r_hgb_ayni = c2st.hgb_c2st(X_g, X_a, yari, tohum=0, onem_hesapla=True)
    assert 0.35 <= r_hgb_ayni["auc"] <= 0.65
    assert r_hgb_ayni["onem"].shape == (X_g.shape[1],)

    r_cnn_ayni = c2st.cnn_c2st(sav_g, sav_ayni, huc, top, mask, yari, cihaz=cihaz, tohum=0)
    assert 0.35 <= r_cnn_ayni["auc"] <= 0.65

    # Konum kayması (15 m) eklenmiş sahte veri → HGB (tümü + şekil) ve CNN > 0,90
    sav_kayma = sav_g.copy()
    sav_kayma[..., 0] += 15.0

    X_k, _, _ = c2st.pencere_ozellikleri(sav_kayma, huc, top, mask)
    r_hgb_kayma = c2st.hgb_c2st(X_g, X_k, yari, tohum=0, onem_hesapla=False)
    r_sek_kayma = c2st.hgb_c2st(X_g[:, sekil_idx], X_k[:, sekil_idx], yari, tohum=0, onem_hesapla=False)
    r_cnn_kayma = c2st.cnn_c2st(sav_g, sav_kayma, huc, top, mask, yari, cihaz=cihaz, tohum=0)

    assert r_hgb_kayma["auc"] > 0.90
    assert r_sek_kayma["auc"] > 0.90
    assert r_cnn_kayma["auc"] > 0.90

    # Titreme (0,8 m) eklenmiş sahte veri → HGB (tümü) > 0,90
    rng = np.random.default_rng(9)
    sav_tit = sav_g + rng.normal(0.0, 0.8, size=sav_g.shape).astype(np.float32)
    X_t, _, _ = c2st.pencere_ozellikleri(sav_tit, huc, top, mask)
    r_hgb_tit = c2st.hgb_c2st(X_g, X_t, yari, tohum=0, onem_hesapla=False)
    assert r_hgb_tit["auc"] > 0.90


def test_gercek_vs_gercek_kontrol():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    sav, huc, top, mask, seg_id, yari = _sentetik_pencere(B=240, T=30, tohum=13)
    s = c2st.gercek_vs_gercek(sav, huc, top, mask, seg_id, yari, cihaz=cihaz, tohum=0)
    for k in ("hgb_tum_auc", "hgb_sekil_auc", "cnn_auc"):
        assert 0.35 <= s[k] <= 0.65, (k, s[k])
