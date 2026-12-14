"""Pas verisi: yön normalizasyonu, etiket eşlemesi, PFF–SB pas eşlemesi (sentetik)."""
import numpy as np

from ghostdef.data import pas


def test_pff_metre_ve_yon_cevirme():
    xy = pas.pff_metre([-52.5, 0.0], [-34.0, 34.0])
    assert np.allclose(xy, [[0, 0], [52.5, 68.0]])
    assert np.allclose(pas.pff_metre(0.0, 0.0, 100.0, 60.0), [52.5, 34.0])      # 100×60 saha 105×68'e ölçeklenir
    # sola hücum eden pas: 180° dönüş; sağa hücum eden aynen kalır, gelen dizi değişmez
    g = np.array([[[10.0, 20.0]], [[10.0, 20.0]]])
    out = pas.hucum_saga(g, np.array([[True], [False]]))
    assert np.allclose(out[0], [95.0, 48.0]) and np.allclose(out[1], [10.0, 20.0])
    assert np.allclose(g[0], [[10.0, 20.0]])


def test_etiket_esleme():
    assert [pas.etiket_pff(k) for k in "CDBOSIG"] == [1, 0, 0, 0, -1, -1, -1]
    assert pas.etiket_pff(None) == -1
    assert [pas.etiket_sb(k) for k in (None, "Incomplete", "Out", "Pass Offside", "Unknown", "Injury Clearance")] \
        == [1, 0, 0, 0, -1, -1]


def _sentetik(rng, n=40):
    """PFF listesi: 2 dönem, 2 takım; SB listesi: aynı paslar δ=-2 s kaymış, 1 m gürültü, bazıları eksik."""
    period = np.repeat([1, 2], n // 2)
    takim = np.tile([0, 1], n // 2)
    t = np.sort(rng.uniform(0, 2400, n))             # seyrek: ±1 s içinde başka pas yok
    xy = rng.uniform([10, 10], [95, 58], (n, 2))
    return period, t, xy, takim


def test_eslestir_delta_ve_eksik_pas():
    rng = np.random.default_rng(1)
    pa, ta, xa, ka = _sentetik(rng)
    keep = np.ones(len(ta), bool)
    keep[::5] = False                                 # SB'de eksik paslar
    pb, tb, xb, kb = pa[keep], ta[keep] - 2.0, xa[keep] + rng.normal(0, 0.5, (keep.sum(), 2)), ka[keep]
    ia, ib, d, delta = pas.eslestir(pa, ta, xa, ka, pb, tb, xb, kb)
    assert all(abs(v + 2.0) <= 0.5 for v in delta.values()) or all(abs(v - 2.0) <= 0.5 for v in delta.values())
    assert len(ia) == keep.sum() and np.array_equal(np.flatnonzero(keep)[ib], ia)   # doğru çiftler
    assert d.max() < 3.0


def test_eslestir_takim_zaman_kapisi_ve_uzaklik():
    ta = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])      # 4–6: δ'yı sabitleyen temiz çiftler
    xa = np.array([[20.0, 30.0], [40.0, 30.0], [60.0, 30.0], [80.0, 30.0], [30, 10], [50, 10], [70, 10]])
    p, k = np.ones(7, int), np.zeros(7, int)
    kb = np.array([1, 0, 0, 0, 0, 0, 0])                # ilki başka takım → eşleşmez
    tb = ta + np.array([0, 0.9, 0.1, 0.0, 0, 0, 0])     # ikincisi 0,9 s kaymış → pencere dışı
    xb = xa + np.array([[0, 0], [0, 0], [30.0, 0], [0, 0.5], [0, 0], [0, 0], [0, 0]])   # üçüncü 30 m uzak ama eşleşir
    ia, ib, d, _ = pas.eslestir(p, ta, xa, k, p, tb, xb, kb)
    assert list(ia) == [2, 3, 4, 5, 6] and list(ib) == [2, 3, 4, 5, 6] and np.allclose(d, [30.0, 0.5, 0, 0, 0])


def test_pff_orta_alanlari(tmp_path):
    """CR olayı: etiket crossOutcomeType'tan, pasör crosserPlayerId'den, ortada bayrağı True."""
    import json
    oy = lambda base: [{"jerseyNum": i, "playerId": base + i, "x": float(i), "y": 0.0, "visibility": "VISIBLE",
                        "confidence": "HIGH", "positionGroupType": "CM"} for i in range(11)]
    def olay(tur, **pe):
        return {"startTime": 10.0, "eventTime": 12.0, "possessionEventId": 1,
                "gameEvents": {"gameEventType": "OTB", "period": 1, "setpieceType": "O", "homeTeam": True},
                "possessionEvents": {"possessionEventType": tur, "ballHeightType": "A", "bodyType": "R", **pe},
                "stadiumMetadata": {"pitchLength": 105.0, "pitchWidth": 68.0, "teamAttackingDirection": "R"},
                "homePlayers": oy(100), "awayPlayers": oy(200), "ball": [{"x": 1.0, "y": 0.0, "z": 0.0, "visibility": "VISIBLE"}]}
    ko = olay("PA"); ko["gameEvents"]["gameEventType"] = "FIRSTKICKOFF"
    ev = [ko, olay("CR", crosserPlayerId=101, targetPlayerId=105, crossOutcomeType="C", crossType="F"),
          olay("PA", passerPlayerId=102, targetPlayerId=103, passOutcomeType="D")]
    (tmp_path / "Event Data").mkdir(); (tmp_path / "Metadata").mkdir()
    (tmp_path / "Event Data" / "1.json").write_text(json.dumps(ev), encoding="utf-8")
    (tmp_path / "Metadata" / "1.json").write_text(json.dumps([{}]), encoding="utf-8")
    t, sayac = pas.pff_paslari("1", tmp_path)
    assert list(t["ortada"]) == [True, False] and list(t["etiket"]) == [1, 0] and sayac["orta"] == 1
    assert np.allclose(t["pasor_xy"][0], [1 + 52.5, 34.0]) and t["oyuncu_hedef"][0].sum() == 1
