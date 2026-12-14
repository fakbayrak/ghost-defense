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


def test_kadrajda_poligon_ici():
    kare = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])
    xy = np.array([[5.0, 5], [11, 5], [np.nan, np.nan], [1, 9]])
    assert pas.kadrajda(xy, kare).tolist() == [True, False, False, True]
    assert not pas.kadrajda(xy, kare[:2]).any()                    # <3 köşe → hepsi dışarıda


def _gorunurluk_tablolari(n=3):
    """Sentetik PFF (n eşleşen + 1 eşleşmeyen) ve SB tabloları; oyuncu 0 pasör, 1 hedef, 2 kadrajda VISIBLE, 3 kadraj dışı ESTIMATED."""
    def oyuncu(xy3):
        xy = np.full((n + 1, 22, 2), np.nan)
        xy[:, :4] = xy3
        var = np.zeros((n + 1, 22), bool)
        var[:, :4] = True
        return xy, var
    xy, var = oyuncu([[10, 10], [20, 10], [5, 5], [50, 50]])
    z = lambda: np.zeros((n + 1, 22), bool)
    pff = dict(oyuncu_xy=xy, oyuncu_var=var, oyuncu_pasor=z(), oyuncu_hedef=z(), oyuncu_gorunur=z(),
               etiket=np.array([1, 0, 1, 1]), hedef_xy=np.tile([[20.0, 10.0]], (n + 1, 1)), pasor_xy=np.tile([[10.0, 10.0]], (n + 1, 1)),
               mac_id=np.array(["m"] * (n + 1)), sb_satir=np.array(list(range(n)) + [-1]))
    pff["oyuncu_pasor"][:, 0] = pff["oyuncu_hedef"][:, 1] = True
    pff["oyuncu_gorunur"][:, :3] = True
    sxy, svar = oyuncu([[10, 10], [5, 5], [20, 10], [60, 60]])
    sb = dict(oyuncu_xy=sxy[:n], oyuncu_var=svar[:n], etiket=np.array([0, 0, 0]), hedef_xy=np.tile([[99.0, 9.0]], (n, 1)),
              pff_satir=np.arange(n))
    return pff, sb


def test_gorunurluk_kosullari_ayni_satirlar_ve_eksik_oyuncu():
    pff, sb = _gorunurluk_tablolari()
    i = np.arange(3)
    kare = np.array([[0.0, 0], [30, 0], [30, 30], [0, 30]])
    kos = pas.gorunurluk_kosullari(pff, sb, i, [kare] * 3, np.zeros((3, 2)))
    assert list(kos) == ["pff_tam", "pff_kadraj", "pff_gorunur", "sb_hedefsiz", "sb_pffhedef"]
    for d, _, _ in kos.values():                                    # hepsinde aynı satır sayısı ve aynı etiket
        assert len(d["etiket"]) == 3 and (d["etiket"] == pff["etiket"][:3]).all()
    d = kos["pff_kadraj"][0]
    assert d["oyuncu_var"][:, :4].tolist() == [[True, True, True, False]] * 3 and np.isnan(d["oyuncu_xy"][0, 3]).all()
    pff["oyuncu_gorunur"][:, 1] = False                             # hedef VISIBLE değil → yine tutulur
    g = pas.gorunurluk_kosullari(pff, sb, i, [kare] * 3, np.zeros((3, 2)))["pff_gorunur"][0]
    assert g["oyuncu_var"][0, :4].tolist() == [True, True, True, False]
    assert np.allclose(kos["sb_pffhedef"][0]["hedef_xy"], [20, 10]) and np.allclose(kos["sb_hedefsiz"][0]["hedef_xy"], [99, 9])
