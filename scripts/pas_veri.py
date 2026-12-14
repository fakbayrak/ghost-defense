"""Pas isabet modeli verisi (plan 2026-12-14-pas-modeli, adım 1): PFF + SB açık oyun pasları → data/processed/pas/.

Kullanım:
    .venv/Scripts/python scripts/pas_veri.py            # 64 maç → pff.npz, sb.npz + sayılar
    .venv/Scripts/python scripts/pas_veri.py --tani-a 3840 3850 10510   # anlık görüntü ↔ tracking karşılaştırması
"""
import argparse
import bz2
import json
import re

import numpy as np

from ghostdef.data import pas, pff, pff_sb, statsbomb


def uret() -> None:
    esleme = pff_sb.mac_eslestir()
    pff_l, sb_l, sayac_p, sayac_s = [], [], {}, {}
    for m in esleme:
        p, sp = pas.pff_paslari(m["pff_id"])
        s, ss = pas.sb_paslari(m["sb_id"], m["sb_takim_pff"])
        pff_l.append(p)
        sb_l.append(s)
        for k, v in sp.items():
            sayac_p[k] = sayac_p.get(k, 0) + v
        for k, v in ss.items():
            sayac_s[k] = sayac_s.get(k, 0) + v
        print(f"{m['pff_id']}: PFF {sp['acik_oyun_pas']} SB {ss['acik_oyun_pas']}", flush=True)
    pff_t, sb_t = pas.birlestir(pff_l), pas.birlestir(sb_l)
    bilgi = pas.esle(pff_t, sb_t, esleme)
    print("PFF sayaç:", sayac_p)
    print("SB sayaç:", sayac_s)
    n_p, n_s = len(pff_t["etiket"]), len(sb_t["etiket"])
    es = int((pff_t["sb_satir"] >= 0).sum())
    print(f"açık oyun pas: PFF {n_p} (başarı %{100 * pff_t['etiket'].mean():.1f}), SB {n_s} (başarı %{100 * sb_t['etiket'].mean():.1f})")
    print(f"eşleşen: {es} (PFF'nin %{100 * es / n_p:.1f}, SB'nin %{100 * es / n_s:.1f}); pasör uzaklığı medyan "
          f"{np.median(bilgi['uzaklik']):.2f} m, p90 {np.percentile(bilgi['uzaklik'], 90):.2f} m")
    dl = np.array([v for d in bilgi["delta"].values() for v in d.values()])
    print(f"delta (dönem başına) medyan {np.median(dl):.2f} s, aralık [{dl.min():.2f}, {dl.max():.2f}]")
    print("pas.npz yazıldı:", pas.kaydet(pff_t, "pff"), pas.kaydet(sb_t, "sb"))
    tani(pff_t, sb_t, esleme)


def tani(pff_t: dict, sb_t: dict, esleme: list) -> None:
    """Tanılar (b)–(e): pasör–top uzaklığı, hedefsiz oran, etiket dağılımı, eşleşen pasör farkı, duyarlılık."""
    d = np.linalg.norm(pff_t["pasor_xy"] - pff_t["top_xyz"][:, :2], axis=1)
    ok = np.isfinite(d)
    print(f"(b) pasör–top uzaklığı (n={ok.sum()}, topsuz {(~ok).sum()}): medyan {np.median(d[ok]):.2f}, "
          f"p90 {np.percentile(d[ok], 90):.2f}, p99 {np.percentile(d[ok], 99):.2f}, >3 m %{100 * (d[ok] > 3).mean():.1f}")
    print(f"(c) hedef bulunamayan PFF pas: %{100 * np.isnan(pff_t['hedef_xy'][:, 0]).mean():.2f} "
          f"(targetPlayerId yok {(pff_t['hedef_id'] < 0).sum()}, anlık görüntüde yok "
          f"{((pff_t['hedef_id'] >= 0) & np.isnan(pff_t['hedef_xy'][:, 0])).sum()})")
    for ad, t in (("PFF", pff_t), ("SB", sb_t)):
        print(f"(d) {ad}: n={len(t['etiket'])}, başarı {int(t['etiket'].sum())}, başarısız {int((1 - t['etiket']).sum())}")
    m = pff_t["sb_satir"] >= 0
    i = np.flatnonzero(m)
    fark = sb_t["pasor_xy"][pff_t["sb_satir"][i]] - pff_t["pasor_xy"][i]       # SB − PFF, hücum yönü +x
    print(f"(e) eşleşen {m.sum()}: pasör farkı medyan norm {np.median(np.linalg.norm(fark, axis=1)):.2f} m, "
          f"ortalama vektör (dx, dy) = ({fark[:, 0].mean():+.2f}, {fark[:, 1].mean():+.2f}), "
          f"medyan ({np.median(fark[:, 0]):+.2f}, {np.median(fark[:, 1]):+.2f})")
    ek = int((pff_t["etiket"][i] != sb_t["etiket"][pff_t["sb_satir"][i]]).sum())
    print(f"    etiket uyuşmazlığı: {ek} (%{100 * ek / len(i):.1f}); SB 360'ı olmayan SB pas ayrıca atıldı")
    u = pff_t["eslesme_uzaklik"][m]
    print(f"    eslesme_uzaklik: medyan {np.median(u):.2f}, p90 {np.percentile(u, 90):.2f}, >10 m %{100 * (u > 10).mean():.1f}")
    g, b = pff_t["oyuncu_gorunur"][np.arange(len(m)), np.argmax(pff_t["oyuncu_pasor"], 1)], pff_t["etiket"]
    print(f"    pasör VISIBLE: eşleşen %{100 * g[m].mean():.1f}, eşleşmeyen %{100 * g[~m].mean():.1f}; "
          f"başarı: eşleşen %{100 * b[m].mean():.1f}, eşleşmeyen %{100 * b[~m].mean():.1f}")
    for pen in (0.25, 0.5, 1.0):                      # duyarlılık: zaman penceresine göre eşleşen sayısı
        p2 = {**pff_t, "sb_satir": np.full(len(pff_t["etiket"]), -1), "eslesme_uzaklik": np.full(len(pff_t["etiket"]), np.nan)}
        s2 = {**sb_t, "pff_satir": np.full(len(sb_t["etiket"]), -1), "eslesme_uzaklik": np.full(len(sb_t["etiket"]), np.nan)}
        pas.esle(p2, s2, esleme, pencere=pen)
        print(f"    pencere {pen} s: eşleşen {int((p2['sb_satir'] >= 0).sum())}")


def tani_a(maclar: list[str], ornek: int = 150) -> None:
    """(a) Olay anlık görüntüsü ↔ tracking karesi: olay zamanında (eventTime ya da startTime) tracking konumları."""
    rng = np.random.default_rng(0)
    for mid in maclar:
        olaylar = json.loads((pff.KOK / "Event Data" / f"{mid}.json").read_text(encoding="utf-8"))
        ofset = {e["gameEvents"]["period"]: e["startTime"] for e in reversed(olaylar)
                 if e["gameEvents"]["gameEventType"] in pas.KICKOFF}
        pa = [e for e in olaylar if (e.get("possessionEvents") or {}).get("possessionEventType") == "PA"
              and e["gameEvents"]["setpieceType"] == "O" and e["gameEvents"]["period"] in (1, 2)]
        sec = [pa[i] for i in rng.choice(len(pa), min(ornek, len(pa)), replace=False)]
        hedef = {"eventTime": np.array([e["eventTime"] for e in sec]), "startTime": np.array([e["startTime"] for e in sec])}
        tum = np.sort(np.concatenate(list(hedef.values())))
        en_iyi = {}                                          # hedef zaman → (|fark|, kare)
        rx = re.compile(r'"videoTimeMs":\s*([0-9.]+)')
        with bz2.open(pff.KOK / "Tracking Data" / f"{mid}.jsonl.bz2", "rt", encoding="utf-8") as fh:
            for satir in fh:
                mm = rx.search(satir[:400])
                if not mm:
                    continue
                vt = float(mm.group(1)) / 1000
                j = np.searchsorted(tum, vt)
                for k in (j - 1, j):
                    if 0 <= k < len(tum) and abs(tum[k] - vt) <= 1 / 29.97 / 2 + 1e-6:
                        if tum[k] not in en_iyi or abs(tum[k] - vt) < en_iyi[tum[k]][0]:
                            en_iyi[tum[k]] = (abs(tum[k] - vt), json.loads(satir))
        for ad, tz in hedef.items():
            sonuc = {"ham": [], "yumusak": []}
            top_f, pet = [], []
            for e, z in zip(sec, tz):
                if z not in en_iyi:
                    continue
                f = en_iyi[z][1]
                pet.append(f["periodElapsedTime"] - (e["eventTime"] - ofset[e["gameEvents"]["period"]]))
                for ek, anah in (("", "ham"), ("Smoothed", "yumusak")):
                    for alan, snap in ((f"homePlayers{ek}", e["homePlayers"]), (f"awayPlayers{ek}", e["awayPlayers"])):
                        tr = {int(p["jerseyNum"]): p for p in f.get(alan) or []}
                        for p in snap:
                            q = tr.get(int(p["jerseyNum"]))
                            if q and q.get("x") is not None and p.get("x") is not None:
                                sonuc[anah].append(np.hypot(p["x"] - q["x"], p["y"] - q["y"]))
                b, bt = (e["ball"] or [{}])[0], (f.get("balls") or [{}])[0]
                if b.get("x") is not None and bt.get("x") is not None:
                    top_f.append(np.hypot(b["x"] - bt["x"], b["y"] - bt["y"]))
            r = {k: np.array(v) for k, v in sonuc.items()}
            print(f"(a) {mid} {ad}: kare bulunan {len(pet)}/{len(sec)}; oyuncu farkı ham medyan {np.median(r['ham']):.3f} "
                  f"(sıfıra yakın %{100 * (r['ham'] < 0.01).mean():.0f}), yumuşak medyan {np.median(r['yumusak']):.3f}; "
                  f"top farkı medyan {np.median(top_f):.3f}; periodElapsedTime − (eventTime−ofset) medyan {np.median(pet):+.3f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tani-a", nargs="*")
    a = ap.parse_args()
    if a.tani_a:
        tani_a(a.tani_a)
    else:
        uret()
