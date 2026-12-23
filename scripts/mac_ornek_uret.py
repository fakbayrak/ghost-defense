"""Maç modu oynatıcısı (web3d/mac.html) için şemaya uyan SAHTE veri üretir (gerçek veri: scripts/mac_aktar.py).

3 segment (savunan takım 1 → 0 → 1, 2. segment sonrası devre), 24 oyuncu, bir oyuncu değişikliği (10 → 11),
hayalet yalnız savunan takımda, uç kareler NaN. Şema v2 (varsayılan): segmentler arası ölü top aralıkları (oyuncu + top hareket eder, hayalet yok),
`canli` [n] ve `hayalet_hucum` [n,P,2] (canlı karede hücum takımının topsuz oyuncuları; diğerleri NaN). `--surum 1`: eski şema.
Çıktı: outputs/mac3d_ornek/ornek.{json,bin}.
Kullanım: python scripts/mac_ornek_uret.py [--kare-carpan 1] [--surum 2]   (çarpan 150 → ~57 bin kare: performans denemesi)
"""
import argparse
import json
from pathlib import Path

import numpy as np

HZ = 10
ROLLER = ["TW", "IVL", "IVR", "LV", "RV", "DM", "ZM", "ZM", "LA", "RA", "STZ", "ZO"]
DIZILIS = np.array([[.06, .5], [.2, .35], [.2, .65], [.22, .12], [.22, .88], [.35, .5], [.45, .3], [.45, .7], [.6, .15], [.6, .85], [.7, .5], [.55, .5]])  # 12. satır yedek


def uret(carpan: int, surum: int = 2):
    rng = np.random.default_rng(7)
    kisa = [(240, 0, 1, 1), (140, 1, 0, 1), (220, 2, 1, 2)]  # (kare, no, savunan, period)
    segm, bas, parca = [], 0, []  # parca: (bas, son, canlı mı); v2'de her canlı segmentin önünde ölü top aralığı
    for k in range(carpan):
        for uz, no, sav, per in kisa:
            if surum >= 2:
                parca.append((bas, bas + 70, False)); bas += 70
            segm.append(dict(no=len(segm), bas=bas, son=bas + uz, period=per, savunan=sav))
            parca.append((bas, bas + uz, True)); bas += uz
    if surum >= 2:
        parca.append((bas, bas + 50, False)); bas += 50
    n = bas
    P = 24
    t = np.zeros(n, np.float32); period = np.zeros(n, np.float32)
    xy = np.full((n, P, 2), np.nan, np.float32); hay = np.full((n, P, 2), np.nan, np.float32); top = np.zeros((n, 3), np.float32)
    huc = np.full((n, P, 2), np.nan, np.float32); canli = np.zeros(n, np.float32)
    per_segm = {s["bas"]: s for s in segm}
    for a, b, canl in parca if surum >= 2 else [(s["bas"], s["son"], True) for s in segm]:
        s = per_segm[a] if canl else dict(no=0, savunan=1, period=segm[0]["period"] if a == 0 else next((q["period"] for q in segm if q["bas"] >= b), segm[-1]["period"]))
        if canl: canli[a:b] = 1
        fr = np.arange(b - a)
        t[a:b] = (fr + a) / HZ + (0 if s["period"] == 1 else 2700); period[a:b] = s["period"]
        ph = rng.uniform(0, 6.28, (P, 2)); faz = fr[:, None] * 0.05
        for p in range(P):
            takim, i = divmod(p, 12)
            if takim == 0 and i == 10 and a >= 380: continue  # 10 çıkar
            if takim == 0 and i == 11 and a < 380: continue                                            # 11 girer
            bx, by = DIZILIS[i]
            x = (bx if takim == 0 else 1 - bx) * 105 * .8 + 10 + 4 * np.sin(faz[:, 0] + ph[p, 0])
            y = by * 60 + 4 + 5 * np.sin(faz[:, 0] * 1.3 + ph[p, 1])
            xy[a:b, p, 0] = x; xy[a:b, p, 1] = y
        # top: 1. oyuncudan 2.'ye kısa pas zinciri
        tx = 52.5 + 25 * np.sin(fr * 0.04 + s["no"]); ty = 34 + 18 * np.sin(fr * 0.07)
        top[a:b, 0] = tx; top[a:b, 1] = ty; top[a:b, 2] = 0.11 + 1.5 * np.abs(np.sin(fr * 0.15)) ** 3
        # hayalet: savunan takımın gerçek konumuna yumuşak kayma
        if not canl:
            continue
        for i in range(1, 11):  # üretilen hücum: hücum takımının topsuz oyuncuları (10. oyuncu topa sahip sayılır)
            p = (1 - s["savunan"]) * 12 + i
            if np.isnan(xy[a:b, p, 0]).any() or i == 10: continue
            huc[a + 5:b - 5, p] = xy[a + 5:b - 5, p] + np.stack([-4 * np.cos(fr[5:b - a - 5] * .05 + i), 3 * np.sin(fr[5:b - a - 5] * .04 + i)], -1)
        for i in range(12):
            p = s["savunan"] * 12 + i
            if np.isnan(xy[a:b, p, 0]).any(): continue
            hay[a + 5:b - 5, p] = xy[a + 5:b - 5, p] + np.stack([3 * np.sin(fr[5:b - a - 5] * .06 + i), 2 * np.cos(fr[5:b - a - 5] * .05 + i)], -1)
    oyuncular = []
    for p in range(P):
        takim, i = divmod(p, 12)
        oyuncular.append(dict(id=f"S{takim}O{i}", takim=takim, rol=ROLLER[i], no=(i + 1 if takim == 0 else None)))
    meta = dict(mac="ORNEK", hz=HZ, saha=[105, 68], n=int(n), t_birim="s", takimlar=[dict(takim=0, ad="Ev Takımı"), dict(takim=1, ad="Deplasman Takımı")],
                oyuncular=oyuncular, segmentler=segm)
    alan = dict(t=t, period=period, xy=xy, top=top, hayalet=hay)
    if surum >= 2:
        meta["surum"] = 2; alan.update(canli=canli, hayalet_hucum=huc)
    return meta, alan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kare-carpan", type=int, default=1); ap.add_argument("--surum", type=int, default=2, choices=[1, 2])
    ap.add_argument("--cikti", default="outputs/mac3d_ornek"); ap.add_argument("--ad", default="ornek")
    a = ap.parse_args()
    meta, alan = uret(a.kare_carpan, a.surum)
    ikili, ofset, bloklar = {}, 0, []
    for ad in [k for k in ["t", "period", "xy", "top", "hayalet", "canli", "hayalet_hucum"] if k in alan]:
        d = np.ascontiguousarray(alan[ad], dtype="<f4")
        ikili[ad] = dict(ofset=ofset, sekil=list(d.shape)); ofset += d.nbytes; bloklar.append(d.tobytes())
    meta["ikili"] = ikili
    kl = Path(a.cikti); kl.mkdir(parents=True, exist_ok=True)
    (kl / f"{a.ad}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (kl / f"{a.ad}.bin").write_bytes(b"".join(bloklar))
    print(f"{kl / a.ad}.json/.bin  n={meta['n']}  P=24  segment={len(meta['segmentler'])}")


if __name__ == "__main__":
    main()
