"""Korner / ortalanan serbest vuruş verisi (plan 2026-12-17-korner-duran-top, K0-K1) → data/processed/korner/{pff,idsse}.npz
+ outputs/sonuclar/korner_veri_sayim.csv. GPU yok. Kullanım: .venv/Scripts/python scripts/korner_veri.py [--idsse] [--pff]"""
import argparse
import csv
import json
from collections import Counter

import numpy as np

from ghostdef.data import idsse, korner, pff

SONUC = korner.KOK.parents[2] / "outputs" / "sonuclar"


def ozet(ad, T, sayac) -> list:
    sat = []
    for tur, tad in ((0, "korner"), (1, "serbest_orta")):
        k = T["tur"] == tur
        dv, dg = T["d_var"][k], T["d_gorunur"][k] & T["d_var"][k]
        sat.append(dict(kaynak=ad, tur=tad, satir=int(k.sum()), kisa=int(T["kisa"][k].sum()),
                        savunma_var_ort=round(float(dv.sum(1).mean()), 2), savunma_gorunur=round(float(dg.sum() / dv.sum()), 3),
                        hucum_gorunur=round(float((T["a_gorunur"][k] & T["a_var"][k]).sum() / T["a_var"][k].sum()), 3),
                        olay_sayisi=int(sayac.get("korner" if tur == 0 else "serbest_orta", 0))))
    return sat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pff", action="store_true")
    ap.add_argument("--idsse", action="store_true")
    a = ap.parse_args()
    hepsi = not (a.pff or a.idsse)
    korner.KOK.mkdir(parents=True, exist_ok=True)
    satirlar = []
    if a.pff or hepsi:
        parc, top = [], Counter()
        for m in pff.maclar():
            T, s = korner.pff_vuruslari(m)
            parc.append(T)
            top.update(s)
        T = korner.birlestir(parc)
        np.savez_compressed(korner.KOK / "pff.npz", **T)
        print("PFF sayaç:", dict(top))
        satirlar += ozet("pff", T, top)
    if a.idsse or hepsi:
        parc, top, sapma = [], Counter(), []
        for m in idsse.MACLAR:
            T, s = korner.idsse_vuruslari(m)
            sapma += s.pop("sapma")
            parc.append(T)
            top.update(s)
            print(m, s, flush=True)
        T = korner.birlestir(parc)
        np.savez_compressed(korner.KOK / "idsse.npz", **T)
        sp = np.array(sapma)
        print("IDSSE sayaç:", dict(top), f"vuruş-damga: medyan {np.median(sp):.2f} s, p10/p90 {np.percentile(sp, 10):.2f}/{np.percentile(sp, 90):.2f}")
        satirlar += ozet("idsse", T, top)
    if satirlar:
        yol = SONUC / "korner_veri_sayim.csv"
        eski = list(csv.DictReader(open(yol, encoding="utf-8"))) if yol.exists() else []
        yeni_k = {s["kaynak"] for s in satirlar}
        satirlar = [r for r in eski if r["kaynak"] not in yeni_k] + satirlar
        with open(yol, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
            w.writeheader()
            w.writerows(satirlar)
        print(yol)


if __name__ == "__main__":
    main()
