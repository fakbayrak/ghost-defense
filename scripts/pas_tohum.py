"""Pas Transformer tohum değişkenliği: outputs/pas/oof_*.npz (tohum 0) + outputs/pas/t{1,2}/oof_*.npz → outputs/sonuclar/pas_tohum.csv.
Satırlar: kaynak × model × olcekli × tohum (+ 'ort_std' ve kat düzeyi Transformer − HGB log-loss karşılaştırması).
Kullanım: .venv/Scripts/python scripts/pas_tohum.py"""
import csv
from pathlib import Path

import numpy as np

from ghostdef import metrikler

KOK = Path(__file__).resolve().parents[1]
TOHUMLAR = (0, 1, 2)
M = {"log_loss": metrikler.log_loss, "brier": metrikler.brier, "roc_auc": metrikler.roc_auc, "ece": metrikler.ece}


def _oof(ad, t):
    return np.load(KOK / "outputs" / "pas" / (f"t{t}" if t else "") / f"oof_{ad}.npz")


def main():
    satirlar, kars = [], []
    for ad in ("pff", "sb", "sb_hedefsiz"):
        z = {t: _oof(ad, t) for t in TOHUMLAR}
        for ol in (0, 1):
            sfx = "_olcekli" if ol else ""
            ref = z[0]
            hgb = ref["p_hgb" + sfx]
            fark = []
            tl = {}
            for t in TOHUMLAR:
                y, p, kat = z[t]["y"], z[t]["p_transformer" + sfx], z[t]["kat"]
                assert (z[t]["satir"] == ref["satir"]).all()
                tl[t] = {n: f(p, y) for n, f in M.items()}
                satirlar.append(dict(kaynak=ad, model="transformer", olcekli=ol, tohum=t, **tl[t]))
                fark += [M["log_loss"](p[kat == k], y[kat == k]) - M["log_loss"](hgb[kat == k], y[kat == k]) for k in range(8)]
            satirlar.append(dict(kaynak=ad, model="hgb", olcekli=ol, tohum="0(det.)", **{n: f(hgb, ref["y"]) for n, f in M.items()}))
            satirlar.append(dict(kaynak=ad, model="transformer", olcekli=ol, tohum="ort_std",
                                 **{n: f"{np.mean([tl[t][n] for t in TOHUMLAR]):.4f} ± {np.std([tl[t][n] for t in TOHUMLAR], ddof=1):.4f}" for n in M}))
            fark = np.array(fark)
            sd = np.std([tl[t]["log_loss"] for t in TOHUMLAR], ddof=1)
            kars.append(dict(kaynak=ad, olcekli=ol, karsilastirma=len(fark), transformer_daha_iyi=int((fark < 0).sum()),
                             ort_fark_ll=fark.mean(), tohum_std_ll=sd, ort_fark_per_std=fark.mean() / sd if sd else np.nan))
    yol = KOK / "outputs" / "sonuclar" / "pas_tohum.csv"
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in satirlar + kars for k in r}, key=lambda k: (k not in ("kaynak", "model", "olcekli", "tohum"), k)))
        w.writeheader()
        w.writerows(satirlar + kars)
    for r in satirlar:
        if r["tohum"] == "ort_std" or r["model"] == "hgb":
            print(r)
    for r in kars:
        print(r)


if __name__ == "__main__":
    main()
