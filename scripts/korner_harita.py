"""Korner K4: IDSSE test kornerleri için gerçek / hayalet savunma mini haritası (CPU; plan 2026-12-17-korner-duran-top).
Kat modeli agirlik_{model}_kat{k}.pt (IDSSE test); çıktı outputs/sonuclar/korner_harita_*.png. Kullanım: python scripts/korner_harita.py [--kat 0] [--n 4]"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mplsoccer import Pitch
from scipy.optimize import linear_sum_assignment

import korner_ortak as ko


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kat", type=int, default=0)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    P, I, _ = ko.veri_yukle()
    tr, df = (ko.MODELLER[m]() for m in ("transformer", "difuzyon"))
    tr.load_state_dict(torch.load(ko.CIKTI / f"agirlik_transformer_kat{a.kat}.pt", map_location="cpu"))
    df.load_state_dict(torch.load(ko.CIKTI / f"agirlik_difuzyon_kat{a.kat}.pt", map_location="cpu"))
    idx = np.flatnonzero(I["tur"] == 0)[::max(1, (I["tur"] == 0).sum() // a.n)][:a.n]
    D = ko.altkume(I, idx)
    ht, hd = tr.uret(D, "cpu")[:, 0], df.uret(D, "cpu", K=1, tohum=0)[:, 0]
    pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, half=True, line_color="#888", pitch_color="#fafafa")
    fig, ax = plt.subplots(1, a.n, figsize=(4.2 * a.n, 4.6))
    for j, i in enumerate(idx):
        pitch.draw(ax=ax[j])
        h = D["a"][j] * ko.OLCEK
        m = D["a_m"][j]
        ax[j].scatter(*h[m].T, c="#d62728", s=60, label="hücum")
        g = D["y"][j][D["y_m"][j]]
        ax[j].scatter(*g.T, c="#1f77b4", s=60, label="gerçek savunma")
        for tah, ad, renk, mk in ((ht[j], "Transformer", "#2ca02c", "x"), (hd[j], "difüzyon", "#ff7f0e", "+")):
            ax[j].scatter(*tah.T, c=renk, s=70, marker=mk, label=f"hayalet {ad}")
            c = np.linalg.norm(g[:, None] - tah[None], axis=-1)
            r, s = linear_sum_assignment(c)
            for ri, si in zip(r, s):
                ax[j].plot([g[ri, 0], tah[si, 0]], [g[ri, 1], tah[si, 1]], c=renk, lw=0.6, alpha=0.6)
        ax[j].set_title(f"IDSSE korner {i} (kat {a.kat})", fontsize=9)
    ax[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    yol = ko.SONUC / f"korner_harita_kat{a.kat}.png"
    fig.savefig(yol, dpi=130)
    print(yol)


if __name__ == "__main__":
    main()
