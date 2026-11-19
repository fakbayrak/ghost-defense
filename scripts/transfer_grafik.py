"""Transfer deneyi: veri miktarı–ADE grafiği ve özet tablo (outputs/sonuclar/transfer_idsse.csv'den).

A (yalnız IDSSE) ve C (PFF ön eğitim + ince ayar) eğrileri: eğitim maçı sayısına göre 7 kat ortalaması.
Katlar arası std bandı çizilmez: maç zorluğu iki koşulda ortak, asıl ölçü eşleştirilmiş C − A farkı (alt başlık).
B (yalnız PFF) ve D (PFF + IDSSE birlikte, 5 maç) yatay referans çizgisi. Her seri doğrudan etiketli.

Kullanım: .venv/Scripts/python scripts/transfer_grafik.py
Çıktı: outputs/sonuclar/transfer_grafik.png + konsola Markdown tablo (C − A eşleştirilmiş fark dahil).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KLASOR = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar"
RENK = {"A": "#2a78d6", "C": "#eb6834", "B": "#1baf7a", "D": "#eda100"}   # dataviz kategorik sırası (doğrulandı)
AD = {"A": "A · yalnız IDSSE", "C": "C · PFF ön eğitim + ince ayar",
      "B": "B · yalnız PFF", "D": "D · PFF + IDSSE birlikte"}
METIN, IKINCIL, ZEMIN, IZGARA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def oku():
    with open(KLASOR / "transfer_idsse.csv", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    d = {}
    for r in satirlar:
        d.setdefault((r["kosul"], int(r["mac_sayisi"])), {})[r["test_mac"]] = float(r["ADE"])
    return d


def main():
    d = oku()
    nler = sorted({n for k, n in d if k in "AC"})
    ozet = {key: (np.mean(list(v.values())), np.std(list(v.values())), len(v)) for key, v in d.items()}

    print("| Koşul | Eğitim maçı | Kat | ADE (ort ± std) | C − A (eşleştirilmiş) | C daha iyi (kat) |")
    print("|---|---|---|---|---|---|")
    for (k, n), (m, s, c) in sorted(ozet.items(), key=lambda x: ("BACD".index(x[0][0]), x[0][1])):
        fark = ""
        if k == "C" and ("A", n) in d:
            ortak = sorted(set(d["C", n]) & set(d["A", n]))
            f = np.array([d["C", n][t] - d["A", n][t] for t in ortak])
            fark = f"{f.mean():+.2f} ± {f.std():.2f} | {(f < 0).sum()}/{len(f)}"
        else:
            fark = " | "
        print(f"| {k} | {n if k != 'B' else '—'} | {c} | {m:.2f} ± {s:.2f} | {fark} |")

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": IZGARA, "axes.labelcolor": IKINCIL,
                         "xtick.color": IKINCIL, "ytick.color": IKINCIL})
    fig, ax = plt.subplots(figsize=(8, 5.6), facecolor=ZEMIN)
    ax.set_facecolor(ZEMIN)
    for k in ("A", "C"):
        m = np.array([ozet[k, n][0] for n in nler])
        ax.plot(nler, m, color=RENK[k], linewidth=2, marker="o", markersize=8,
                markeredgecolor=ZEMIN, markeredgewidth=2, label=AD[k], zorder=3)
        ax.annotate(AD[k], (nler[-1], m[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color=METIN, fontsize=10)
        for n, v in zip(nler, m):
            ax.annotate(f"{v:.2f}", (n, v), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=IKINCIL, fontsize=9)
    for k, n, x, dy in (("B", 0, nler[len(nler) // 2] + 0.2, 6), ("D", 5, nler[0], 6)):
        if (k, n) in ozet:
            v = ozet[k, n][0]
            ax.axhline(v, color=RENK[k], linewidth=2, linestyle=(0, (5, 3)), label=AD[k], zorder=2)
            ax.annotate(f"{AD[k]} ({v:.2f})", (x, v), xytext=(0, dy), textcoords="offset points",
                        color=METIN, fontsize=10)
    ax.set_xticks(nler, [f"{n} maç" for n in nler])
    ax.set_xlim(nler[0] - 0.3, nler[-1] + 2.6)
    ax.set_xlabel("İnce ayar / eğitimde kullanılan IDSSE maçı (+1 doğrulama maçı)")
    ax.set_ylabel("ADE, son 3 s (m) — düşük daha iyi")
    fark = {n: np.array([d["C", n][t] - d["A", n][t] for t in sorted(set(d["C", n]) & set(d["A", n]))])
            for n in nler if ("A", n) in d and ("C", n) in d}
    alt = " · ".join(f"{n} maç {f.mean():+.2f} m ({(f < 0).sum()}/{len(f)})" for n, f in fark.items())
    tum = [v[0] for v in ozet.values()]
    ax.set_ylim(min(tum) - 0.1, max(tum) + 0.1)
    ax.set_title("Transfer: PFF ön eğitimi az temiz veride daha çok kazandırıyor\n"
                 "IDSSE, 7 kat ortalaması, kurulum A (hayalet), Transformer\n"
                 "C − A, eşleştirilmiş (parantezde C'nin daha iyi olduğu kat sayısı):\n"
                 f"{alt}",
                 loc="left", color=METIN, fontsize=11)
    ax.grid(axis="y", color=IZGARA, linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    yol = KLASOR / "transfer_grafik.png"
    fig.savefig(yol, dpi=150, facecolor=ZEMIN)
    print(f"\nŞekil: {yol}")


if __name__ == "__main__":
    main()
