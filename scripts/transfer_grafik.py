"""Transfer deneyi: veri miktarı–ADE grafiği ve özet tablo (Colab L4, 3 tohum; outputs/sonuclar/ayar/*.csv'den).

A (A-ref, yalnız IDSSE) ve C (C-og, tohum başına L4 ön eğitimi + ince ayar) eğrileri: tohum başına 7 kat ortalaması →
3 tohumun ortalaması, bant = tohumlar arası std. Katlar arası std çizilmez: maç zorluğu iki koşulda ortak, asıl ölçü
eşleştirilmiş C − A farkı (21 kat × tohum çifti, alt başlık). İlk yerel tek tohum koşusu (transfer_idsse.csv) tarihçe.
B (yalnız PFF) ve D (PFF + IDSSE birlikte, 5 maç) yatay referans çizgisi. Her seri doğrudan etiketli.

Kullanım: .venv/Scripts/python scripts/transfer_grafik.py
Çıktı: outputs/sonuclar/transfer_grafik.png + konsola Markdown tablo (C − A eşleştirilmiş fark dahil).
"""
from ghostdef.grafik import tr_kaydet
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ayar_turu import C_OG, OG_ETIKET, satirlar, tablo

KLASOR = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar"
RENK = {"A": "#2a78d6", "C": "#eb6834", "B": "#1baf7a", "D": "#eda100"}   # dataviz kategorik sırası (doğrulandı)
AD = {"A": "A · yalnız IDSSE", "C": "C · PFF ön eğitim + ince ayar",
      "B": "B · yalnız PFF", "D": "D · PFF + IDSSE birlikte"}
METIN, IKINCIL, ZEMIN, IZGARA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def oku():
    """{(koşul, n): {tohum: {test_mac: ADE}}}"""
    rs, d = satirlar(), {}
    for k, et, nler in (("B", OG_ETIKET, (None,)), ("A", "A-ref", (1, 3, 5)), ("C", C_OG, (1, 3, 5)), ("D", "D", (5,))):
        for n in nler:
            v = {t: x for t in (0, 1, 2) if (x := tablo(rs, et, tohum=t, n=n, alan="ADE"))}
            if v:
                d[k, n or 0] = v
    return d


def fark(d, n):
    """C − A test ADE, aynı (tohum, kat) çiftleri."""
    return np.array([c[m] - d["A", n][t][m] for t, c in d["C", n].items() if t in d["A", n]
                     for m in c if m in d["A", n][t]])


def main():
    d = oku()
    nler = sorted({n for k, n in d if k in "AC"})
    tm = {key: np.array([np.mean(list(x.values())) for x in v.values()]) for key, v in d.items()}  # tohum ortalamaları
    ozet = {key: (m.mean(), m.std(), len(m)) for key, m in tm.items()}

    print("| Koşul | Eğitim maçı | Tohum | ADE (tohum ort ± std) | C − A (eşleştirilmiş) | C daha iyi (çift) |")
    print("|---|---|---|---|---|---|")
    for (k, n), (m, s, c) in sorted(ozet.items(), key=lambda x: ("BACD".index(x[0][0]), x[0][1])):
        fs = " | "
        if k == "C" and ("A", n) in d:
            f = fark(d, n)
            fs = f"{f.mean():+.2f} ± {f.std():.2f} | {(f < 0).sum()}/{len(f)}"
        print(f"| {k} | {n if k != 'B' else '—'} | {c} | {m:.2f} ± {s:.2f} | {fs} |")

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": IZGARA, "axes.labelcolor": IKINCIL,
                         "xtick.color": IKINCIL, "ytick.color": IKINCIL})
    fig, ax = plt.subplots(figsize=(8, 5.6), facecolor=ZEMIN)
    ax.set_facecolor(ZEMIN)
    for k in ("A", "C"):
        m = np.array([ozet[k, n][0] for n in nler])
        s = np.array([ozet[k, n][1] for n in nler])
        ax.fill_between(nler, m - s, m + s, color=RENK[k], alpha=0.18, linewidth=0, zorder=2)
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
    farklar = {n: fark(d, n) for n in nler if ("A", n) in d and ("C", n) in d}
    alt = " · ".join(f"{n} maç {f.mean():+.2f} m ({(f < 0).sum()}/{len(f)})" for n, f in farklar.items())
    tum = [v[0] for v in ozet.values()]
    ax.set_ylim(min(tum) - 0.1, max(tum) + 0.1)
    ax.set_title("Transfer: PFF ön eğitimi az temiz veride daha çok kazandırıyor\n"
                 "IDSSE, 7 kat × 3 tohum (Colab L4), kurulum A (hayalet), Transformer; bant = tohum std\n"
                 "C − A, eşleştirilmiş (parantezde C'nin daha iyi olduğu kat × tohum çifti):\n"
                 f"{alt}",
                 loc="left", color=METIN, fontsize=11)
    ax.grid(axis="y", color=IZGARA, linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    yol = KLASOR / "transfer_grafik.png"
    tr_kaydet(fig, yol, dpi=150, facecolor=ZEMIN)
    print(f"\nŞekil: {yol}")


if __name__ == "__main__":
    main()
