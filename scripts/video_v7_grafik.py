"""Video Girişi V7.5 kıyas grafiği (V4 vs V7) ve kesin test özeti.

Kaynaklar (salt okunur):
  - outputs/sonuclar/video_model_ozet.csv      (V4 GSR dev & test sonuçları)
  - outputs/sonuclar/video_v7_test_ozet.csv    (V7 GSR test sonuçları)
  - outputs/sonuclar/video_v7_test_konum.csv   (V7 54 test klibi ön uç metrikleri)
  - Panel 3 V4/V5 karşılaştırma sabitleri: V4 eşleşme %44,7, konum medyanı 0,81 m,
    hız ~0,8 fps (Colab L4); V5 TRT yayın top kapsaması %20,2 vs V7 %72,1.

Kullanım: .venv/Scripts/python scripts/video_v7_grafik.py
Çıktı: outputs/sonuclar/video_v7_kiyas.png (300 dpi)
"""
from ghostdef.grafik import tr_kaydet
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
SON = KOK / "outputs" / "sonuclar"
CIKTI = SON / "video_v7_kiyas.png"

ZEMIN = "#fcfcfb"
METIN = "#111111"
IKINCIL = "#4a4a48"
IZGARA = "#e4e3df"

# Okabe-Ito uyumlu, V4 (eski) vs V7 (yeni) tutarlı renk kodlaması
RENK = {
    "v4_sablon": "#a8a8a3",
    "v4_model": "#E69F00",
    "v7_sablon": "#56B4E9",
    "v7_model": "#0072B2",
}


def tr_sayi(val: float, fmt: str = ".2f", arti: bool = False) -> str:
    s = f"{val:{'+' if arti else ''}{fmt}}"
    return s.replace(".", ",")


def _satir(df: pd.DataFrame, model: str, grup: str, kol: str) -> pd.Series:
    sub = df[(df["bolum"] == "test") & (df["model"] == model) & (df["grup"] == grup) & (df["kol"] == kol)]
    if len(sub) != 1:
        raise ValueError(f"Beklenen tek satır bulunamadı: {model}/{grup}/{kol} -> {len(sub)}")
    return sub.iloc[0]


def main() -> None:
    v4 = pd.read_csv(SON / "video_model_ozet.csv")
    v7 = pd.read_csv(SON / "video_v7_test_ozet.csv")
    kon = pd.read_csv(SON / "video_v7_test_konum.csv")
    klipler = kon[~kon["klip"].isin(["ORT", "MED"])].copy()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": IKINCIL,
        "xtick.color": METIN,
        "ytick.color": IKINCIL,
    })

    fig = plt.figure(figsize=(13.6, 8.8), facecolor=ZEMIN)
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.15, 0.92], hspace=0.42
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.22)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.34)

    # ------------------------------------------------------------------
    # Panel 1: GSR Test (54 klip) ΔortADE (m, ± kat std)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(top_gs[0])
    ax1.set_facecolor(ZEMIN)

    modeller = ["Difüzyon", "Transformer"]
    kollar = [
        ("V4 şablon", v4, "video", RENK["v4_sablon"]),
        ("V4 model (kısa)", v4, "video_model_kisa", RENK["v4_model"]),
        ("V7 şablon", v7, "v7_sablon", RENK["v7_sablon"]),
        ("V7 model (kısa)", v7, "v7_model_kisa", RENK["v7_model"]),
    ]

    x = np.arange(len(modeller))
    gen = 0.18
    ofsetler = np.linspace(-1.5 * gen, 1.5 * gen, len(kollar))

    for i, (etiket, df_k, kol_ad, renk) in enumerate(kollar):
        vals, stds = [], []
        for mod in modeller:
            r = _satir(df_k, mod, "tum", kol_ad)
            vals.append(float(r["d_ort_ade"]))
            stds.append(float(r["d_ort_ade_std"]))
        xpos = x + ofsetler[i]
        ax1.bar(
            xpos, vals, width=gen * 0.90, color=renk, edgecolor="white", linewidth=0.6,
            yerr=stds, error_kw={"elinewidth": 1.1, "capsize": 3, "ecolor": "#222222"},
            label=etiket, zorder=3,
        )
        for xp, v, s in zip(xpos, vals, stds):
            ax1.text(
                xp, v + s + 0.08, tr_sayi(v, ".2f", arti=True),
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=METIN,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Difüzyon (d3_v)", "Transformer"], fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 3.65)
    ax1.set_ylabel("ΔortADE (m, etikete göre fark; düşük iyi)", fontsize=10)
    ax1.set_title(
        "Panel 1 — GSR Test (54 klip) ΔortADE\nTüm pencereler (m, ± tohum/kat std)",
        loc="left", fontsize=11, fontweight="bold", color=METIN, pad=10,
    )
    ax1.grid(axis="y", color=IZGARA, linewidth=0.9, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.8)

    # ------------------------------------------------------------------
    # Panel 2: Gözlenen vs Doldurulan Pencereler (Difüzyon, 54 test klibi)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(top_gs[1])
    ax2.set_facecolor(ZEMIN)

    gruplar = [
        ("tum", "Tümü\n(54 klip)"),
        ("gozlenen", "Gözlenen (≥0,5)\n(V4: 36 · V7: 53 klip)"),
        ("doldurulan", "Doldurulan (<0,5)\n(V4: 54 · V7: 47 klip)"),
    ]
    x2 = np.arange(len(gruplar))
    gen2 = 0.30

    seriler2 = [
        ("V4 model (kısa)", v4, "video_model_kisa", RENK["v4_model"], -gen2 / 2),
        ("V7 model (kısa)", v7, "v7_model_kisa", RENK["v7_model"], +gen2 / 2),
    ]

    for etiket, df_k, kol_ad, renk, dx in seriler2:
        vals, stds, penc_ort = [], [], []
        for g_ad, _ in gruplar:
            r = _satir(df_k, "Difüzyon", g_ad, kol_ad)
            vals.append(float(r["d_ort_ade"]))
            stds.append(float(r["d_ort_ade_std"]))
            penc_ort.append(float(r["n_pencere"]))
        xpos = x2 + dx
        ax2.bar(
            xpos, vals, width=gen2 * 0.90, color=renk, edgecolor="white", linewidth=0.6,
            yerr=stds, error_kw={"elinewidth": 1.1, "capsize": 3, "ecolor": "#222222"},
            label=etiket, zorder=3,
        )
        for xp, v, s, npenc in zip(xpos, vals, stds, penc_ort):
            ax2.text(
                xp, v + s + 0.08, tr_sayi(v, ".2f", arti=True),
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=METIN,
            )
            ax2.text(
                xp, max(v * 0.45, 0.18), f"{tr_sayi(npenc, '.1f')}\npenc.",
                ha="center", va="center", fontsize=7.8, color="white", fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([g_et for _, g_et in gruplar], fontsize=9.5)
    ax2.set_ylim(0, 3.65)
    ax2.set_ylabel("ΔortADE (m, etikete göre fark; düşük iyi)", fontsize=10)
    ax2.set_title(
        "Panel 2 — Gözlenen vs Doldurulan Pencereler\nDifüzyon (54 test klibi; bar içi: ort. pencere/klip)",
        loc="left", fontsize=11, fontweight="bold", color=METIN, pad=10,
    )
    ax2.grid(axis="y", color=IZGARA, linewidth=0.9, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", frameon=False, fontsize=9)

    # ------------------------------------------------------------------
    # Panel 3: Ön Uç Kalite ve Hız Özeti (4 alt kart: 3a, 3b, 3c, 3d)
    # ------------------------------------------------------------------
    v7_esl_med = float(klipler["eslesme_sonra"].median()) * 100.0
    v7_kon_med = float(klipler["medyan_m_sonra"].median())
    v7_fps_med = float(klipler["efektif_fps"].median())

    kartlar = [
        {
            "baslik": "3a · Eşleşme Medyanı\n(54 test klibi)",
            "birim": "Eşleşme (%)",
            "etiketler": ["V4", "V7"],
            "degerler": [44.7, v7_esl_med],
            "metinler": ["%44,7", f"%{tr_sayi(v7_esl_med, '.1f')}"],
            "renkler": [RENK["v4_model"], RENK["v7_model"]],
            "ylim": (0, 102),
            "yon": "yüksek iyi",
        },
        {
            "baslik": "3b · Konum Medyan Hatası\n(54 test klibi)",
            "birim": "Medyan hata (m)",
            "etiketler": ["V4", "V7"],
            "degerler": [0.81, v7_kon_med],
            "metinler": ["0,81 m", f"{tr_sayi(v7_kon_med, '.2f')} m"],
            "renkler": [RENK["v4_model"], RENK["v7_model"]],
            "ylim": (0, 1.05),
            "yon": "düşük iyi",
        },
        {
            "baslik": "3c · 30 s Klip İşlem Hızı\n(L4 vs RTX 5070)",
            "birim": "Hız (fps)",
            "etiketler": ["V4\n(Colab L4)", "V7\n(RTX 5070)"],
            "degerler": [0.80, v7_fps_med],
            "metinler": ["~0,8 fps", f"{tr_sayi(v7_fps_med, '.2f')} fps"],
            "renkler": [RENK["v4_model"], RENK["v7_model"]],
            "ylim": (0, 10.6),
            "yon": "yüksek iyi",
        },
        {
            "baslik": "3d · TRT Yayın Top Kapsama\n(yayın klipleri)",
            "birim": "Top kapsaması (%)",
            "etiketler": ["V5", "V7"],
            "degerler": [20.2, 72.1],
            "metinler": ["%20,2", "%72,1"],
            "renkler": [RENK["v4_model"], RENK["v7_model"]],
            "ylim": (0, 92),
            "yon": "yüksek iyi",
        },
    ]

    for idx, k in enumerate(kartlar):
        ax = fig.add_subplot(bot_gs[idx])
        ax.set_facecolor(ZEMIN)
        xk = np.array([0, 1])
        ax.bar(
            xk, k["degerler"], width=0.52, color=k["renkler"],
            edgecolor="white", linewidth=0.6, zorder=3,
        )
        for xp, val, txt in zip(xk, k["degerler"], k["metinler"]):
            ax.text(
                xp, val + k["ylim"][1] * 0.03, txt,
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=METIN,
            )
        ax.set_xticks(xk)
        ax.set_xticklabels(k["etiketler"], fontsize=9.5, fontweight="bold")
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(*k["ylim"])
        ax.set_ylabel(f"{k['birim']} ({k['yon']})", fontsize=9)
        ax.set_title(k["baslik"], loc="left", fontsize=9.8, fontweight="bold", color=METIN, pad=8)
        ax.grid(axis="y", color=IZGARA, linewidth=0.9, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    # Panel 3 bölüm başlığı (alt satırın hemen üstünde)
    fig.text(
        0.065, 0.435, "Panel 3 — Ön Uç Kalite ve Hız Özeti (V4 / V5 vs V7)",
        fontsize=11.5, fontweight="bold", color=METIN,
    )

    fig.suptitle(
        "Video Girişi V7.5 Değerlendirmesi — Eski Ön Uç (V4/V5) vs Yeni Ön Uç (V7)",
        fontsize=13.5, fontweight="bold", color=METIN, y=0.985,
    )
    fig.text(
        0.065, 0.012,
        "Kaynak: outputs/sonuclar/video_model_ozet.csv, video_v7_test_ozet.csv, video_v7_test_konum.csv; "
        "GSR test 54 klip (30 s, 25→10 Hz), 3 tohum × 7 kat. (V5 TRT top kapsaması %20,2 → V7 %72,1.)",
        fontsize=8.3, color=IKINCIL,
    )

    fig.subplots_adjust(left=0.065, right=0.98, top=0.88, bottom=0.085)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    tr_kaydet(fig, CIKTI, dpi=300, facecolor=ZEMIN, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Grafik kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
