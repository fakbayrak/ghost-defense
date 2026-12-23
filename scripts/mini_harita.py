"""Ortak format bir segmenti 2D mini harita animasyonuna çevirir (hücum soldan sağa).

Kullanım:
    .venv/Scripts/python scripts/mini_harita.py J03WMX            # 15–25 s'lik en ileri giden segment
    .venv/Scripts/python scripts/mini_harita.py J03WMX --segment 42
    .venv/Scripts/python scripts/mini_harita.py 3840 --kaynak pff   # tahmin konumlar içi boş
Çıktı: outputs/mini_harita/<maç>_seg<no>.gif (ffmpeg varsa .mp4 de).
Hayalet katmanı: ciz(..., hayalet=[N, 11, 2]) verildiğinde (savunma yuvalarıyla aynı sırada) hayalet içi boş
çizilir, gerçek savunmacıyla arası ince çizgiyle bağlanır, köşede anlık ortalama sapma yazılır
(bkz. scripts/hayalet_harita.py).
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from mplsoccer import Pitch

from ghostdef.grafik import tr_kaydet

KOK = Path(__file__).resolve().parents[1]
HUCUM, SAVUNMA, TOP_R, HAYALET, URETILEN = "#d1495b", "#00798c", "#f2f2f2", "#8fd3e0", "#f2c14e"


def segment_sec(d, min_s=15.0, maks_s=25.0) -> int:
    """Uzunluğu aralıkta olan ve topun en çok ileri gittiği segment."""
    seg, hz, x = d["segment_id"], float(d["hz"]), d["pos"][:, 22, 0]
    en_iyi, puan = 0, -np.inf
    for s in np.unique(seg):
        k = seg == s
        if min_s * hz <= k.sum() <= maks_s * hz and x[k].max() - x[k][0] > puan:
            en_iyi, puan = int(s), x[k].max() - x[k][0]
    return en_iyi


def ciz(d, s: int, cikis: Path, hayalet=None, ornekler=None, ortak=None, nokta=None, kare_no=None, figsize=(10, 6.8), olcek=1.0, dpi=300, font=None) -> list:
    """`ortak` = (h [N,22,2], uretilen [N,22] bool) (tepki veren hücum): üretilen hücumcunun gerçek konumu soluk, üretimi altın renk;
    `nokta` [2]: işaretlenecek boşluk noktası (E4).
    `kare_no` verilirse animasyon yerine tek kare `cikis`.png (olarak, `figsize` inç, `dpi`) çizilir; `olcek` işaret boyutlarını ölçekler, `font` yazı boyutu (tek karede başlık çizilmez)."""
    k = d["segment_id"] == s
    pos, mask, z = d["pos"][k], d["mask"][k], d["top_z"][k]
    # Görünür = dolu daire; tahmin (PFF ESTIMATED) = takım renginde içi boş daire.
    gor = d["gorunur"][k] if "gorunur" in d else mask
    tahmin = mask & ~gor
    t, hz = d["t"][k], float(d["hz"])
    pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68,
                  pitch_color="#22312b", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=figsize)
    h = ax.scatter([], [], s=140 * olcek, c=HUCUM, edgecolors="white", zorder=3, label="Hücum")
    v = ax.scatter([], [], s=140 * olcek, c=SAVUNMA, edgecolors="white", zorder=3, label="Savunma")
    th = ax.scatter([], [], s=140 * olcek, facecolors="none", edgecolors=HUCUM, linewidths=2 * olcek, zorder=3)
    tv = ax.scatter([], [], s=140 * olcek, facecolors="none", edgecolors=SAVUNMA, linewidths=2 * olcek, zorder=3)
    if tahmin[:, :22].any():
        ax.scatter([], [], s=140 * olcek, facecolors="none", edgecolors="#888888", linewidths=2 * olcek, label="Tahmin")
    if ortak is not None:
        hf = ax.scatter([], [], s=140 * olcek, c=HUCUM, alpha=0.25, edgecolors="white", zorder=2, label="Gerçek hücum (üretilen)")
        hu = ax.scatter([], [], s=140 * olcek, c=URETILEN, edgecolors="white", zorder=3, label="Üretilen hücum")
    if nokta is not None:
        ax.scatter([nokta[0]], [nokta[1]], s=220 * olcek, marker="X", c="yellow", edgecolors="black", zorder=4, label="Boşluk noktası")
    g = ax.scatter([], [], s=140 * olcek, facecolors="none", edgecolors=HAYALET, linestyles="--",
                   zorder=2, label="Hayalet") if hayalet is not None else None
    og = ax.scatter([], [], s=14 * olcek, c=HAYALET, alpha=0.5, zorder=2, label="Örnekler") if ornekler is not None else None
    fark = LineCollection([], colors=HAYALET, linewidths=1, alpha=0.7, zorder=1)
    ax.add_collection(fark)
    sapma = ax.text(1, 1, "", color="white", fontsize=font or 11, ha="left", va="bottom", zorder=5)
    b = ax.scatter([], [], s=50 * olcek, c=TOP_R, edgecolors="black", zorder=4)
    baslik = ax.set_title("", color="black")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08 if font is None else 1.07), ncol=4, frameon=False, fontsize=font)

    def kare(i):
        if ortak is not None:
            uh = ortak[1][i, :11] & mask[i, :11]
            h.set_offsets(pos[i, :11][gor[i, :11] & ~uh])
            hf.set_offsets(pos[i, :11][uh])
            hu.set_offsets(ortak[0][i, :11][uh])
        else:
            h.set_offsets(pos[i, :11][gor[i, :11]])
        v.set_offsets(pos[i, 11:22][gor[i, 11:22]])
        th.set_offsets(pos[i, :11][tahmin[i, :11]])
        tv.set_offsets(pos[i, 11:22][tahmin[i, 11:22]])
        b.set_offsets(pos[i, 22:23])
        b.set_sizes([(50 + 12 * z[i]) * olcek])  # top yüksekliği boyutla
        if g is not None:
            var = mask[i, 11:22]
            g.set_offsets(hayalet[i][var])
            if og is not None:   # ornekler [N,K,11,2]: üretkenin birkaç örnek konumu
                og.set_offsets(ornekler[i][:, var].reshape(-1, 2))
            fark.set_segments(np.stack([pos[i, 11:22][var], hayalet[i][var]], axis=1))
            uz = np.linalg.norm(pos[i, 11:22][var] - hayalet[i][var], axis=-1)
            sapma.set_text(f"Gerçek–hayalet ort. sapma: {uz.mean():.1f} m")
        if kare_no is None:
            baslik.set_text(f"{d['mac_id']} · segment {s} · {int(d['period'][k][0])}. yarı "
                        f"{int(t[i] // 60):02d}:{t[i] % 60:04.1f} · top z={z[i]:.1f} m")
        return h, v, th, tv, b

    if kare_no is not None:
        kare(kare_no)
        cikis.parent.mkdir(parents=True, exist_ok=True)
        tr_kaydet(fig, cikis.with_suffix(".png"), dpi=dpi)
        plt.close(fig)
        return [cikis.with_suffix(".png")]
    anim = FuncAnimation(fig, kare, frames=len(pos), interval=1000 / hz)
    cikis.parent.mkdir(parents=True, exist_ok=True)
    yazilan = [cikis.with_suffix(".gif")]
    anim.save(yazilan[0], writer=PillowWriter(fps=hz))
    if shutil.which("ffmpeg"):
        yazilan.append(cikis.with_suffix(".mp4"))
        anim.save(yazilan[1], writer=FFMpegWriter(fps=hz))
    plt.close(fig)
    return yazilan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("--segment", type=int)
    ap.add_argument("--kaynak", choices=["idsse", "pff", "metrica"], default="idsse")
    a = ap.parse_args()
    d = np.load(KOK / "data" / "processed" / a.kaynak / f"{a.mac}.npz")
    s = a.segment if a.segment is not None else segment_sec(d)
    for y in ciz(d, s, KOK / "outputs" / "mini_harita" / f"{a.mac}_seg{s}"):
        print(y)
