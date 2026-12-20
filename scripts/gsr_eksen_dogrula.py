"""V3.0 eksen doğrulaması: GSR saha koordinatı (orijin orta, y aşağı) ↔ görüntü saha çizgisi anotasyonu (kategori 5).

Her karede oyuncu/kaleci ayak noktaları (bbox_image alt orta ↔ bbox_pitch) ile H (saha → görüntü) DLT ile kestirilir; sonra
GSR koordinatında bilinen çizgiler (üst çizgi y=-34, orta çizgi x=0, sol ceza sahası x=-52,5+16,5…) H ile görüntüye izdüşürülür ve
anotasyondaki çizgi noktalarına uzaklığı, ÇEVRİLMİŞ hipotezlerle (y → -y, x → -x) karşılaştırılır. Yayın karesi kullanılmaz/kaydedilmez
(yalnız anotasyon sayıları). Ayrıca etiket konumlarıyla mini harita PNG'si (x'=x+52,5, y'=34−y dönüşümü) → outputs/gsr/.

Kullanım: python scripts/gsr_eksen_dogrula.py [klip=021]
"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Pitch

from ghostdef.data import gsr

CIKTI = Path(__file__).resolve().parents[1] / "outputs" / "gsr"
# çizgi adı → saha noktaları (GSR koordinatı: x sağa, y aşağı, orijin orta; metre)
CIZGILER = {
    "Side line top": lambda t: np.stack([np.linspace(-52.5, 52.5, 60), np.full(60, -34.0)], 1),
    "Middle line": lambda t: np.stack([np.zeros(60), np.linspace(-34, 34, 60)], 1),
    "Big rect. left main": lambda t: np.stack([np.full(60, -52.5 + 16.5), np.linspace(-20.15, 20.15, 60)], 1),
    "Big rect. right main": lambda t: np.stack([np.full(60, 52.5 - 16.5), np.linspace(-20.15, 20.15, 60)], 1),
}


def dlt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [n,2] → b [n,2] homografi (Hartley normalizasyonlu DLT)."""
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
        return (np.c_[p, np.ones(len(p))] @ T.T)[:, :2], T
    (an, Ta), (bn, Tb) = norm(a), norm(b)
    A = []
    for (x, y), (u, v) in zip(an, bn):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    return np.linalg.inv(Tb) @ H @ Ta


def izdusum(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def uzaklik(noktalar: np.ndarray, polihat: np.ndarray) -> np.ndarray:
    """Her anotasyon noktasının izdüşüm poliline en kısa uzaklığı (görüntü yüksekliğinin kesri)."""
    d = np.linalg.norm(noktalar[:, None] - polihat[None], axis=-1)
    return d.min(1)


def main(klip="021"):
    with zipfile.ZipFile(gsr.KOK / "valid_etiket.zip") as z:
        d = json.loads(z.read(f"SNGS-{klip}/Labels-GameState.json"))
    W, Hh = d["images"][0]["width"], d["images"][0]["height"]
    cizgi, ayak_k = {}, {}
    for a in d["annotations"]:
        if a["category_id"] in (1, 2) and a.get("bbox_pitch") and a.get("bbox_image"):
            b, p = a["bbox_image"], a["bbox_pitch"]
            ayak_k.setdefault(a["image_id"], []).append(((b["x"] + b["w"] / 2) / W, (b["y"] + b["h"]) / Hh,
                                                         p["x_bottom_middle"], p["y_bottom_middle"]))
        elif a["category_id"] == 5:
            cizgi[a["image_id"]] = a["lines"]
    sonuc = {ad: {"dogru": [], "y_ters": [], "x_ters": []} for ad in CIZGILER}
    n_kare = 0
    for im in d["images"][::5]:
        a_ = np.array(ayak_k.get(im["image_id"], []))
        if len(a_) < 8 or im["image_id"] not in cizgi:
            continue
        H = dlt(a_[:, 2:4], a_[:, :2])
        # dayanıklılık: 1 tur aykırı atma
        r = np.linalg.norm(izdusum(H, a_[:, 2:4]) - a_[:, :2], axis=1)
        k = r <= max(np.percentile(r, 75) * 2, 0.01)
        if k.sum() >= 6:
            H = dlt(a_[k, 2:4], a_[k, :2])
        n_kare += 1
        for ad, f in CIZGILER.items():
            if ad not in cizgi[im["image_id"]]:
                continue
            an = np.array([[q["x"], q["y"]] for q in cizgi[im["image_id"]][ad]])
            hat = f(None)
            for hip, m in (("dogru", (1, 1)), ("y_ters", (1, -1)), ("x_ters", (-1, 1))):
                ph = izdusum(H, hat * np.array(m))
                ph = ph[(ph[:, 0] > -0.2) & (ph[:, 0] < 1.2) & (ph[:, 1] > -0.2) & (ph[:, 1] < 1.2)]
                if len(ph) >= 2:
                    sonuc[ad][hip].append(np.median(uzaklik(an, ph)) * Hh)   # piksel (1080 yüksekliği)
    print(f"klip {klip}: homografi {n_kare} karede (her 5. kare); anotasyon noktasının izdüşüm çizgisine medyan uzaklığı (piksel)")
    for ad, h in sonuc.items():
        print(f"  {ad:22s} " + "  ".join(f"{k}: {np.median(v):7.1f} (n={len(v)})" if v else f"{k}: -" for k, v in h.items()))
    mini_harita(klip, d)


def mini_harita(klip, d):
    CIKTI.mkdir(parents=True, exist_ok=True)
    et, n = gsr.etiket_tablosu(json.dumps(d))
    pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, pitch_color="#22312b", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(10, 6.8))
    for kare, ls in ((0, "o"), (n // 2, "s"), (n - 1, "^")):   # başı/ortası/sonu
        e = et[et.kare == kare]
        for tk, ren in ((0, "#d1495b"), (1, "#00798c")):
            for rol, boy in (("oyuncu", 90), ("kaleci", 220)):
                g = e[(e.takim == tk) & (e.rol == rol)]
                ax.scatter(g.x, g.y, s=boy, c=ren, marker=ls, edgecolors="white", zorder=3, alpha=0.8 if kare == 0 else 0.5)
        t = e[e.rol == "top"]
        ax.scatter(t.x, t.y, s=60, c="#f2f2f2", marker=ls, edgecolors="k", zorder=4)
    ax.set_title(f"GSR {klip}: etiket konumları (kare 0 / ortası / sonu; takım 0 kırmızı, 1 mavi; büyük = kaleci; yeni eksen x+52,5 / 34−y)")
    fig.savefig(CIKTI / f"eksen_{klip}.png", dpi=110)
    print("PNG:", CIKTI / f"eksen_{klip}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
