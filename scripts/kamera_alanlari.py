"""Gerçek yayın kamerası alanı kütüphanesi (plan 2026-11-05-metrica-statsbomb, P2).

Girdi: `scripts/pff_sb_karsilastir.py`'nin maç başına npz'leri (360 kareleri PFF mutlak koordinatında,
zaman PFF saatine hizalı). Çıktılar:
- data/processed/statsbomb/kamera_alanlari.npz: poligon_xy [M,2], poligon_bas [F+1], mac, period,
  t_pff (PFF dönem saati, s), olay_turu, top [F,2], olay_takimi_saga [F]. Koordinat: metre, sol alt orijin,
  mutlak (PFF'nin kamera tarafı korunur).
- outputs/sonuclar/kamera_alanlari_ozet.csv, kamera_gorunurluk.csv, kamera_alanlari.png.
Kullanım: .venv/Scripts/python scripts/kamera_alanlari.py
"""
import csv
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath

from ghostdef.data.ortak_format import SAHA_X, SAHA_Y
from ghostdef.data.pff_sb import KOVA_M, N_KOVA
from ghostdef.data.statsbomb import poligon_alani

KOK = Path(__file__).resolve().parents[1]
GIRDI = KOK / "data" / "processed" / "pff_sb"
CIKTI = KOK / "data" / "processed" / "statsbomb" / "kamera_alanlari.npz"
SONUC = KOK / "outputs" / "sonuclar"
MAVI = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # dataviz sıralı mavi rampa
RENK = {"pff": "#2a78d6", "sb": "#eb6834"}


def topla():
    alanlar = ("period", "t", "olay_turu", "top", "olay_takimi_saga", "delta")
    parca = {k: [] for k in alanlar + ("mac", "poligon_xy", "poligon_bas")}
    sayac = np.zeros((2, N_KOVA, 2, 2), dtype=np.int64)
    kayma = 0
    for yol in sorted(GIRDI.glob("*.npz"), key=lambda p: int(p.stem)):
        z = np.load(yol)
        sayac += z["gorunurluk_sayac"]
        for k in alanlar:
            parca[k].append(z[f"kamera_{k}"])
        parca["mac"].append(np.full(len(z["kamera_t"]), int(yol.stem)))
        parca["poligon_xy"].append(z["kamera_poligon_xy"])
        parca["poligon_bas"].append(z["kamera_poligon_bas"][:-1] + kayma)
        kayma += len(z["kamera_poligon_xy"])
    kut = {k: np.concatenate(v) for k, v in parca.items()}
    kut["poligon_bas"] = np.r_[kut["poligon_bas"], kayma]
    kut["t_pff"] = kut.pop("t") + kut.pop("delta")
    gecerli = np.isfinite(kut["t_pff"])
    return kut, sayac, gecerli


def istatistik(kut, gecerli):
    F = len(kut["t_pff"])
    alan, ici, merkez = np.full(F, np.nan), np.zeros(F, bool), np.full((F, 2), np.nan)
    for i in range(F):
        p = kut["poligon_xy"][kut["poligon_bas"][i]:kut["poligon_bas"][i + 1]]
        if len(p) < 3:
            continue
        alan[i] = poligon_alani(p)
        merkez[i] = p[:-1].mean(0) if np.allclose(p[0], p[-1]) else p.mean(0)
        top = kut["top"][i]
        ici[i] = np.isfinite(top).all() and MPath(p).contains_point(top)
    var = np.isfinite(alan) & gecerli
    ofset = merkez - kut["top"]
    # ardışık kareler (aynı maç/dönem, ≤2 s): kamera merkezi kayma hızı
    sira = np.lexsort((kut["t_pff"], kut["period"], kut["mac"]))
    a, b = sira[:-1], sira[1:]
    ard = (kut["mac"][a] == kut["mac"][b]) & (kut["period"][a] == kut["period"][b]) & var[a] & var[b]
    dt = kut["t_pff"][b] - kut["t_pff"][a]
    ard &= (dt > 0) & (dt <= 2.0)
    hiz = np.linalg.norm(merkez[b] - merkez[a], axis=1)[ard] / dt[ard]
    saha = SAHA_X * SAHA_Y
    oz = {"kare": int(F), "gecerli_kare": int(var.sum()), "mac": int(len(np.unique(kut["mac"]))),
          "alan_medyan_%": round(100 * float(np.median(alan[var])) / saha, 1),
          "alan_p10_%": round(100 * float(np.percentile(alan[var], 10)) / saha, 1),
          "alan_p90_%": round(100 * float(np.percentile(alan[var], 90)) / saha, 1),
          "top_alan_icinde_%": round(100 * float(ici[var].mean()), 1),
          "merkez_topa_gore_dx_medyan_m": round(float(np.nanmedian(ofset[var, 0])), 1),
          "merkez_topa_gore_dy_medyan_m": round(float(np.nanmedian(ofset[var, 1])), 1),
          "merkez_kayma_hizi_medyan_m_s": round(float(np.median(hiz)), 2),
          "merkez_kayma_hizi_p90_m_s": round(float(np.percentile(hiz, 90)), 2),
          "ardisik_kare_dt_medyan_s": round(float(np.median(dt[ard])), 2)}
    return oz, var


def gorunurluk_tablosu(sayac):
    satir = []
    for rol, ad in ((0, "olay takımı"), (1, "rakip (savunma)")):
        for k in range(N_KOVA):
            n = int(sayac[rol, k].sum())
            if n == 0:
                continue
            ust = "+" if k == N_KOVA - 1 else f"–{int(KOVA_M * (k + 1))}"
            satir.append({"rol": ad, "topa_uzaklik_m": f"{int(KOVA_M * k)}{ust}", "n": n,
                          "pff_gorunur_%": round(100 * sayac[rol, k, 1].sum() / n, 1),
                          "sb_alaninda_%": round(100 * sayac[rol, k, :, 1].sum() / n, 1),
                          "ikisi_de_%": round(100 * sayac[rol, k, 1, 1] / n, 1),
                          "pff_gorunur_sb_disi_%": round(100 * sayac[rol, k, 1, 0] / n, 1)})
    return satir


def kapsama_haritasi(kut, var, adim=1.0, ornek=20000, rng=None):
    rng = rng or np.random.default_rng(0)
    xs, ys = np.arange(adim / 2, SAHA_X, adim), np.arange(adim / 2, SAHA_Y, adim)
    gx, gy = np.meshgrid(xs, ys)
    nokta = np.c_[gx.ravel(), gy.ravel()]
    secim = rng.choice(np.flatnonzero(var), min(ornek, int(var.sum())), replace=False)
    toplam = np.zeros(len(nokta))
    for i in secim:
        p = kut["poligon_xy"][kut["poligon_bas"][i]:kut["poligon_bas"][i + 1]]
        toplam += MPath(p).contains_points(nokta)
    return xs, ys, (toplam / len(secim)).reshape(gy.shape)


def sekil(sayac, harita, yol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    yazi, ikincil, izgara, zemin = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": izgara, "axes.labelcolor": ikincil,
                         "xtick.color": ikincil, "ytick.color": ikincil, "text.color": yazi})
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), facecolor=zemin,
                           gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    a.set_facecolor(zemin)
    a.grid(True, color=izgara, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    r = sayac[1]
    n = r.sum((1, 2))
    x = KOVA_M * (np.arange(N_KOVA) + 0.5)
    m = n > 0
    for ad, y, renk in (("PFF: VISIBLE", 100 * r[:, 1].sum(1) / np.maximum(n, 1), RENK["pff"]),
                        ("StatsBomb 360: görünür alanda", 100 * r[:, :, 1].sum(1) / np.maximum(n, 1), RENK["sb"])):
        a.plot(x[m], y[m], color=renk, lw=2, marker="o", ms=5, label=ad)
    a.set_xlabel("Topa uzaklık (m)")
    a.set_ylabel("Savunmacıların oranı (%)")
    a.set_ylim(0, 100)
    a.set_title("a) Kadrajda olma – topa uzaklık (savunan takım)", loc="left", fontsize=10)
    a.legend(frameon=False, loc="upper right")

    xs, ys, h = harita
    cmap = LinearSegmentedColormap.from_list("mavi", MAVI)
    im = ax[1].imshow(100 * h, origin="lower", extent=(0, SAHA_X, 0, SAHA_Y), cmap=cmap, vmin=0, vmax=100,
                      aspect="equal")
    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("y (m)")
    ax[1].set_title("b) Sahanın kadrajda olma sıklığı (mutlak koordinat)", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax[1], fraction=0.035, pad=0.02)
    cb.set_label("Karelerin %'si", color=ikincil)
    cb.outline.set_visible(False)
    fig.text(0.01, 0.01, "Veri: StatsBomb 360 açık verisi (visible_area) ve PFF FC tracking, WC 2022. "
             "Koordinatlar PFF'nin mutlak saha düzeninde.", fontsize=7.5, color=ikincil)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(yol, dpi=150, facecolor=zemin)
    plt.close(fig)


def main():
    kut, sayac, gecerli = topla()
    oz, var = istatistik(kut, gecerli)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CIKTI, **kut)
    SONUC.mkdir(parents=True, exist_ok=True)
    with open(SONUC / "kamera_alanlari_ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oz))
        w.writeheader()
        w.writerow(oz)
    tablo = gorunurluk_tablosu(sayac)
    with open(SONUC / "kamera_gorunurluk.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tablo[0]))
        w.writeheader()
        w.writerows(tablo)
    sekil(sayac, kapsama_haritasi(kut, var), SONUC / "kamera_alanlari.png")
    for k, v in oz.items():
        print(f"  {k}: {v}")
    print(f"Kütüphane: {CIKTI}")


if __name__ == "__main__":
    main()
