"""PFF ile StatsBomb 360 konum karşılaştırması (plan 2026-11-05-metrica-statsbomb, P1).

Kullanım:
    .venv/Scripts/python scripts/pff_sb_karsilastir.py               # 64 maç (4 süreç)
    .venv/Scripts/python scripts/pff_sb_karsilastir.py 3814 3840     # seçili PFF maçları
    .venv/Scripts/python scripts/pff_sb_karsilastir.py --yalniz-ozet # npz'lerden özet + şekil
Çıktılar: data/processed/pff_sb/<pff_id>.npz (çiftler, git dışı),
          outputs/sonuclar/pff_sb360.csv (maç başına), pff_sb360_ozet.csv (havuz), pff_sb360.png.
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ghostdef.data import pff_sb

KOK = Path(__file__).resolve().parents[1]
CIFT_KLASOR = KOK / "data" / "processed" / "pff_sb"
SONUC = KOK / "outputs" / "sonuclar"
RENK = {"vis": "#2a78d6", "est": "#eb6834", "duz": "#1baf7a"}   # dataviz varsayılan 1–3, doğrulandı


def isle(esleme: dict) -> dict:
    t0 = time.time()
    r = pff_sb.karsilastir(esleme)
    ek = {f"kaba_egri_p{p}": k.get("kaba_egri", np.zeros(0)) for p, k in r["kaymalar"].items()}
    np.savez_compressed(CIFT_KLASOR / f"{esleme['pff_id']}.npz",
                        **{f"cift_{k}": v for k, v in r["cift"].items()},
                        **{f"kare_{k}": v for k, v in r["kare"].items()},
                        **{f"kamera_{k}": v for k, v in r["kamera"].items()},
                        gorunurluk_sayac=r["gorunurluk_sayac"], **ek)
    o = r["ozet"] | {"sure_s": round(time.time() - t0)}
    print(f"{o['pff_id']} {o['mac']}: vis {o['med_visible']} est {o['med_estimated']} m | "
          f"δ {o.get('delta_p1')}/{o.get('delta_p2')} | {o['sure_s']} s", flush=True)
    return o


def csv_yaz(yol: Path, satirlar: list, anahtar: str):
    eski = []
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            eski = list(csv.DictReader(f))
    yeni_k = {str(s[anahtar]) for s in satirlar}
    tum = [s for s in eski if s[anahtar] not in yeni_k] + satirlar
    alanlar = list(dict.fromkeys(k for s in tum for k in s))
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(sorted(tum, key=lambda s: int(s[anahtar])))


def havuz() -> dict:
    """Tüm maçların çiftleri. `uzaklik_duz`: maç başına sabit kayma (VISIBLE medyan SB−PFF vektörü)
    çıkarıldıktan sonraki fark."""
    parcalar = [dict(np.load(p)) for p in sorted(CIFT_KLASOR.glob("*.npz"))]
    for p in parcalar:
        g = p["cift_pff_gorunur"].astype(bool)
        fark = p["cift_sb_xy"] - p["cift_pff_xy"]
        p["cift_uzaklik_duz"] = np.linalg.norm(fark - np.median(fark[g], axis=0), axis=1)
        p["cift_kayma"] = np.repeat(np.median(fark[g], axis=0)[None], len(g), axis=0)
    return {k: np.concatenate([p[f"cift_{k}"] for p in parcalar])
            for k in ("uzaklik", "uzaklik_duz", "uzaklik_ham", "pff_gorunur", "kaleci_kesin", "top_uzaklik",
                      "pff_hiz", "aktor", "takim_olay")} | {"mac_sayisi": len(parcalar)}


def ozet_tablosu(h: dict) -> list:
    d, g, kal = h["uzaklik"], h["pff_gorunur"].astype(bool), h["kaleci_kesin"].astype(bool)
    tu, v, dh, ak = h["top_uzaklik"], h["pff_hiz"], h["uzaklik_ham"], h["aktor"].astype(bool)

    def satir(ad, m, deger=d):
        x = deger[m]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return {"grup": ad, "n": 0}
        return {"grup": ad, "n": len(x), "medyan": round(float(np.median(x)), 2),
                "p25": round(float(np.percentile(x, 25)), 2), "p75": round(float(np.percentile(x, 75)), 2),
                "p90": round(float(np.percentile(x, 90)), 2), "ort": round(float(x.mean()), 2)}

    tum = np.ones(len(d), bool)
    du = h["uzaklik_duz"]
    s = [satir("tümü", tum), satir("VISIBLE", g), satir("ESTIMATED", ~g),
         satir("VISIBLE, sabit kayma düzeltilmiş", g, du), satir("ESTIMATED, sabit kayma düzeltilmiş", ~g, du),
         satir("VISIBLE, ham PFF konumu", g, dh), satir("ESTIMATED, ham PFF konumu", ~g, dh),
         satir("aktör (VISIBLE)", ak & g), satir("kaleci kimlik kesin, VISIBLE", kal & g),
         satir("kaleci kimlik kesin, ESTIMATED", kal & ~g)]
    for a, b in ((0, 15), (15, 30), (30, 200)):
        m = (tu >= a) & (tu < b)
        s += [satir(f"topa {a}–{b} m, VISIBLE", m & g), satir(f"topa {a}–{b} m, ESTIMATED", m & ~g)]
    for a, b in ((0, 2), (2, 5), (5, 50)):
        s.append(satir(f"PFF hızı {a}–{b} m/s, VISIBLE", (v >= a) & (v < b) & g))
    s.append({"grup": "ESTIMATED oranı (çiftler)", "n": len(d), "medyan": round(float((~g).mean()), 4)})
    return s


def sekil(h: dict, yol: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, g, du = h["uzaklik"], h["pff_gorunur"].astype(bool), h["uzaklik_duz"]
    tu, v = h["top_uzaklik"], h["pff_hiz"]
    yazi, ikincil, izgara = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": izgara, "axes.labelcolor": ikincil,
                         "xtick.color": ikincil, "ytick.color": ikincil, "text.color": yazi})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), facecolor="#fcfcfb")
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.grid(True, color=izgara, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)

    # (a) ECDF
    seriler = [("VISIBLE", d[g], RENK["vis"], "-"), ("ESTIMATED", d[~g], RENK["est"], "-"),
               ("VISIBLE, kayma düz.", du[g], RENK["duz"], "--")]
    for ad, x, renk, cizgi in seriler:
        x = np.sort(x)
        y = np.arange(1, len(x) + 1) / len(x)
        ax[0].plot(x, y, color=renk, lw=2, ls=cizgi, label=f"{ad}: " + f"{np.median(x):.1f}".replace(".", ",") + " m")
    ax[0].set_xlim(0, 10)
    ax[0].set_xlabel("PFF – StatsBomb 360 konum farkı (m)")
    ax[0].set_ylabel("Kümülatif oran")
    ax[0].set_title("a) Fark dağılımı", loc="left", fontsize=10)
    ax[0].legend(frameon=False, loc="lower right", title="medyan", title_fontsize=8)

    # (b) topa uzaklık
    kova = np.arange(0, 55, 5)
    orta = kova[:-1] + 2.5
    for ad, m, renk in (("VISIBLE", g, RENK["vis"]), ("ESTIMATED", ~g, RENK["est"])):
        med = [np.median(d[m & (tu >= a) & (tu < b)]) if (m & (tu >= a) & (tu < b)).sum() >= 30 else np.nan
               for a, b in zip(kova[:-1], kova[1:])]
        ax[1].plot(orta, med, color=renk, lw=2, marker="o", ms=5, label=ad)
        son = np.flatnonzero(np.isfinite(med))
        if len(son):
            ax[1].annotate(ad, (orta[son[-1]], med[son[-1]]), xytext=(4, 0), textcoords="offset points",
                           va="center", color=ikincil, fontsize=8)
    ax[1].set_xlabel("Topa uzaklık (m)")
    ax[1].set_ylabel("Medyan fark (m)")
    ax[1].set_ylim(bottom=0)
    ax[1].set_title("b) Topa uzaklığa göre", loc="left", fontsize=10)
    ax[1].legend(frameon=False, loc="lower left")

    # (c) hız (yalnız VISIBLE)
    hk = np.arange(0, 9, 1.0)
    med = [np.median(d[g & (v >= a) & (v < b)]) if (g & (v >= a) & (v < b)).sum() >= 30 else np.nan
           for a, b in zip(hk[:-1], hk[1:])]
    ax[2].plot(hk[:-1] + 0.5, med, color=RENK["vis"], lw=2, marker="o", ms=5)
    ax[2].set_xlabel("PFF oyuncu hızı (m/s)")
    ax[2].set_ylabel("Medyan fark (m), VISIBLE")
    ax[2].set_ylim(bottom=0)
    ax[2].set_title("c) Oyuncu hızına göre (zamanlama payı)", loc="left", fontsize=10)

    fig.suptitle(f"PFF FC ile StatsBomb 360 konum farkı — WC 2022, {h['mac_sayisi']} maç, "
                 f"{len(d):,} eşleşen nokta".replace(",", "."), x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, "Veri: PFF FC (Gradient Sports) tracking; StatsBomb 360 açık verisi. "
             "Fark = iki yayın tabanlı ölçümün farkı, mutlak hata değildir.", fontsize=7.5, color=ikincil)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(yol, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("maclar", nargs="*", help="PFF maç kimlikleri (boş = 64 maç)")
    p.add_argument("--surec", type=int, default=4)
    p.add_argument("--yalniz-ozet", action="store_true")
    a = p.parse_args()
    CIFT_KLASOR.mkdir(parents=True, exist_ok=True)
    SONUC.mkdir(parents=True, exist_ok=True)
    if not a.yalniz_ozet:
        eslemeler = pff_sb.mac_eslestir()
        if a.maclar:
            eslemeler = [e for e in eslemeler if e["pff_id"] in set(a.maclar)]
        print(f"{len(eslemeler)} maç işlenecek", flush=True)
        if len(eslemeler) > 1 and a.surec > 1:
            with ProcessPoolExecutor(a.surec) as ex:
                ozetler = list(ex.map(isle, eslemeler))
        else:
            ozetler = [isle(e) for e in eslemeler]
        csv_yaz(SONUC / "pff_sb360.csv", ozetler, "pff_id")
    h = havuz()
    tablo = ozet_tablosu(h)
    with open(SONUC / "pff_sb360_ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for s in tablo for k in s)))
        w.writeheader()
        w.writerows(tablo)
    for s in tablo:
        print("  " + " | ".join(f"{k} {v}" for k, v in s.items()))
    sekil(h, SONUC / "pff_sb360.png")
    print(f"Özet ve şekil: {SONUC}")


if __name__ == "__main__":
    main()
