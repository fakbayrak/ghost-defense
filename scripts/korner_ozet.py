"""Korner K3 özeti: kat CSV'leri + hata dizileri → outputs/sonuclar/korner_ozet.csv, korner_hukum.csv, korner_ozet.png (plan 2026-12-17-korner-duran-top, 'Ölçütler').
Kullanım: .venv/Scripts/python scripts/korner_ozet.py [--ayarli]  (--ayarli: + difuzyon_ayarli, çıktılar *_ayarli.*)"""
from ghostdef.grafik import tr_kaydet
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import korner_ortak as ko

AYARLI = "--ayarli" in sys.argv        # ayarlı difüzyon: ayrı çıktı dosyaları (korner_*_ayarli.*), eski dosyalar korunur
MODELLER = ["sablon", "adamadama", "transformer", "difuzyon"] + (["difuzyon_ayarli"] if AYARLI else [])
GERC = ["ceza_say_W1", "alti_say_W1", "enyakin_hucumcu_W1", "direk"]
ESIK, N_BOOT = 0.10, 2000


def oku():
    sat = []
    for m in MODELLER:
        for k in range(4):
            y = ko.SONUC / f"korner_kat{k}_{m}.csv"
            if y.exists():
                sat += [{**r, "kat": int(r["kat"])} for r in csv.DictReader(open(y, encoding="utf-8"))]
    return sat


def f(r, a):
    v = float(r[a])
    return v


def gerc_dizi(r):
    return [f(r, "ceza_say_W1"), f(r, "alti_say_W1"), f(r, "enyakin_hucumcu_W1"),
            0.5 * (abs(f(r, "direk_yakin_oran_fark")) + abs(f(r, "direk_uzak_oran_fark")))]


def ozet(sat):
    cikti = []
    for m in MODELLER:
        for veri in ("pff_dog", "idsse"):
            for tur in ("korner", "serbest"):
                r = [s for s in sat if s["model"] == m and s["veri"] == veri and s["tur"] == tur]
                if not r:
                    continue
                n = np.array([int(s["n"]) for s in r], float)
                ort = np.array([f(s, "ortADE") for s in r])
                satir = dict(model=m, veri=veri, tur=tur, n_kat=len(r), n=int(n[0]) if veri == "idsse" else int(n.sum()),
                             ortADE=float((ort * n).sum() / n.sum()) if veri == "pff_dog" else float(ort.mean()),
                             ortADE_kat_std=float(ort.std()), minK=float(np.mean([f(s, "minK") for s in r])),
                             ortADE_gorunur=float(np.nanmean([f(s, "ortADE_gorunur") for s in r])) if veri == "pff_dog" else float("nan"))
                g = np.array([gerc_dizi(s) for s in r]).mean(0)
                satir.update({a: float(v) for a, v in zip(GERC, g)})
                satir.update(direk_yakin_gercek=float(np.mean([f(s, "direk_yakin_gercek") for s in r])),
                             direk_uzak_gercek=float(np.mean([f(s, "direk_uzak_gercek") for s in r])),
                             ceza_say_ort_fark=float(np.mean([f(s, "ceza_say_ort_fark") for s in r])))
                cikti.append(satir)
    return cikti


def hata(m, veri, tur_kodu, P, I, katlar):
    """Örnek bazında hata: PFF → her doğrulama örneği bir kez (kat modelinden); IDSSE → 4 kat modelinin örnek ortalaması + kat ortalamaları."""
    kat_ort, per = [], []
    for k in range(4):
        z = np.load(ko.CIKTI / f"hata_{m}_kat{k}.npz")
        if veri == "pff_dog":
            idx = z["pff_idx"]
            sel = P["tur"][idx] == tur_kodu
            per.append((idx[sel], z["pff"].mean(1)[sel]))
            kat_ort.append(z["pff"].mean(1)[sel])
        else:
            sel = I["tur"] == tur_kodu
            per.append(z["idsse"].mean(1))
            kat_ort.append(z["idsse"].mean(1)[sel])
    if veri == "pff_dog":
        idx = np.concatenate([p[0] for p in per]); h = np.concatenate([p[1] for p in per])
        o = np.argsort(idx)
        return h[o], kat_ort, idx[o]
    return np.mean(per, 0)[I["tur"] == tur_kodu], kat_ort, None


def karsilastir(a, b, veri, tur_kodu, P, I, katlar, rng):
    ha, ka, ia = hata(a, veri, tur_kodu, P, I, katlar)
    hb, kb, ib = hata(b, veri, tur_kodu, P, I, katlar)
    d = ha - hb                                        # negatif: a daha iyi
    ok = ~np.isnan(d)
    d = d[ok]
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    kat_d = [np.nanmean(x) - np.nanmean(y) for x, y in zip(ka, kb)]
    return dict(fark=float(d.mean()), ga_alt=float(np.percentile(boot, 2.5)), ga_ust=float(np.percentile(boot, 97.5)),
                kat_a_iyi=int(sum(x < 0 for x in kat_d)), n=len(d))


def hukum(sat, P, I, katlar):
    rng = np.random.default_rng(0)
    cikti = []
    ciftler = [("transformer", "sablon"), ("transformer", "adamadama"), ("difuzyon", "sablon"), ("difuzyon", "adamadama"), ("difuzyon", "transformer")]
    if AYARLI:
        ciftler = [("difuzyon_ayarli", b) for b in ("sablon", "adamadama", "transformer", "difuzyon")]
    for tur_kodu, tur in ((0, "korner"), (1, "serbest")):
        for veri in ("pff_dog", "idsse"):
            for a, b in ciftler:
                try:
                    c = karsilastir(a, b, veri, tur_kodu, P, I, katlar, rng)
                except FileNotFoundError:
                    continue
                # doğruluk ölçütü: a, b'den iyi ⇔ fark ≤ −0,10, ≥3/4 katta a iyi, GA 0'ı içermiyor
                iyi = c["fark"] <= -ESIK and c["kat_a_iyi"] >= 3 and c["ga_ust"] < 0
                kotu_degil = c["fark"] <= ESIK                      # H1 doğruluk koşulu (difüzyon ≤ transformer + 0,10)
                # gerçekçilik: kat başına a, ≥3/4 ölçütte b'den düşük → kat galibi; ≥3/4 kat → "daha gerçekçi"
                kg = 0
                for k in range(4):
                    ra = [s for s in sat if s["model"] == a and s["veri"] == veri and s["tur"] == tur and s["kat"] == k]
                    rb = [s for s in sat if s["model"] == b and s["veri"] == veri and s["tur"] == tur and s["kat"] == k]
                    if ra and rb:
                        kg += int(sum(x < y for x, y in zip(gerc_dizi(ra[0]), gerc_dizi(rb[0]))) >= 3)
                cikti.append(dict(tur=tur, veri=veri, a=a, b=b, **c, a_dogruluk_iyi=iyi, a_dogruluk_kotulesmedi=kotu_degil,
                                  gercekcilik_kat_galibi=kg, a_daha_gercekci=kg >= 3))
    return cikti


def grafik(oz):
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharey="row")
    for i, tur in enumerate(("korner", "serbest")):
        for j, veri in enumerate(("pff_dog", "idsse")):
            a = ax[i, j]
            r = {s["model"]: s for s in oz if s["tur"] == tur and s["veri"] == veri}
            ad = [m for m in MODELLER if m in r]
            a.bar(ad, [r[m]["ortADE"] for m in ad], yerr=[r[m]["ortADE_kat_std"] for m in ad], color="#4C78A8", capsize=3)
            if "difuzyon" in r:
                a.plot(["difuzyon"], [r["difuzyon"]["minK"]], "o", color="#F58518", label="minK (K=20)")
                a.legend()
            a.set_title(f"{tur} — {'PFF doğrulama' if veri == 'pff_dog' else 'IDSSE test'}")
            a.set_ylabel("eşleştirilmiş ortalama hata (m)")
    fig.tight_layout()
    tr_kaydet(fig, ko.SONUC / f"korner_ozet{'_ayarli' if AYARLI else ''}.png", dpi=130)


def main():
    P, I, katlar = ko.veri_yukle()
    sat = oku()
    oz = ozet(sat)
    ek = "_ayarli" if AYARLI else ""
    ko.csv_yaz(ko.SONUC / f"korner_ozet{ek}.csv", oz)
    hk = hukum(sat, P, I, katlar)
    if hk:
        ko.csv_yaz(ko.SONUC / f"korner_hukum{ek}.csv", hk)
    grafik(oz)
    for s in oz:
        print(f"{s['tur']:<8} {s['veri']:<8} {s['model']:<10} n={s['n']:<4} ortADE {s['ortADE']:.2f} ±{s['ortADE_kat_std']:.2f} minK {s['minK']:.2f}  "
              f"ceza {s['ceza_say_W1']:.2f} alti {s['alti_say_W1']:.2f} enyakin {s['enyakin_hucumcu_W1']:.2f} direk {s['direk']:.2f}")
    for h in hk:
        print(f"{h['tur']:<8} {h['veri']:<8} {h['a']:<11}vs {h['b']:<10} fark {h['fark']:+.2f} GA[{h['ga_alt']:+.2f},{h['ga_ust']:+.2f}] kat {h['kat_a_iyi']}/4 "
              f"iyi={h['a_dogruluk_iyi']} gercekci_kat={h['gercekcilik_kat_galibi']}/4")


if __name__ == "__main__":
    main()
