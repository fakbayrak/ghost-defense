"""AS3 sağlamlık: L4 modelleri IDSSE'de kendi test maçında, temiz + bozuk girişle (plan 2026-12-05-as3-saglamlik.md).

Yalnız değerlendirme, tek cihazda (yerel); temiz koşul da aynı koşuda yeniden ölçülür. Bozulmalar
`ghostdef.saglamlik.KOSULLAR`; her model aynı tohumla aynı bozuk girdiyi görür, üretken modellerde örnekleme tohumu
her koşulda aynı (torch.manual_seed(0)).

Kullanım:
    .venv/Scripts/python scripts/saglamlik.py [--devam] [--kat J03WMX] [--model Transformer]
    .venv/Scripts/python scripts/saglamlik.py --ozet
Çıktılar: outputs/sonuclar/saglamlik.csv (model, kurulum, tohum, test_mac, kosul, pencere, ADE, FDE, minSADE, ortADE,
APD), --ozet ile saglamlik.png.
"""
from ghostdef.grafik import tr_kaydet
import argparse
import csv
import re
import time

import numpy as np
import torch

from ghostdef import metrikler
from ghostdef.baseline.basit import SabitHiz, TopaGoreRolOrtalamasi
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, degerlendir, yukle
from ghostdef.modeller.cvae import HayaletCVAE
from ghostdef.modeller.transformer import HayaletTransformer
from ghostdef.saglamlik import KOSULLAR, KameraKutuphanesi
from ghostdef.saglamlik import boz as boz_
from sifir_atis import KOK, L4_AGLARI, MOD, sablon_al

CSV = KOK / "sonuclar" / "saglamlik.csv"
ANAHTAR = ("model", "kurulum", "tohum", "test_mac", "kosul")
TOHUM_BOZMA = 0
AGLAR = L4_AGLARI + [
    ("Transformer pürüzsüz (L4) · t0", HayaletTransformer, "A", "ayar/a3_puruzsuz/t0/A/{kat}.pt"),
] + [
    (f"CVAE (L4) · t{t}", HayaletCVAE, k, f"ayar/cv_b1_e2/t{t}/{k}/{{kat}}.pt") for t in (0, 1, 2) for k in "AB"
] + [
    (f"Transfer A-ref (5 maç, L4) · t{t}", HayaletTransformer, "A",
     "ayar/transfer/A-ref5/" + ("" if t == 0 else f"t{t}/") + "{kat}.pt") for t in (0, 1, 2)
]
BASELINE = [("Topa göre rol ort. (şablon)", TopaGoreRolOrtalamasi, "A"), ("Sabit hız (şablon)", SabitHiz, "B")]


def ayir(ad: str):
    """'X · t1' → ('X', 1); tohumsuz → (ad, 0)."""
    m = re.fullmatch(r"(.*) · t(\d)", ad)
    return (m[1], int(m[2])) if m else (ad, 0)


def satir(ad, kurulum, test_mac, kosul, n, g):
    aile, tohum = ayir(ad)
    return {"model": aile, "kurulum": kurulum, "tohum": tohum, "test_mac": test_mac, "kosul": kosul, "pencere": n,
            **{k: g.get(k, np.nan) for k in ("ADE", "FDE", "minSADE", "ortADE", "APD")}}


def kosullar_icin(y, kut, secim, kosullar):
    for k in kosullar:
        yield k, boz_(y, k, kut, TOHUM_BOZMA, secim)


def aglar(katlar, kosullar, kut, secimler, bitmis, cihaz, filtre, kur=None):
    for ad, sinif, kurulum, yol in AGLAR:
        if (filtre and filtre not in ad) or (kur and kurulum != kur):
            continue
        for kat in katlar:
            m = kat["test"][0]
            aile, tohum = ayir(ad)
            bekleyen = [k for k in kosullar if (aile, kurulum, str(tohum), m, k.ad) not in bitmis]
            dosya = MOD / yol.format(kat=m)
            if not bekleyen:
                continue
            if not dosya.exists():
                print(f"YOK: {dosya} — atlandı", flush=True)
                continue
            model, ka = yukle(dosya, sinif, cihaz)
            ds = PencereVeriSeti([m], kurulum=kurulum, adim=10, sablon=sablon_al(ka))
            y, H, L = ds.yigin(), ds.gecmis, ds.uzunluk
            for k, yb in kosullar_icin(y, kut, secimler[m], bekleyen):
                torch.manual_seed(0)
                yield satir(ad, kurulum, m, k.ad, len(ds), degerlendir(model, cihaza(yb, cihaz), H, L))
            print(f"{ad} {kurulum} {m}: tamam", flush=True)


def baselinelar(katlar, kosullar, kut, secimler, bitmis):
    for kat in katlar:
        m = kat["test"][0]
        sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
        egitim = PencereVeriSeti(kat["egitim"], sablon=sab)
        for ad, sinif, kurulum in BASELINE:
            bekleyen = [k for k in kosullar if (ad, kurulum, "0", m, k.ad) not in bitmis
                        and not (sinif is SabitHiz and k.kamera == "gizle")]   # gizli geçmişten uzatma anlamsız
            if not bekleyen:
                continue
            ds = PencereVeriSeti([m], kurulum=kurulum, adim=10, sablon=sab)
            y, H, L = ds.yigin(), ds.gecmis, ds.uzunluk
            b = sinif().fit(egitim)
            for k, yb in kosullar_icin(y, kut, secimler[m], bekleyen):
                t = b.tahmin(yb)
                g = metrikler.hepsi(t[:, :, H:L], yb["hedef"][:, H:L], yb["mask"][:, H:L, N_TAKIM:TOP])
                yield satir(ad, kurulum, m, k.ad, len(ds), g)
        print(f"Baseline'lar {m}: tamam", flush=True)


def oku():
    if not CSV.exists():
        return []
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- özet
ESIK_M = 0.05


def ana_metrik(r) -> float:
    """Deterministik: ADE; üretken (APD > 0): ortADE (ortalama hayalet; minSADE ayrıca raporlanır)."""
    return float(r["ortADE"]) if float(r["APD"] or 0) > 0 else float(r["ADE"])


def dusus(rs, model, kurulum, kosul) -> dict:
    """{(tohum, test_mac): bozuk − temiz} ana metrikte."""
    d = {(r["tohum"], r["test_mac"]): ana_metrik(r) for r in rs
         if r["model"] == model and r["kurulum"] == kurulum and r["kosul"] == kosul}
    t = {(r["tohum"], r["test_mac"]): ana_metrik(r) for r in rs
         if r["model"] == model and r["kurulum"] == kurulum and r["kosul"] == "temiz"}
    return {k: v - t[k] for k, v in d.items() if k in t}


def kiyas(rs, x, y, kurulum, kosul):
    """'x, y'den daha sağlam': Δy − Δx ≥ 0,05 m ve ≥15/21 (tek tohumda ≥5/7) çiftte aynı yön."""
    dx, dy = dusus(rs, x, kurulum, kosul), dusus(rs, y, kurulum, kosul)
    ortak = sorted(set(dx) & set(dy))
    if not ortak:
        return None
    f = np.array([dy[k] - dx[k] for k in ortak])
    esik = 15 if len(ortak) == 21 else 5 if len(ortak) == 7 else None
    karar = ("eksik" if esik is None else f"{x} daha sağlam" if f.mean() >= ESIK_M and (f > 0).sum() >= esik
             else f"{y} daha sağlam" if f.mean() <= -ESIK_M and (f < 0).sum() >= esik else "anlamlı fark yok")
    return f.mean(), int((f > 0).sum()), len(ortak), karar


def ozet(rs):
    kosul_sira = [k.ad for k in KOSULLAR]
    modeller = list(dict.fromkeys((r["model"], r["kurulum"]) for r in rs))
    for kurulum in ("A", "B"):
        print(f"\n## Kurulum {kurulum} — ana metrik (det.: ADE, üretken: ortADE), m; parantezde Δ = bozuk − temiz\n")
        print("| Model | " + " | ".join(kosul_sira) + " |")
        print("|---|" + "---|" * len(kosul_sira))
        for model, kur in modeller:
            if kur != kurulum:
                continue
            hucre = []
            for k in kosul_sira:
                v = [ana_metrik(r) for r in rs if r["model"] == model and r["kurulum"] == kur and r["kosul"] == k]
                d = list(dusus(rs, model, kur, k).values())
                hucre.append("—" if not v else f"{np.mean(v):.2f}" + (f" ({np.mean(d):+.2f})" if k != "temiz" else ""))
            print(f"| {model} | " + " | ".join(hucre) + " |")
    print("\n## Karar (KG = kamera + gürültü; Δ farkı ≥0,05 m ve ≥15/21 çift)\n")
    for x, y, kur in [("Transfer C-og (5 maç, L4)", "Transfer A-ref (5 maç, L4)", "A"),
                      ("Transformer (şablon, L4, lr 1e-4)", "LSTM (şablon, L4)", "A"),
                      ("CVAE (L4)", "Transformer (şablon, L4, lr 1e-4)", "A"),
                      ("Difüzyon (L4)", "Transformer (şablon, L4, lr 1e-4)", "A"), ("Difüzyon (L4)", "CVAE (L4)", "A"),
                      ("Difüzyon (L4)", "Transformer (şablon, L4, lr 3e-4)", "B")]:
        for k in ("KG", "G1", "K_tahmin"):
            s = kiyas(rs, x, y, kur, k)
            if s:
                print(f"- {k}: {x} vs {y}: Δ{y} − Δ{x} = {s[0]:+.3f} m, {s[1]}/{s[2]} → **{s[3]}**")
    sekil(rs)


# Şekil: koşullar gruplu (x ekseni), arka plan = grup rengi, işaret rengi = model (ana_sonuclar.RENK)
GRUPLAR = [("Gürültü düzeyi (medyan 0,6 / 1,25 / 2,5 / 5 m)", ["G0.25", "G0.5", "G1", "G2"], "#e8f1fa"),
           ("Zaman ölçeği / sabit kayma (G1 üzerine)", ["G1_tau0.2", "G1_tau5", "G1_kayma"], "#fdf1dc"),
           ("Yayın kamerası", ["K_gizle", "K_tahmin", "KG"], "#e5f4ec"),
           ("Yumuşatma (SG)", ["temiz_SG", "G0.5_SG", "G1_SG", "KG_SG"], "#f1e8f4")]
SEKIL_MODELLERI = {"A": ["Topa göre rol ort.", "LSTM", "Transformer", "Transformer pürüzsüz", "CVAE", "Difüzyon",
                         "Transfer C (5 maç)", "Transfer D (5 maç)"],
                   "B": ["Sabit hız", "LSTM", "Transformer", "CVAE", "Difüzyon"]}


def sekil(rs, modeller=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ana_sonuclar import RENK, kisa
    fig, eks = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, kurulum in zip(eks, "AB"):
        sirali = SEKIL_MODELLERI[kurulum]
        kaynak = {kisa(m)[0]: m for m, k in dict.fromkeys((r["model"], r["kurulum"]) for r in rs) if k == kurulum}
        konum, x = {}, 0.0
        for ad, ks, renk in GRUPLAR:
            ax.axvspan(x - 0.5, x + len(ks) - 0.5, color=renk, zorder=0)
            ax.text(x + (len(ks) - 1) / 2, 1.02, ad, transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
            for k in ks:
                konum[k] = x
                x += 1
            x += 0.6
        eksik = set()   # difüzyonun ölçülmediği koşullar
        gen = 0.8 / len(sirali)
        for i, m in enumerate(sirali):
            if m not in kaynak:
                continue
            xs, ys, es = [], [], []
            for k, xk in konum.items():
                d = dusus(rs, kaynak[m], kurulum, k)
                if not d:
                    if m == "Difüzyon":
                        eksik.add(k)
                    continue
                tohum = {}
                for (t, _), v in d.items():
                    tohum.setdefault(t, []).append(v)
                v = np.array([np.mean(a) for a in tohum.values()])
                xs.append(xk + (i - (len(sirali) - 1) / 2) * gen)
                ys.append(v.mean())
                es.append(v.std() if len(v) > 1 else 0)
            ax.errorbar(xs, ys, yerr=es, fmt="o", ms=5, color=RENK[m], capsize=2, lw=1, label=m)
        ax.set_xticks(list(konum.values()), [k + ("*" if k in eksik else "") for k in konum], rotation=30, ha="right")
        ax.set_xlim(-0.6, x - 1.1)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_yscale("symlog", linthresh=0.25)   # küçük (0,1 m) ve büyük (50 m) düşüşler aynı eksende okunsun
        ax.set_yticks([t for t in (0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50) if t < ax.get_ylim()[1]],
                      [f"{t:g}".replace(".", ",") for t in (0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50) if t < ax.get_ylim()[1]])
        ax.set(ylabel="Δ hata = bozuk − temiz (m, symlog)")
        ax.set_title(f"Kurulum {kurulum}", loc="left", pad=24)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(bottom=-0.04)
    h, e = eks[0].get_legend_handles_labels()
    fig.legend(h, [x.replace("Topa göre rol ort.", "Topa göre rol ort. (A) / Sabit hız (B)") for x in e], ncol=8, fontsize=8,
               loc="lower center", bbox_to_anchor=(0.5, 0.025), frameon=False)
    fig.text(0.01, 0.005, "* Difüzyon bu koşulda ölçülmedi (süre nedeniyle önceden sabit alt küme: A temiz, G0.5, G1, G2, K_tahmin, KG; "
             "B temiz, G1, KG). Işaret = tohum ortalaması, çubuk = tohumlar arası std (baseline'lar tek tohum).", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    tr_kaydet(fig, KOK / "sonuclar" / "saglamlik.png", dpi=150)
    print(f"Şekil: {KOK / 'sonuclar' / 'saglamlik.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devam", action="store_true")
    p.add_argument("--kat", default=None, help="yalnız bu test maçı (duman testi)")
    p.add_argument("--model", default=None, help="adında bu geçen modeller")
    p.add_argument("--kosul", nargs="*", default=None)
    p.add_argument("--kurulum", choices=["A", "B"], default=None, help="yalnız bu kurulumun ağları")
    p.add_argument("--baselinesiz", action="store_true")
    p.add_argument("--ozet", action="store_true")
    a = p.parse_args()
    if a.ozet:
        return ozet(oku())
    kosullar = [k for k in KOSULLAR if not a.kosul or k.ad in a.kosul]
    katlar = [k for k in mac_disari_katlar(MACLAR) if not a.kat or k["test"][0] == a.kat]
    bitmis = {tuple(r[k] for k in ANAHTAR) for r in oku()} if a.devam else set()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    kut = KameraKutuphanesi()
    secimler = {}
    for kat in katlar:   # kamera seçimi yalnız topa bağlı → maç başına bir kez (şablondan bağımsız)
        m = kat["test"][0]
        top0 = PencereVeriSeti([m], adim=10).yigin()["top"][:, 0, :2].numpy()
        secimler[m] = kut.sec(top0, np.random.default_rng([TOHUM_BOZMA, 0]))
    print(f"Cihaz {cihaz} | {len(kosullar)} koşul | kütüphane {len(kut.idx)} poligon | {time.time() - t0:.0f} s",
          flush=True)
    yeni = []
    kaynaklar = [aglar(katlar, kosullar, kut, secimler, bitmis, cihaz, a.model, a.kurulum)]
    if not a.baselinesiz and not a.model:
        kaynaklar.insert(0, baselinelar(katlar, kosullar, kut, secimler, bitmis))
    for kaynak in kaynaklar:
        for r in kaynak:
            yeni.append(r)
            if len(yeni) % 22 == 0:
                yaz_(yeni)   # yarıda kesilirse kayıp olmasın
    if yeni:
        yaz_(yeni)
    print(f"CSV: {CSV} ({len(yeni)} yeni satır, {time.time() - t0:.0f} s)")


def yaz_(yeni):
    eski = oku()
    anahtarlar = {tuple(str(r[k]) for k in ANAHTAR) for r in yeni}
    rs = [r for r in eski if tuple(r[k] for k in ANAHTAR) not in anahtarlar] + yeni
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yeni[0]))
        w.writeheader()
        w.writerows(rs)


if __name__ == "__main__":
    betik_calistir(main)
