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
    sekil(rs, modeller)


def sekil(rs, modeller):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = [("temiz", 0), ("G0.25", 0.25), ("G0.5", 0.5), ("G1", 1), ("G2", 2)]
    fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, kurulum in zip(eks, "AB"):
        for model, kur in modeller:
            if kur != kurulum:
                continue
            x, yv = [], []
            for k, s in sig:
                d = list(dusus(rs, model, kur, k).values()) if k != "temiz" else [0.0]
                if d:
                    x.append(s * 2.5)
                    yv.append(np.mean(d))
            if len(x) > 1:
                ax.plot(x, yv, marker="o", lw=1.5, label=model)
        ax.set(title=f"Kurulum {kurulum}", xlabel="Gürültü medyanı (m)", ylabel="Δ hata (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(KOK / "sonuclar" / "saglamlik.png", dpi=150)
    print(f"\nŞekil: {KOK / 'sonuclar' / 'saglamlik.png'}")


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
