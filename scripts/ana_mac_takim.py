"""Ana deney adım 5: IDSSE'de pencereleri savunan takıma göre ayırıp ADE ölçer (plan 2026-12-07-ana-deney-sonuclari.md).

Düsseldorf maçlarında (J03WOH..J03WR9) Düsseldorf = ev sahibi = takım 0 (idsse.py: ev → 0, deplasman → 1);
`seg_hucum_takim == 1` → Düsseldorf savunuyor. J03WMX/J03WN1 (Köln, Bochum) için ayrım yok → bu betik yalnız Düsseldorf maçlarını koşar (diğer ikisinin maç başına ADE'si saglamlik.csv temiz koşulundan).
Değerlendirme saglamlik.py'nin temiz koşuluyla aynı yoldan (aynı modeller, adim=10, torch.manual_seed(0), tam maç
tahmini bir kez) → "hepsi" satırı saglamlik.csv'nin temiz satırıyla birebir tutmalı (betik uyarır).

Kullanım:
    .venv/Scripts/python scripts/ana_mac_takim.py [--devam] [--kat J03WOH] [--model Difüzyon]
Çıktı: outputs/sonuclar/ana_mac_takim.csv (model, kurulum, tohum, test_mac, takim, pencere, ADE, minSADE, ortADE, APD).
"""
import argparse
import csv
import time

import numpy as np
import torch

from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, degerlendir, dilim, tahmin_et, yukle
from ghostdef.baseline.basit import TopaGoreRolOrtalamasi
from saglamlik import AGLAR, ayir
from sifir_atis import KOK, MOD, sablon_al

CSV = KOK / "sonuclar" / "ana_mac_takim.csv"
SAGLAMLIK = KOK / "sonuclar" / "saglamlik.csv"
ANAHTAR = ("model", "kurulum", "tohum", "test_mac", "takim")
DUSSELDORF = {"J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"}
# A kurulumu ana model satırları (saglamlik.AGLAR adlarından); baseline ayrıca
SECILEN = ("Transformer (şablon, L4, lr 1e-4)", "LSTM (şablon, L4)", "CVAE (L4)", "Difüzyon (L4)",
           "Transfer C-og (5 maç, L4)", "Transfer D (5 maç, L4)")
ALANLAR = ("ADE", "minSADE", "ortADE", "APD")


def satirlar(ad, kur, m, y, t, seg_takim, H, L, model):
    """Üç alt küme: hepsi / Düsseldorf savunurken / rakip savunurken."""
    aile, tohum = ayir(ad)
    n = len(y["top"])
    hucum = seg_takim[y["segment"].cpu().numpy()]
    altlar = {"hepsi": np.ones(n, bool), "dusseldorf_savunur": hucum == 1, "rakip_savunur": hucum == 0}
    for ad_, secim in altlar.items():
        idx = torch.from_numpy(np.flatnonzero(secim)).to(t.device)
        g = degerlendir(model, dilim(y, idx), H, L, tahmin=t[idx])
        yield {"model": aile, "kurulum": kur, "tohum": tohum, "test_mac": m, "takim": ad_, "pencere": int(secim.sum()),
               **{k: g.get(k, np.nan) for k in ALANLAR}}


def oku():
    if not CSV.exists():
        return []
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yaz(rs):
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devam", action="store_true")
    p.add_argument("--kat")
    p.add_argument("--model", help="adında bu geçen modeller")
    a = p.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    bitmis = {tuple(r[k] for k in ANAHTAR) for r in oku()} if a.devam else set()
    rs = oku() if a.devam else []
    t0 = time.time()
    for kat in [k for k in mac_disari_katlar(MACLAR) if k["test"][0] in DUSSELDORF and (not a.kat or k["test"][0] == a.kat)]:
        m = kat["test"][0]
        seg_takim = np.load(VERI_KOK / "idsse" / f"{m}.npz")["seg_hucum_takim"]
        for ad, sinif, kur, yol in AGLAR:
            if ad.split(" · ")[0] not in SECILEN or kur != "A" or (a.model and a.model not in ad):
                continue
            aile, tohum = ayir(ad)
            if (aile, kur, str(tohum), m, "hepsi") in bitmis:
                continue
            model, ka = yukle(MOD / yol.format(kat=m), sinif, cihaz)
            ds = PencereVeriSeti([m], kurulum=kur, adim=10, sablon=sablon_al(ka))
            y = cihaza(ds.yigin(), cihaz)
            torch.manual_seed(0)
            t = tahmin_et(model, y)
            rs += list(satirlar(ad, kur, m, y, t, seg_takim, ds.gecmis, ds.uzunluk, model))
            yaz(rs)
            print(f"{ad} {m}: tamam ({time.time() - t0:.0f} s)", flush=True)
        if not a.model and ("Topa göre rol ort. (şablon)", "A", "0", m, "hepsi") not in bitmis:
            sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
            b = TopaGoreRolOrtalamasi().fit(PencereVeriSeti(kat["egitim"], sablon=sab))
            ds = PencereVeriSeti([m], kurulum="A", adim=10, sablon=sab)
            y = ds.yigin()
            t = b.tahmin(y)
            rs += list(satirlar("Topa göre rol ort. (şablon)", "A", m, y, t, seg_takim, ds.gecmis, ds.uzunluk, None))
            yaz(rs)
    print(f"CSV: {CSV} ({len(rs)} satır, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    betik_calistir(main)
