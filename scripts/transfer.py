"""Transfer deneyi (AS2, taslak 6.4): koşullar A–D × eğitim maçı sayısı, IDSSE 7 kat, kurulum A (hayalet).

  A: yalnız IDSSE (sıfırdan) · B: yalnız PFF (ön eğitimli model, eğitim yok) ·
  C: PFF ön eğitim + IDSSE ince ayar · D: PFF + IDSSE birlikte (sıfırdan).
Tüm koşullarda ön eğitim modelindeki PFF şablonu kullanılır. Eğitim maçı sayısı n ∈ {1, 3, 5}: katın eğitim
listesinden kat indisi kadar döndürülmüş ilk n maç; doğrulama ve test maçı her zaman katınki.
Plan: docs/plans/2026-11-19-transfer-hayalet-harita.md.

Kullanım:
    .venv/Scripts/python scripts/transfer.py --devam                    # hepsi (B, C, A, D sırasıyla)
    .venv/Scripts/python scripts/transfer.py --kosul C --mac 1 --kat J03WMX --epoch 2
Çıktılar: outputs/modeller/transfer/<koşul><n>/<test_mac>.pt (+ _gunluk.csv),
          outputs/sonuclar/transfer_idsse.csv (koşul/n/maç satırı varsa üzerine yazılır).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import (EgitimAyari, TembelYigin, betik_calistir, cihaza, degerlendir, egit,
                             kaydet, yukle)
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
SONUC = KOK / "sonuclar" / "transfer_idsse.csv"
ONEGITIM = KOK / "modeller" / "onegitim" / "A_esik0.pt"
KURULUM = "A"


def ayar_sec(kosul: str, epoch: int | None) -> EgitimAyari:
    if kosul == "C":   # ince ayar: düşük lr, ısınma yok (epoch başına kosinüs)
        a = EgitimAyari(lr=1e-4, batch=64, epoch=30, sabir=6, bf16=True)
    elif kosul == "D":
        a = EgitimAyari(lr=3e-4, batch=64, epoch=12, sabir=4, isinma=1, bf16=True, kayip_gorunur=True)
    else:              # A: transformer_egit.py ile aynı
        a = EgitimAyari(lr=3e-4, batch=64, epoch=60, sabir=8, isinma=2, bf16=True)
    if epoch:
        a.epoch = epoch
    a.kayip_bas, a.metrik_bas = 0, 20
    return a


def egitim_alt_kumesi(kat: dict, kat_no: int, n: int) -> list:
    e = kat["egitim"]
    return [e[(kat_no + j) % len(e)] for j in range(n)]


def calistir(kosul, n, kat_no, kat, sab, pff_egitim, a, cihaz):
    test_mac = kat["test"][0]
    t0 = time.time()
    test = PencereVeriSeti(kat["test"], kurulum=KURULUM, adim=10, sablon=sab)
    H, L = test.gecmis, test.uzunluk
    test_y = cihaza(test.yigin(), cihaz)
    if kosul == "B":
        model, _ = yukle(ONEGITIM, HayaletTransformer, cihaz)
        en_iyi_ep, egitim_maclari = -1, []
    else:
        egitim_maclari = egitim_alt_kumesi(kat, kat_no, n)
        idsse = PencereVeriSeti(egitim_maclari, kurulum=KURULUM, adim=5, sablon=sab)
        dog = cihaza(PencereVeriSeti(kat["dogrulama"], kurulum=KURULUM, adim=10, sablon=sab).yigin(), cihaz)
        ayar = ayar_sec(kosul, a.epoch)
        torch.manual_seed(ayar.tohum)
        if kosul == "C":
            model, _ = yukle(ONEGITIM, HayaletTransformer, cihaz)
        else:
            model = HayaletTransformer(KURULUM, kare=L).to(cihaz)
        if kosul == "D":
            pff = PencereVeriSeti(pff_egitim, klasor=VERI_KOK / "pff", kurulum=KURULUM, adim=20, sablon=sab)
            egitim_y = TembelYigin([pff, idsse], cihaz)
        else:
            egitim_y = cihaza(idsse.yigin(), cihaz)
        hedef = KOK / "modeller" / "transfer" / f"{kosul}{n}"
        model, gunluk, en_iyi_ep = egit(model, egitim_y, dog, ayar, gunluk_yolu=hedef / f"{test_mac}_gunluk.csv")
        kaydet(hedef / f"{test_mac}.pt", model, ayar,
               {"kat": kat, "egitim_maclari": egitim_maclari, "kosul": kosul,
                "sablon": {"hucum": sab.hucum.tolist(), "savunma": sab.savunma.tolist()}})
    g = degerlendir(model, test_y, H, L)
    tam = degerlendir(model, test_y, 0, L)
    sure = time.time() - t0
    print(f"{kosul} n={n} {test_mac}: ADE {g['ADE']:.2f} FDE {g['FDE']:.2f} | en iyi epoch {en_iyi_ep}"
          f" | {sure:.0f} s", flush=True)
    return {"model": f"Transfer {kosul} ({n} maç)" if kosul != "B" else "Transfer B (yalnız PFF)",
            "kurulum": KURULUM, "kosul": kosul, "mac_sayisi": n, "test_mac": test_mac,
            "egitim_maclari": " ".join(egitim_maclari), "pencere": len(test_y["top"]),
            "ADE": g["ADE"], "FDE": g["FDE"], "ADE_tam": tam["ADE"], "en_iyi_epoch": en_iyi_ep,
            "sure_s": round(sure)}


def sonuclari_yaz(yeni):
    eski = []
    if SONUC.exists():
        with open(SONUC, encoding="utf-8") as f:
            eski = list(csv.DictReader(f))
    anahtar = {(r["kosul"], str(r["mac_sayisi"]), r["test_mac"]) for r in yeni}
    satirlar = [r for r in eski if (r["kosul"], r["mac_sayisi"], r["test_mac"]) not in anahtar] + yeni
    SONUC.parent.mkdir(parents=True, exist_ok=True)
    with open(SONUC, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yeni[0]))
        w.writeheader()
        w.writerows(satirlar)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kosul", nargs="+", default=["B", "C", "A", "D"], choices=["A", "B", "C", "D"])
    p.add_argument("--mac", type=int, nargs="+", default=[5, 3, 1], help="eğitim maçı sayıları (D yalnız 5)")
    p.add_argument("--kat", default="hepsi", help="test maçı kimliği veya 'hepsi'")
    p.add_argument("--epoch", type=int, default=None, help="koşulun varsayılan epoch sınırını ez (deneme)")
    p.add_argument("--devam", action="store_true", help="CSV'de sonucu olanları atla")
    a = p.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    k = torch.load(ONEGITIM, map_location="cpu", weights_only=True)
    sab = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
    bitmis = set()
    if a.devam and SONUC.exists():
        with open(SONUC, encoding="utf-8") as f:
            bitmis = {(r["kosul"], int(r["mac_sayisi"]), r["test_mac"]) for r in csv.DictReader(f)}
    katlar = [(i, kt) for i, kt in enumerate(mac_disari_katlar(MACLAR)) if a.kat in ("hepsi", kt["test"][0])]
    if not katlar:
        raise SystemExit(f"Bilinmeyen maç: {a.kat}")
    print(f"Cihaz {cihaz} | şablon {ONEGITIM.name} | koşullar {a.kosul} | n {a.mac}", flush=True)
    yeni = []
    for kosul in a.kosul:
        nler = [0] if kosul == "B" else ([5] if kosul == "D" else a.mac)
        for n in nler:
            for kat_no, kat in katlar:
                if (kosul, n, kat["test"][0]) in bitmis:
                    continue
                yeni.append(calistir(kosul, n, kat_no, kat, sab, k["pff_egitim"], a, cihaz))
                sonuclari_yaz(yeni)
    print(f"CSV: {SONUC}")


if __name__ == "__main__":
    betik_calistir(main)
