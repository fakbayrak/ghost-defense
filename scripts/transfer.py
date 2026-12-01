"""Transfer deneyi (AS2, taslak 6.4): koşullar A–D × eğitim maçı sayısı, IDSSE 7 kat, kurulum A (hayalet).

  A: yalnız IDSSE (sıfırdan) · B: yalnız PFF (ön eğitimli model, eğitim yok) ·
  C: PFF ön eğitim + IDSSE ince ayar · D: PFF + IDSSE birlikte (sıfırdan).
Tüm koşullarda ön eğitim modelindeki PFF şablonu kullanılır. Eğitim maçı sayısı n ∈ {1, 3, 5}: katın eğitim
listesinden kat indisi kadar döndürülmüş ilk n maç; doğrulama ve test maçı her zaman katınki.
Plan: docs/plans/2026-11-19-transfer-hayalet-harita.md.

Kullanım:
    .venv/Scripts/python scripts/transfer.py --devam                    # hepsi (B, C, A, D sırasıyla)
    .venv/Scripts/python scripts/transfer.py --kosul C --mac 1 --kat J03WMX --epoch 2
    # ayar turu Bölüm 2–3 (ayar_turu.py çağırır): ince ayar varyantı / tohum, ayrı CSV
    .venv/Scripts/python scripts/transfer.py --kosul C --mac 1 --dondur --etiket C-dondur --tohum 1         --cikti outputs/sonuclar/ayar/x.csv
    # L4 ön eğitimi (plan 2026-12-01-transfer-l4-3-tohum.md): C / B tohumun kendi checkpoint'iyle
    python scripts/transfer.py --kosul C --mac 3 --tohum 1 --etiket C-og --onegitim outputs/modeller/ayar/onegitim/t1/A_esik0.pt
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
from ghostdef.modeller.transformer import HayaletTransformer, dondur

KOK = Path(__file__).resolve().parents[1] / "outputs"
SONUC = KOK / "sonuclar" / "transfer_idsse.csv"
ONEGITIM = KOK / "modeller" / "onegitim" / "A_esik0.pt"
KURULUM = "A"


def ayar_sec(kosul: str, epoch: int | None, lr: float | None = None, tohum: int = 0) -> EgitimAyari:
    if kosul == "C":   # ince ayar: düşük lr, ısınma yok (epoch başına kosinüs)
        a = EgitimAyari(lr=1e-4, batch=64, epoch=30, sabir=6, bf16=True)
    elif kosul == "D":
        a = EgitimAyari(lr=3e-4, batch=64, epoch=12, sabir=4, isinma=1, bf16=True, kayip_gorunur=True)
    else:              # A: transformer_egit.py ile aynı
        a = EgitimAyari(lr=3e-4, batch=64, epoch=60, sabir=8, isinma=2, bf16=True)
    if epoch:
        a.epoch = epoch
    if lr:
        a.lr = lr
    a.tohum = tohum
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
        model, _ = yukle(a.onegitim, HayaletTransformer, cihaz)
        en_iyi_ep, egitim_maclari, dog_ade = -1, [], np.nan
    else:
        egitim_maclari = egitim_alt_kumesi(kat, kat_no, n)
        idsse = PencereVeriSeti(egitim_maclari, kurulum=KURULUM, adim=5, sablon=sab)
        dog = cihaza(PencereVeriSeti(kat["dogrulama"], kurulum=KURULUM, adim=10, sablon=sab).yigin(), cihaz)
        ayar = ayar_sec(kosul, a.epoch, a.lr, a.tohum)
        torch.manual_seed(ayar.tohum)
        if kosul == "C":
            model, _ = yukle(a.onegitim, HayaletTransformer, cihaz)
            if a.dondur:
                dondur(model, blok=2)
        else:
            model = HayaletTransformer(KURULUM, kare=L).to(cihaz)
        if kosul == "D":
            pff = PencereVeriSeti(pff_egitim, klasor=VERI_KOK / "pff", kurulum=KURULUM, adim=20, sablon=sab)
            egitim_y = TembelYigin([pff, idsse], cihaz)
        else:
            egitim_y = cihaza(idsse.yigin(), cihaz)
        hedef = KOK / "modeller" / "transfer" / f"{a.etiket or kosul}{n}"
        if a.tohum:
            hedef = hedef / f"t{a.tohum}"
        model, gunluk, en_iyi_ep = egit(model, egitim_y, dog, ayar, gunluk_yolu=hedef / f"{test_mac}_gunluk.csv")
        kaydet(hedef / f"{test_mac}.pt", model, ayar,
               {"kat": kat, "egitim_maclari": egitim_maclari, "kosul": kosul,
                "sablon": {"hucum": sab.hucum.tolist(), "savunma": sab.savunma.tolist()}})
        dog_ade = gunluk[en_iyi_ep]["dogrulama_ADE"]
    g = degerlendir(model, test_y, H, L)
    tam = degerlendir(model, test_y, 0, L)
    sure = time.time() - t0
    print(f"{kosul} n={n} {test_mac}: ADE {g['ADE']:.2f} FDE {g['FDE']:.2f} | en iyi epoch {en_iyi_ep}"
          f" | {sure:.0f} s", flush=True)
    ad = a.etiket or kosul
    return {"model": f"Transfer {ad} ({n} maç)" if kosul != "B" else "Transfer B (yalnız PFF)",
            "kurulum": KURULUM, "kosul": kosul, "mac_sayisi": n, "test_mac": test_mac,
            "egitim_maclari": " ".join(egitim_maclari), "pencere": len(test_y["top"]),
            "ADE": g["ADE"], "FDE": g["FDE"], "ADE_tam": tam["ADE"], "en_iyi_epoch": en_iyi_ep,
            "sure_s": round(sure), "dogrulama_ADE": dog_ade, "etiket": a.etiket, "tohum": a.tohum,
            "gpu": torch.cuda.get_device_name() if str(cihaz).startswith("cuda") else "cpu"}


def _anahtar(r):
    return r["kosul"], str(r["mac_sayisi"]), r["test_mac"], r.get("etiket") or "", str(r.get("tohum") or 0)


def sonuclari_yaz(yeni, yol=SONUC):
    eski = []
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            eski = list(csv.DictReader(f))
    anahtar = {_anahtar(r) for r in yeni}
    satirlar = [r for r in eski if _anahtar(r) not in anahtar] + yeni
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:   # eski satırlarda yeni sütunlar boş kalır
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
    # Ayar turu Bölüm 2–3 (plan 2026-11-20-transformer-ayar-turu.md)
    p.add_argument("--lr", type=float, default=None, help="koşulun lr'sini ez")
    p.add_argument("--dondur", action="store_true", help="C: gömmeler + ilk 2 blok donuk")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--etiket", default="", help="koşul adı yerine (ör. C-dondur); model klasörü ve adı")
    p.add_argument("--cikti", type=Path, default=SONUC, help="sonuç CSV'si")
    p.add_argument("--onegitim", type=Path, default=ONEGITIM, help="B / C için ön eğitim checkpoint'i")
    a = p.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    k = torch.load(a.onegitim, map_location="cpu", weights_only=True)
    sab = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
    if a.onegitim != ONEGITIM and ONEGITIM.exists():   # şablon PFF'den deterministik: koşullar aynı şablonu kullanmalı
        s0 = torch.load(ONEGITIM, map_location="cpu", weights_only=True)["sablon"]
        if not all(np.allclose(s0[t], k["sablon"][t], atol=1e-6) for t in ("hucum", "savunma")):
            raise SystemExit(f"{a.onegitim} şablonu {ONEGITIM.name} ile farklı — koşullar aynı şablonu kullanmalı")
    bitmis = set()
    if a.devam and a.cikti.exists():
        with open(a.cikti, encoding="utf-8") as f:
            bitmis = {(r["kosul"], int(r["mac_sayisi"]), r["test_mac"]) for r in csv.DictReader(f)
                      if (r.get("etiket") or "") == a.etiket and str(r.get("tohum") or 0) == str(a.tohum)}
    katlar = [(i, kt) for i, kt in enumerate(mac_disari_katlar(MACLAR)) if a.kat in ("hepsi", kt["test"][0])]
    if not katlar:
        raise SystemExit(f"Bilinmeyen maç: {a.kat}")
    print(f"Cihaz {cihaz} | ön eğitim {a.onegitim} | koşullar {a.kosul} | n {a.mac}", flush=True)
    yeni = []
    for kosul in a.kosul:
        nler = [0] if kosul == "B" else ([5] if kosul == "D" else a.mac)
        for n in nler:
            for kat_no, kat in katlar:
                if (kosul, n, kat["test"][0]) in bitmis:
                    continue
                yeni.append(calistir(kosul, n, kat_no, kat, sab, k["pff_egitim"], a, cihaz))
                sonuclari_yaz(yeni, a.cikti)
    print(f"CSV: {a.cikti}")


if __name__ == "__main__":
    betik_calistir(main)
