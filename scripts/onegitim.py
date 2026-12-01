"""Hayalet Transformer'ı PFF'de ön eğitir; isteğe bağlı olarak IDSSE'nin 7 maçında ince ayarsız test eder.

Bölme: PFF 64 maç → 56 eğitim / 8 doğrulama (maça göre, sabit tohum). Şablon PFF eğitim maçlarından
öğrenilir ve IDSSE testine de aynı şablon uygulanır (yuva anlamı aynı kalsın). Kayıp ve doğrulama ADE'si
yalnız VISIBLE savunma konumlarında; doğrulama kümesi tüm eşiklerde aynı (eşik 0) → eşik seçimi PFF
doğrulamasıyla yapılır, IDSSE sayıları yalnız raporlanır.

Kullanım:
    .venv/Scripts/python scripts/onegitim.py --esik 0 0.5 0.7 --test-idsse
    .venv/Scripts/python scripts/onegitim.py --esik 0.5 --epoch 1 --mac-sayisi 6     # hızlı deneme
    # L4, 3 tohum (ayar_turu.py --asama o çağırır; plan 2026-12-01-transfer-l4-3-tohum.md); PFF bölmesi sabit
    python scripts/onegitim.py --esik 0 --test-idsse --tohum 1 --model-klasor ayar/onegitim/t1 --cikti outputs/sonuclar/ayar/og_t1.csv
Çıktılar: outputs/modeller/onegitim/<kurulum>_esik<e>.pt (+ _gunluk.csv),
          outputs/sonuclar/onegitim_idsse.csv (model/kurulum/maç satırı varsa üzerine yazılır).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef.data.idsse import MACLAR as IDSSE_MACLAR
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import (EgitimAyari, TembelYigin, betik_calistir, cihaza, degerlendir, egit,
                             kaydet)
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
SONUC = KOK / "sonuclar" / "onegitim_idsse.csv"
PFF = VERI_KOK / "pff"
N_DOGRULAMA, TOHUM = 8, 0


def pff_bolme(mac_sayisi: int | None = None):
    maclar = sorted(p.stem for p in PFF.glob("*.npz"))
    sira = [maclar[i] for i in np.random.default_rng(TOHUM).permutation(len(maclar))]
    if mac_sayisi:                       # hızlı deneme: az maç
        sira = sira[:mac_sayisi]
    n_dog = min(N_DOGRULAMA, max(1, len(sira) // 4))
    return sorted(sira[n_dog:]), sorted(sira[:n_dog])


def calistir(esik, kurulum, egitim_mac, dog_mac, sab, a, cihaz):
    ad = f"{kurulum}_esik{esik:g}"
    model_adi = f"Transformer PFF ön eğitim (eşik {esik:g}, ince ayarsız)"
    ds = PencereVeriSeti(egitim_mac, klasor=PFF, kurulum=kurulum, adim=a.adim, sablon=sab,
                         gorunur_esik=esik)
    dog = PencereVeriSeti(dog_mac, klasor=PFF, kurulum=kurulum, adim=20, sablon=sab)
    print(f"[{ad}] eğitim {len(ds)} pencere ({len(egitim_mac)} maç), doğrulama {len(dog)}", flush=True)
    H, L = ds.gecmis, ds.uzunluk
    ayar = EgitimAyari(lr=3e-4, batch=64, epoch=a.epoch, sabir=a.sabir, isinma=1, bf16=True,
                       kayip_gorunur=True, kayip_bas=0 if kurulum == "A" else H, metrik_bas=H)
    ayar.tohum = a.tohum   # yalnız model başlatma / karıştırma; PFF bölmesi TOHUM ile sabit
    torch.manual_seed(ayar.tohum)
    model = HayaletTransformer(kurulum, kare=L).to(cihaz)
    hedef = KOK / "modeller" / a.model_klasor
    t0 = time.time()
    model, gunluk, en_iyi_ep = egit(model, TembelYigin(ds, cihaz), cihaza(dog.yigin(), cihaz), ayar,
                                    gunluk_yolu=hedef / f"{ad}_gunluk.csv", ilerleme=True)
    pff_ade = min(g["dogrulama_ADE"] for g in gunluk)
    kaydet(hedef / f"{ad}.pt", model, ayar,
           {"pff_egitim": egitim_mac, "pff_dogrulama": dog_mac, "gorunur_esik": esik,
            "sablon": {"hucum": sab.hucum.tolist(), "savunma": sab.savunma.tolist()}})
    sure = time.time() - t0
    print(f"[{ad}] PFF doğrulama ADE (görünür) {pff_ade:.2f} | en iyi epoch {en_iyi_ep}/{len(gunluk)}"
          f" | {sure:.0f} s", flush=True)
    satirlar = []
    if a.test_idsse:
        for m in IDSSE_MACLAR:
            y = cihaza(PencereVeriSeti([m], kurulum=kurulum, adim=10, sablon=sab).yigin(), cihaz)
            g = degerlendir(model, y, H, L)
            tam = degerlendir(model, y, 0, L) if kurulum == "A" else {}
            print(f"[{ad}] IDSSE {m}: ADE {g['ADE']:.2f} FDE {g['FDE']:.2f}", flush=True)
            satirlar.append({"model": model_adi, "kurulum": kurulum, "test_mac": m,
                             "pencere": len(y["top"]), "ADE": g["ADE"], "FDE": g["FDE"],
                             "ADE_tam": tam.get("ADE", np.nan), "en_iyi_epoch": en_iyi_ep,
                             "sure_s": round(sure), "gorunur_esik": esik, "egitim_pencere": len(ds),
                             "pff_dogrulama_ADE": pff_ade, "tohum": a.tohum, "etiket": "og",
                             "gpu": torch.cuda.get_device_name() if str(cihaz).startswith("cuda") else "cpu"})
    return satirlar


def sonuclari_yaz(yeni, yol=SONUC):
    eski = []
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            eski = list(csv.DictReader(f))
    anahtar = {(r["model"], r["kurulum"], r["test_mac"]) for r in yeni}
    satirlar = [r for r in eski if (r["model"], r["kurulum"], r["test_mac"]) not in anahtar] + yeni
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yeni[0]))
        w.writeheader()
        w.writerows(satirlar)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--esik", type=float, nargs="+", default=[0.0, 0.5, 0.7])
    p.add_argument("--kurulum", default="A", choices=["A", "B"])
    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--sabir", type=int, default=4)
    p.add_argument("--adim", type=int, default=10, help="eğitim penceresi adımı (kare)")
    p.add_argument("--test-idsse", action="store_true")
    p.add_argument("--mac-sayisi", type=int, default=None, help="hızlı deneme için PFF maç sayısı")
    p.add_argument("--tohum", type=int, default=0, help="model başlatma tohumu (PFF bölmesi sabit)")
    p.add_argument("--model-klasor", default="onegitim", help="outputs/modeller altındaki klasör")
    p.add_argument("--cikti", type=Path, default=SONUC, help="sonuç CSV'si")
    a = p.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    egitim_mac, dog_mac = pff_bolme(a.mac_sayisi)
    t0 = time.time()
    sab = Sablon.ogren(egitim_mac, PFF)
    print(f"Cihaz {cihaz} | PFF {len(egitim_mac)}/{len(dog_mac)} maç | şablon {time.time() - t0:.0f} s "
          f"(tur {sab.tur})", flush=True)
    yeni = []
    for esik in a.esik:
        yeni += calistir(esik, a.kurulum, egitim_mac, dog_mac, sab, a, cihaz)
        if yeni:
            sonuclari_yaz(yeni, a.cikti)
    if yeni:
        print(f"CSV: {a.cikti}")


if __name__ == "__main__":
    betik_calistir(main)
