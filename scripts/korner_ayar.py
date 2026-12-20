"""Korner K3b: difüzyon ayar turu, durdurulabilir (plan 2026-12-17-korner-duran-top).
Seçim kuralı (sonuçlardan önce): ölçüt = PFF doğrulama KORNER eşleştirilmiş ortADE (örnek ağırlıklı kat ortalaması); IDSSE ve serbest vuruş seçimde yok.
 Aşama 1: adaylar kat 0'da eğitilir; kat 0'da en iyiden ≤0,05 m geride kalanlar kat 2'de de eğitilir (süre bütçesi); referans = mevcut ayarsız difüzyon (aynı katlar). En iyi 2 aday (referanstan iyi olanlar) ilerler.
 Aşama 2: ilerleyenler kat 1 ve 3'te de eğitilir; 4 kat ortalaması en düşük olan seçilir; referansı ≥0,05 m geçmezse referans kalır.
 DDIM adım sayısı {10,25,50}: eğitimsiz, seçilen model + referans için 4 kat PFF doğrulama korner ortADE'siyle seçilir.
Durdurma: outputs/korner/DURDUR (epoch/koşu arası); PID outputs/korner/calisan.pid; --devam biten katları atlar.
Kullanım: python scripts/korner_ayar.py --asama 1|2|ddim|son [--devam] [--duman]
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import korner_ortak as ko
from ghostdef.egitim import betik_calistir

DURDUR, PID = ko.CIKTI / "DURDUR", ko.CIKTI / "calisan.pid"
AYAR = ko.CIKTI / "ayar"
SEC_KATLAR, ESIK, ELEME_FARK = (0, 2), 0.05, 0.05
UZUN = dict(epoch=2500, sabir=400)          # referans 1500/300 idi; süre etkisi `ref_uzun` adayıyla ayrılır
ADAY = {
    "ref_uzun": dict(lr=5e-4, kw={}),
    "lr2e-4": dict(lr=2e-4, kw={}),
    "lr1e-3": dict(lr=1e-3, kw={}),
    "d128": dict(lr=5e-4, kw=dict(d=128)),
    # "k4": dict(lr=5e-4, kw=dict(kat=4)),   # kat 0 epoch 962/2500 ve ara doğrulama 4,30-4,39 (diğerleri ~4,1) iken GPU paylaşımı yavaşlatınca bütçe için bırakıldı (ckpt ayar/k4/)
}


def kos(ad, k, P, I, katlar, a, duman):
    """Bir aday × kat; CSV `ayar/<ad>/korner_kat{k}_ayar_<ad>.csv`; ağırlık aynı klasörde."""
    kl = AYAR / ad / ("duman" if duman else "")
    csv_y = kl / f"korner_kat{k}_ayar_{ad}.csv"
    if a.devam and csv_y.exists():
        print(f"{ad} kat {k}: bitmiş, atlandı", flush=True)
        return
    if DURDUR.exists():
        raise ko.Durduruldu(f"DURDUR görüldü ({ad} kat {k} başlamadan)")
    c = ADAY[ad]
    ep = dict(UZUN, epoch=2) if duman else UZUN
    ckpt = kl / f"ckpt_kat{k}.pt"
    if not a.devam and ckpt.exists():
        ckpt.unlink()
    kt = katlar[k]
    t0 = time.time()
    print(f"== {ad} kat {k} lr {c['lr']} kw {c['kw']}", flush=True)
    model, durum = ko.egit_kat("difuzyon", ko.altkume(P, kt["egt"]), ko.altkume(P, kt["dog"]), ckpt, DURDUR, tohum=k, cihaz=a.cihaz,
                               secim_her=1 if duman else 5, lr=c["lr"], model_kw=c["kw"], **ep)
    tah = lambda D: model.uret(D, a.cihaz, K=20, tohum=1234)
    sat = ko.kat_degerlendir(k, f"ayar_{ad}", P, I, kt["dog"], tah, klasor=kl)
    ko.csv_yaz(kl / f"gunluk_kat{k}.csv", durum["gunluk"])
    torch.save(model.state_dict(), kl / f"agirlik_kat{k}.pt")
    ckpt.unlink(missing_ok=True)
    r = [s for s in sat if s["veri"] == "pff_dog" and s["tur"] == "korner"][0]
    print(f"  PFF dog korner ortADE {r['ortADE']:.3f} minK {r['minK']:.3f} (en iyi epoch {durum['en_iyi_ep'] + 1}/{durum['ep']}) [{time.time() - t0:.0f} s]", flush=True)


def oku_csv(yol):
    return list(csv.DictReader(open(yol, encoding="utf-8"))) if yol.exists() else []


def pff_korner(satirlar):
    r = [s for s in satirlar if s["veri"] == "pff_dog" and s["tur"] == "korner"]
    return r[0] if r else None


def aday_katlari(ad, katlar):
    """{kat: PFF doğ. korner satırı}; ad 'ref' = mevcut ayarsız difüzyon."""
    cikti = {}
    for k in katlar:
        y = ko.SONUC / f"korner_kat{k}_difuzyon.csv" if ad == "ref" else AYAR / ad / f"korner_kat{k}_ayar_{ad}.csv"
        s = pff_korner(oku_csv(y))
        if s:
            cikti[k] = s
    return cikti


def ort(d):
    n = np.array([float(s["n"]) for s in d.values()])
    return float((np.array([float(s["ortADE"]) for s in d.values()]) * n).sum() / n.sum())


def tablo(katlar_listesi, adaylar):
    satir = []
    for ad in ["ref"] + adaylar:
        d = aday_katlari(ad, katlar_listesi)
        if len(d) == len(katlar_listesi):
            satir.append(dict(aday=ad, katlar=",".join(map(str, katlar_listesi)), pff_dog_korner_ortADE=ort(d),
                              pff_dog_korner_minK=float(np.mean([float(s["minK"]) for s in d.values()])),
                              **{f"kat{k}": float(d[k]["ortADE"]) for k in d}))
    return sorted(satir, key=lambda r: r["pff_dog_korner_ortADE"])


def ayar_csv(satir, ad):
    ko.csv_yaz(ko.SONUC / ad, satir)
    for r in satir:
        print(f"  {r['aday']:<9} katlar {r['katlar']}: ortADE {r['pff_dog_korner_ortADE']:.3f} minK {r['pff_dog_korner_minK']:.3f}")


def yukle(ad, k, cihaz, S=25):
    kw = {} if ad == "ref" else ADAY[ad]["kw"]
    m = ko.KornerDifuzyon(S=S, **kw).to(cihaz)
    y = ko.CIKTI / f"agirlik_difuzyon_kat{k}.pt" if ad == "ref" else AYAR / ad / f"agirlik_kat{k}.pt"
    m.load_state_dict(torch.load(y, map_location=cihaz))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True, choices=["1", "2", "ddim", "son"])
    ap.add_argument("--devam", action="store_true")
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ko.CIKTI.mkdir(parents=True, exist_ok=True)
    if DURDUR.exists():
        print(f"{DURDUR} var: başlatılmadı.")
        raise SystemExit(3)
    PID.write_text(str(os.getpid()))
    P, I, katlar = ko.veri_yukle()
    t0 = time.time()
    try:
        if a.asama == "1":
            for ad in ADAY:
                kos(ad, SEC_KATLAR[0], P, I, katlar, a, a.duman)
            # süre bütçesi: ikinci seçim katı yalnız ilk katta en iyiden ≤ ELEME_FARK m geride kalanlar için (ref hariç aday süzgeci)
            ilk = {ad: float(aday_katlari(ad, [SEC_KATLAR[0]])[SEC_KATLAR[0]]["ortADE"]) for ad in ADAY} if not a.duman else {ad: 0.0 for ad in ADAY}
            for ad in ADAY:
                if ilk[ad] <= min(ilk.values()) + ELEME_FARK:
                    kos(ad, SEC_KATLAR[1], P, I, katlar, a, a.duman)
                else:
                    print(f"{ad}: kat {SEC_KATLAR[0]}'da {ilk[ad]:.3f} > en iyi + {ELEME_FARK}; kat {SEC_KATLAR[1]} atlandı", flush=True)
            if not a.duman:
                ayar_csv(tablo(list(SEC_KATLAR), list(ADAY)), "korner_ayar_asama1.csv")
        elif a.asama == "2":
            t1 = tablo(list(SEC_KATLAR), list(ADAY))
            ref = next(r for r in t1 if r["aday"] == "ref")["pff_dog_korner_ortADE"]
            fin = [r["aday"] for r in t1 if r["aday"] != "ref" and r["pff_dog_korner_ortADE"] < ref][:2]
            print("aşama 2 adayları:", fin, flush=True)
            for k in (1, 3):
                for ad in fin:
                    kos(ad, k, P, I, katlar, a, a.duman)
            if not a.duman:
                ayar_csv(tablo([0, 1, 2, 3], fin), "korner_ayar_asama2.csv")
        elif a.asama == "ddim":
            t2 = oku_csv(ko.SONUC / "korner_ayar_asama2.csv")
            ref = float(next(r for r in t2 if r["aday"] == "ref")["pff_dog_korner_ortADE"])
            en = next((r for r in t2 if r["aday"] != "ref"), None)                 # 4 kat ortalaması en düşük aday
            adaylar = ["ref"] + ([en["aday"]] if en and float(en["pff_dog_korner_ortADE"]) <= ref - ESIK else [])
            sat = []
            for ad in adaylar:
                for S in (10, 25, 50):
                    h, n = [], []
                    for k in range(4):
                        m = yukle(ad, k, a.cihaz, S)
                        Dv = ko.altkume(P, katlar[k]["dog"])
                        kor = Dv["tur"] == 0
                        tah = m.uret(ko.altkume(Dv, np.flatnonzero(kor)), a.cihaz, K=20, tohum=1234)
                        e = ko.hata_tablosu(tah, ko.altkume(Dv, np.flatnonzero(kor)))
                        h.append(e.mean() * kor.sum()); n.append(kor.sum())
                    sat.append(dict(aday=ad, ddim_adim=S, pff_dog_korner_ortADE=float(sum(h) / sum(n))))
                    print(f"  {ad} S={S}: {sat[-1]['pff_dog_korner_ortADE']:.3f}", flush=True)
            ko.csv_yaz(ko.SONUC / "korner_ayar_ddim.csv", sat)
        else:   # son: seçilen (aday, S) ile difuzyon_ayarli, tüm katlar → korner_kat{k}_difuzyon_ayarli.csv
            sec = oku_csv(ko.SONUC / "korner_ayar_ddim.csv")
            b = min(sec, key=lambda r: float(r["pff_dog_korner_ortADE"]))
            ad, S = b["aday"], int(b["ddim_adim"])
            print(f"seçilen: aday {ad} DDIM {S}", flush=True)
            for k in range(4):
                m = yukle(ad, k, a.cihaz, S)
                ko.kat_degerlendir(k, "difuzyon_ayarli", P, I, katlar[k]["dog"], lambda D: m.uret(D, a.cihaz, K=20, tohum=1234))
            ko.csv_yaz(ko.SONUC / "korner_ayar_secim.csv", [dict(aday=ad, ddim_adim=S, pff_dog_korner_ortADE=b["pff_dog_korner_ortADE"])])
    except ko.Durduruldu as e:
        print(f"DURDURULDU: {e}", flush=True)
        PID.unlink(missing_ok=True)
        raise SystemExit(3)
    PID.unlink(missing_ok=True)
    print(f"bitti [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    betik_calistir(main)
