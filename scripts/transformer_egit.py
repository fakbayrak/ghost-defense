"""Hayalet Transformer'ı IDSSE'de bir-maçı-dışarıda-bırak ile eğitir ve test eder (şablon yuvaları).

Kullanım:
    .venv/Scripts/python scripts/transformer_egit.py                     # 7 kat × A, B
    .venv/Scripts/python scripts/transformer_egit.py --kurulum A --etkilesimsiz   # ablasyon
    .venv/Scripts/python scripts/transformer_egit.py --kurulum B --kat J03WMX --epoch 2
    # ayar turu (ayar_turu.py çağırır): hiperparametreler + ayrı CSV + ayrı model klasörü
    .venv/Scripts/python scripts/transformer_egit.py --kurulum A --kat J03WMX --dropout 0.2 --tohum 1         --etiket a1_dropout0.2 --cikti outputs/sonuclar/ayar/x.csv --model-klasor ayar/a1_dropout0.2/t1
Çıktılar: outputs/modeller/<transformer|transformer_etkilesimsiz>/<kurulum>/<test_mac>.pt (+ _gunluk.csv),
          outputs/sonuclar/transformer_idsse.csv (aynı model/kurulum/maç satırı varsa üzerine yazılır).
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
from ghostdef.egitim import EgitimAyari, betik_calistir, cihaza, degerlendir, egit, kaydet, ortak_uret, tahmin_et
from ghostdef.modeller.cvae import HayaletCVAE
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
S_ADAYLARI = (5, 10, 20)   # difüzyon örnekleme adımı (plan 2026-12-03-difuzyon.md)
SONUC = KOK / "sonuclar" / "transformer_idsse.csv"


def varsayilan_ayar(epoch: int, lr: float = 3e-4, wd: float = 1e-4, batch: int = 64, bf16: bool = True,
                    tohum: int = 0) -> EgitimAyari:
    # batch 128 fp32 ≈ 8,3 GB (8 GB'yi aşıp paylaşımlı belleğe taşıyor) → batch 64 + bf16 ≈ 2,6 GB.
    return EgitimAyari(lr=lr, weight_decay=wd, batch=batch, epoch=epoch, sabir=8, isinma=2, bf16=bf16,
                       tohum=tohum)


def gpu_adi(cihaz) -> str:
    return torch.cuda.get_device_name() if str(cihaz).startswith("cuda") else "cpu"


def calistir(kat, kurulum, ayar, cihaz, etkilesim, model_adi, klasor_adi, model_ayar=None, etiket="",
             sinif=HayaletTransformer, baslangic=None):
    sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
    yiginlar = {}
    for ad, maclar, adim in [("egitim", kat["egitim"], 5), ("dogrulama", kat["dogrulama"], 10),
                             ("test", kat["test"], 10)]:
        ds = PencereVeriSeti(maclar, kurulum=kurulum, adim=adim, sablon=sab)
        yiginlar[ad] = cihaza(ds.yigin(), cihaz)
    H, L = ds.gecmis, ds.uzunluk
    ayar.kayip_bas, ayar.metrik_bas = (0 if kurulum == "A" else H), H
    test_mac = kat["test"][0]
    hedef_klasor = KOK / "modeller" / klasor_adi / kurulum
    t0 = time.time()
    torch.manual_seed(ayar.tohum)
    model = sinif(kurulum, kare=L, savunma_etkilesim=etkilesim, **(model_ayar or {})).to(cihaz)
    if baslangic:   # ince ayar: aynı katın önceki modelinin ağırlıklarından başla (Kademe 1b)
        k0 = torch.load(KOK / "modeller" / baslangic / kurulum / f"{test_mac}.pt", map_location=cihaz, weights_only=True)
        assert test_mac in k0["kat"]["test"]
        model.load_state_dict(k0["durum"])
    model, gunluk, en_iyi_ep = egit(model, yiginlar["egitim"], yiginlar["dogrulama"], ayar,
                                    gunluk_yolu=hedef_klasor / f"{test_mac}_gunluk.csv")
    s_dog = {}
    if sinif is HayaletDifuzyon:   # örnekleme adımı S eğitimden sonra doğrulama minSADE ile (yeniden eğitim yok)
        K0, model.K = model.K, ayar.secim_K or model.K   # S seçimi epoch seçimiyle aynı K'da (hız)
        for S in S_ADAYLARI:
            model.S = S
            torch.manual_seed(ayar.tohum)
            s_dog[S] = degerlendir(model, yiginlar["dogrulama"], H, L)
        model.K = K0
        model.S = min(s_dog, key=lambda S: s_dog[S]["minSADE"])
        model.ayar["S"] = model.S
    ek = {"kat": kat, "sablon": {"hucum": sab.hucum.tolist(), "savunma": sab.savunma.tolist()}}
    kaydet(hedef_klasor / f"{test_mac}.pt", model, ayar, ek)
    torch.manual_seed(ayar.tohum)
    t_test = tahmin_et(model, yiginlar["test"])   # üretken modelde iki aralık aynı örneklerden
    g = degerlendir(model, yiginlar["test"], H, L, tahmin=t_test)
    tam = degerlendir(model, yiginlar["test"], 0, L, tahmin=t_test) if kurulum == "A" else {}
    sure = time.time() - t0
    print(f"{kurulum} {test_mac}: ADE {g['ADE']:.2f} FDE {g['FDE']:.2f} | en iyi epoch {en_iyi_ep}"
          f"/{len(gunluk)} | {sure:.0f} s", flush=True)
    r = {"model": model_adi, "kurulum": kurulum, "test_mac": test_mac,
         "pencere": len(yiginlar["test"]["top"]), "ADE": g["ADE"], "FDE": g["FDE"],
         "ADE_tam": tam.get("ADE", np.nan), "en_iyi_epoch": en_iyi_ep, "sure_s": round(sure),
         "dogrulama_ADE": gunluk[en_iyi_ep]["dogrulama_ADE"], "tohum": ayar.tohum, "etiket": etiket,
         "gpu": gpu_adi(cihaz), "torch": torch.__version__}
    if getattr(model, "ortak", False):   # ana ADE/FDE yukarıdaki gibi yalnız savunma (E1); ek: üretilen tüm ajanlar
        tum = {**yiginlar["test"], "uret": ortak_uret(yiginlar["test"])}
        torch.manual_seed(ayar.tohum)
        go = degerlendir(model, tum, H, L)
        r.update(ADE_ortak=go["ADE"], FDE_ortak=go["FDE"])
        if sinif is not HayaletTransformer:
            r.update(minSADE_ortak=go["minSADE"], ortADE_ortak=go["ortADE"])
    if str(cihaz).startswith("cuda"):
        r["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(f"tepe VRAM (ayrılan) {r['tepe_vram_gb']} GB; epoch süreleri günlük CSV'de", flush=True)
    if sinif is not HayaletTransformer:   # üretken: K örnek metrikleri; β seçimi için doğrulama tam K ile bir kez
        torch.manual_seed(ayar.tohum)
        dg = degerlendir(model, yiginlar["dogrulama"], H, L)   # tam K ile
        r.update({k: g[k] for k in ("minADE", "minSADE", "minSFDE", "ortADE", "APD")},
                 dogrulama_minSADE=dg["minSADE"], dogrulama_ortADE=dg["ortADE"], kl=gunluk[en_iyi_ep]["kl"],
                 dogrulama_APD=dg["APD"])
        if s_dog:
            r.update(S=model.S, **{f"dogrulama_minSADE{ayar.secim_K}_S{S}": v["minSADE"] for S, v in s_dog.items()})
    return r


def _anahtar(r):
    return r["model"], r["kurulum"], r["test_mac"], str(r.get("tohum") or 0)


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
    p.add_argument("--kurulum", default="hepsi", choices=["A", "B", "hepsi"])
    p.add_argument("--kat", default="hepsi", help="test maçı kimliği veya 'hepsi'")
    p.add_argument("--epoch", type=int, default=60)
    p.add_argument("--devam", action="store_true", help="CSV'de sonucu olan kat/kurulumları atla")
    p.add_argument("--etkilesimsiz", action="store_true", help="ablasyon: savunmacılar birbirini görmez")
    p.add_argument("--bicim", default="konum", choices=["konum", "adim", "puruzsuz"],
                   help="A çıkış biçimi (plan 2026-12-01-titreme-cikis-bicimi.md)")
    # Ayar turu (plan 2026-11-20-transformer-ayar-turu.md); varsayılanlar mevcut ayarla aynı.
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--ff", type=int, default=256)
    p.add_argument("--blok", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--fp32", action="store_true", help="bf16 autocast kapalı")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--sabir", type=int, default=8, help="erken durdurma sabrı (epoch)")
    p.add_argument("--en-az-epoch", type=int, default=0, help="bu epoch'a kadar erken durma yok")
    p.add_argument("--etiket", default="", help="model adına eklenir (ayar turu adayı)")
    p.add_argument("--cikti", type=Path, default=SONUC, help="sonuç CSV'si")
    p.add_argument("--model-klasor", default=None, help="outputs/modeller altındaki klasör")
    # CVAE (plan 2026-11-27-cvae.md): seçim doğrulama minSADE_K
    p.add_argument("--cvae", action="store_true")
    p.add_argument("--z", type=int, default=32)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--kl-esik", type=float, default=0.0, help="KL tabanı (nat, sahne başına toplam)")
    p.add_argument("--K", type=int, default=20, help="çıkarımda örnek sayısı")
    p.add_argument("--secim-K", type=int, default=5, help="epoch seçiminde doğrulama örnek sayısı (hız)")
    # Difüzyon (plan 2026-12-03-difuzyon.md): seçim doğrulama minSADE_K; S eğitim sonrası S_ADAYLARI'ndan
    p.add_argument("--difuzyon", action="store_true")
    p.add_argument("--tahmin", default="x0", choices=["x0", "v"])
    p.add_argument("--T", type=int, default=100, help="difüzyon adımı (eğitim)")
    p.add_argument("--secim-S", type=int, default=5, help="epoch seçiminde örnekleme adımı (hız)")
    p.add_argument("--ortak", action="store_true",
                   help="ortak üretim: savunma + top dışı hücum (plan 2026-12-10-tepki-veren-hucum.md; yalnız A; "
                        "Transformer'da çıkış 'puruzsuz')")
    p.add_argument("--uret-oranlar", default=None, help="ortak üretim maske oranları, virgülle 4 sayı (varsayılan 0.3,0.3,0.2,0.2)")
    p.add_argument("--ivme-ceza", type=float, default=0.0, help="difüzyon ortak: eşik üstü ivme menteşe kaybı ağırlığı λ (plan kademe1b Adım 2)")
    p.add_argument("--baslangic", default=None, help="outputs/modeller altındaki klasör (<klasör>/<kurulum>/<kat>.pt) ağırlıklarından ince ayar")
    a = p.parse_args()
    if a.ivme_ceza and not (a.ortak and a.difuzyon):
        raise SystemExit("--ivme-ceza yalnız --ortak --difuzyon ile")
    if a.ortak and (a.kurulum != "A" or a.etkilesimsiz or a.cvae):
        raise SystemExit("--ortak yalnız --kurulum A ile, etkileşimsiz/CVAE olmadan")
    if a.ortak and not a.difuzyon:
        a.bicim = "puruzsuz"
    if a.etkilesimsiz:
        model_adi, klasor_adi = "Transformer (etkileşimsiz, şablon)", "transformer_etkilesimsiz"
    elif a.cvae:
        model_adi, klasor_adi = "CVAE (şablon)", "cvae"
    elif a.difuzyon:
        model_adi, klasor_adi = "Difüzyon (şablon)", "difuzyon"
    else:
        model_adi, klasor_adi = "Transformer (şablon)", "transformer"
    if a.ortak:
        model_adi = model_adi.replace(" (şablon)", " ortak (şablon)")
    if a.etiket:
        model_adi = f"{model_adi} [{a.etiket}]"
    if a.model_klasor:
        klasor_adi = a.model_klasor
    model_ayar = dict(d=a.d, ff=a.ff, blok=a.blok, dropout=a.dropout)
    if a.bicim != "konum":
        model_ayar["bicim"] = a.bicim
    if a.ortak:
        model_ayar["ortak"] = True
    sinif = HayaletTransformer
    if a.cvae:
        sinif = HayaletCVAE
        model_ayar.update(z=a.z, beta=a.beta, kl_esik=a.kl_esik, K=a.K)
    if a.difuzyon:
        if a.bicim != "konum":
            raise SystemExit("--difuzyon zaten B-spline uzayında; --bicim verme")
        sinif = HayaletDifuzyon
        model_ayar.update(tahmin=a.tahmin, T=a.T, K=a.K)
        if a.ivme_ceza:
            from tepki_degerlendir import esik_hucum   # eşik E3 ile aynı kaynaktan (gerçek hücum p99,9)
            model_ayar.update(ivme_ceza=a.ivme_ceza, ivme_esik=float(esik_hucum()[1]))
    if a.uret_oranlar:
        model_ayar["uret_oranlar"] = tuple(float(x) for x in a.uret_oranlar.split(","))
    bitmis = set()
    if a.devam and a.cikti.exists():
        with open(a.cikti, encoding="utf-8") as f:
            bitmis = {(r["kurulum"], r["test_mac"]) for r in csv.DictReader(f)
                      if r["model"] == model_adi and str(r.get("tohum") or 0) == str(a.tohum)}
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {cihaz}" + (f" ({torch.cuda.get_device_name()})" if cihaz == "cuda" else ""), flush=True)
    kurulumlar = ["A", "B"] if a.kurulum == "hepsi" else [a.kurulum]
    katlar = [k for k in mac_disari_katlar(MACLAR) if a.kat in ("hepsi", k["test"][0])]
    if not katlar:
        raise SystemExit(f"Bilinmeyen maç: {a.kat}")
    yeni = []
    for kurulum in kurulumlar:
        for kat in katlar:
            if (kurulum, kat["test"][0]) in bitmis:
                print(f"{kurulum} {kat['test'][0]}: zaten var, atlandı")
                continue
            ayar = varsayilan_ayar(a.epoch, a.lr, a.wd, a.batch, not a.fp32, a.tohum)
            ayar.sabir, ayar.en_az_epoch = a.sabir, a.en_az_epoch
            if a.cvae or a.difuzyon:
                ayar.secim_metrik, ayar.secim_K = "minSADE", a.secim_K
            if a.difuzyon:
                ayar.secim_S = a.secim_S
            yeni.append(calistir(kat, kurulum, ayar, cihaz, not a.etkilesimsiz, model_adi, klasor_adi,
                                 model_ayar, a.etiket, sinif, a.baslangic))
            sonuclari_yaz(yeni, a.cikti)   # her kattan sonra yaz: yarıda kesilirse kayıp olmasın
    print(f"CSV: {a.cikti}")


if __name__ == "__main__":
    betik_calistir(main)
