"""Gerçekçilik ölçütleri: kayıtlı modeller + baseline'lar + gerçek, katın IDSSE test maçında
(plan docs/plans/2026-11-30-gercekcilik-olcutleri.md). Ölçüm son 3 s'de; ölçütler `ghostdef.gercekcilik`.

Kullanım:
    .venv/Scripts/python scripts/gercekcilik.py --devam            # L4 modelleri (outputs/modeller/ayar/…, 3 tohum)
    .venv/Scripts/python scripts/gercekcilik.py --yerel --devam    # eski yerel modeller (geliştirme)
    .venv/Scripts/python scripts/gercekcilik.py --ozet             # 3 tohum ortalama ± std + AS1 kuralı (21 çift)
    .venv/Scripts/python scripts/gercekcilik.py --esik             # hız/ivme eşiklerini IDSSE'den hesapla
    .venv/Scripts/python scripts/gercekcilik.py --bolum dogrulama --bicim-modelleri --sg   # çıkış biçimi kararı
                                                                        # (plan 2026-12-01-titreme-cikis-bicimi.md)
    .venv/Scripts/python scripts/gercekcilik.py --veri metrica --devam   # sıfır atış: kat modelleri Metrica'nın 3 maçında
                                                                        # (plan 2026-12-01-gercekcilik-metrica.md)
Dosyası olmayan model atlanır (c3 bitmeden de koşulabilir; --devam ile sonra tamamlanır).
Çıktı: outputs/sonuclar/gercekcilik.csv | gercekcilik_metrica.csv (anahtar: model, kurulum, tohum, kat_modeli, test_mac;
satırlar üzerine yazılır). Özet kat başına test maçlarının ortalamasını alır (IDSSE 1, Metrica 3 maç).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ghostdef import gercekcilik as gc
from ghostdef import metrikler
from ghostdef.baseline.basit import SabitHiz, TopaGoreRolOrtalamasi
from ghostdef.data import metrica
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.pencere import SAV, VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, hedef_maskesi, tahmin_et, yukle
from ghostdef.modeller.cvae import HayaletCVAE
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.lstm import RolLSTM
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
MOD = KOK / "modeller"
CSV = {"idsse": KOK / "sonuclar" / "gercekcilik.csv", "metrica": KOK / "sonuclar" / "gercekcilik_metrica.csv",
       "dogrulama": KOK / "sonuclar" / "gercekcilik_dogrulama.csv"}
SG = (9, 2)   # Savitzky–Golay pencere (kare) ve derece; önceden sabit (plan 2026-12-01-titreme-cikis-bicimi.md)
ANAHTAR = ("model", "kurulum", "tohum", "kat_modeli", "test_mac")
GERCEK, TR, CV, CV_ORT = "Gerçek", "Transformer", "CVAE", "CVAE (örnek ort.)"
DF, DF_ORT, TR_P = "Difüzyon", "Difüzyon (örnek ort.)", "Transformer (puruzsuz)"
ORNEK_ORT = {HayaletCVAE: CV_ORT, HayaletDifuzyon: DF_ORT}   # üretkenler: ayrıca örnek ortalaması satırı

# (ad, sınıf, kurulum, tohum, yol şablonu) — L4: ayar turu klasörleri (sifir_atis.py L4_AGLARI ile aynı düzen)
L4 = [(ad, sinif, kur, t, f"ayar/{klasor}/t{t}/{kur}/{{kat}}.pt") for t in (0, 1, 2) for ad, sinif, kur, klasor in [
    ("LSTM", RolLSTM, "A", "lstm"), ("LSTM", RolLSTM, "B", "lstm"),
    (TR, HayaletTransformer, "A", "a3_lr1e-4"), (TR, HayaletTransformer, "B", "a0_varsayilan"),
    (CV, HayaletCVAE, "A", "cv_b1_e2"), (CV, HayaletCVAE, "B", "cv_b1_e2"),
    (DF, HayaletDifuzyon, "A", "d3_v"), (DF, HayaletDifuzyon, "B", "d3_v_lr0.0003")]] + [
    (TR_P, HayaletTransformer, "A", 0, "ayar/a3_puruzsuz/t0/A/{kat}.pt")]   # AS1 karşılaştırması (yalnız t0)
YEREL = [(ad + " (yerel)", sinif, kur, 0, f"{klasor}/{kur}/{{kat}}.pt") for kur in ("A", "B")
         for ad, sinif, klasor in [("LSTM", RolLSTM, "lstm_sablon"), (TR, HayaletTransformer, "transformer")]]
# Çıkış biçimi deneyi (L4, A, tohum 0): `konum` = L4 Transformer t0 (a3); + LSTM t0 bağlam için
BICIM = [m for m in L4[:-1] if m[2] == "A" and m[3] == 0 and m[1] in (RolLSTM, HayaletTransformer)] + [
    (f"{TR} ({b})", HayaletTransformer, "A", 0, f"ayar/a3_{b}/t0/A/{{kat}}.pt") for b in ("adim", "puruzsuz")]
BASELINE = [("Topa göre rol ort.", TopaGoreRolOrtalamasi, ("A", "B")), ("Sabit hız", SabitHiz, ("B",))]


def satir(ad, kurulum, tohum, kat_modeli, test_mac, t, y, H, gercek) -> dict:
    """t [B,K,L,11,2] tüm pencere → son 3 s'de ölçütler + ADE / APD (+ Metrica'da Metrica eşikleriyle aşım)."""
    t, hedef, mask = t[:, :, H:], y["hedef"][:, H:], hedef_maskesi(y)[:, H:]
    ek = {}
    if str(test_mac).startswith("metrica"):
        ek = {"hiz_asim_m": float((gc.hiz(t, mask) > gc.HIZ_ESIK_METRICA).float().mean()),
              "ivme_asim_m": float((gc.ivme(t, mask) > gc.IVME_ESIK_METRICA).float().mean())}
    return {"model": ad, "kurulum": kurulum, "tohum": tohum, "kat_modeli": kat_modeli, "test_mac": test_mac,
            "pencere": len(t), "K": t.shape[1],
            "ADE": float(metrikler.ade(t, hedef, mask)), "APD": float(metrikler.apd(t, hedef, mask)),
            **gc.olc(t, mask, gercek), **ek}


def test_maclari(veri, kat) -> list:
    """[(maç, klasör)]: IDSSE'de katın test maçı; Metrica'da 3 maç (hiçbir eğitim/şablon/seçimde kullanılmaz);
    `dogrulama`: katın IDSSE doğrulama maçı (çıkış biçimi seçimi test maçına dokunmasın)."""
    if veri == "metrica":
        return [(m, VERI_KOK / "metrica") for m in metrica.MACLAR]
    return [(kat["dogrulama" if veri == "dogrulama" else "test"][0], VERI_KOK / "idsse")]


def sg(t: torch.Tensor) -> torch.Tensor:
    """Zamanda (eksen 2) Savitzky–Golay; [B,K,L,11,2]."""
    from scipy.signal import savgol_filter
    return torch.from_numpy(savgol_filter(t.cpu().numpy(), *SG, axis=2)).to(t)


def kat_satirlari(kat, modeller, bitmis, cihaz, veri="idsse", sg_ekle=False):
    km, maclar = kat["test"][0], test_maclari(veri, kat)
    sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
    onbellek = {}

    def veri_al(m, klasor, kur, sablon):
        """(yığın, H, gerçek dağılımlar); aynı şablonlu modeller (aynı kat) yığını paylaşır."""
        a = (m, kur, sablon.savunma.tobytes())
        if a not in onbellek:
            ds = PencereVeriSeti([m], klasor=klasor, kurulum=kur, adim=10, sablon=sablon)
            y, H = cihaza(ds.yigin(), cihaz), ds.gecmis
            onbellek[a] = y, H, gc.dagilimlar(y["hedef"][:, H:], hedef_maskesi(y)[:, H:])
        return onbellek[a]

    egitim = None
    for m, klasor in maclar:
        for kur in ("A", "B"):
            y, H, gercek = veri_al(m, klasor, kur, sab)
            if (GERCEK, kur, "0", km, m) not in bitmis:
                yield satir(GERCEK, kur, 0, km, m, y["hedef"][:, None], y, H, gercek)
            for ad, sinif, kurlar in BASELINE:
                if kur in kurlar and (ad, kur, "0", km, m) not in bitmis:
                    egitim = egitim or PencereVeriSeti(kat["egitim"], sablon=sab)
                    t = sinif().fit(egitim).tahmin({k: v.cpu() for k, v in y.items()}).to(cihaz)
                    yield satir(ad, kur, 0, km, m, t, y, H, gercek)
    for ad, sinif, kur, tohum, sablon_yol in modeller:
        dosya = MOD / sablon_yol.format(kat=km)
        adlar = [ad, ORNEK_ORT[sinif]] if sinif in ORNEK_ORT else [ad]
        sg_var = sg_ekle and kur == "A" and sinif is not RolLSTM
        adlar += [a + " (SG)" for a in adlar] if sg_var else []
        if not dosya.exists() or all((a, kur, str(tohum), km, m) in bitmis for a in adlar for m, _ in maclar):
            continue
        model, k = yukle(dosya, sinif, cihaz)
        sab_m = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
        for m, klasor in maclar:
            y, H, gercek = veri_al(m, klasor, kur, sab_m)
            torch.manual_seed(tohum)   # üretken örnekler tekrarlanabilir
            t = tahmin_et(model, y).float()
            yield satir(ad, kur, tohum, km, m, t, y, H, gercek)
            if sinif in ORNEK_ORT:
                yield satir(ORNEK_ORT[sinif], kur, tohum, km, m, t.mean(1, keepdim=True), y, H, gercek)
            if sg_var:
                yield satir(ad + " (SG)", kur, tohum, km, m, sg(t), y, H, gercek)
                if sinif in ORNEK_ORT:
                    yield satir(ORNEK_ORT[sinif] + " (SG)", kur, tohum, km, m, sg(t.mean(1, keepdim=True)), y, H, gercek)
        print(f"{ad} {kur} t{tohum} {km}: tamam", flush=True)


def oku(yol) -> list:
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    for r in rs:   # kat_modeli sütunundan önceki IDSSE satırları: kat = test maçı
        r["kat_modeli"] = r.get("kat_modeli") or r["test_mac"]
    return rs


def yaz(yeni: list, yol):
    anahtarlar = {tuple(str(r[a]) for a in ANAHTAR) for r in yeni}
    satirlar = [r for r in oku(yol) if tuple(r[a] for a in ANAHTAR) not in anahtarlar] + yeni
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yeni[0]))
        w.writeheader()
        w.writerows(satirlar)


# ---------------------------------------------------------------- özet ve AS1 kuralı
SUTUNLAR = ["ADE", "APD", "hiz_ort", "hiz_W1", "ivme_ort", "ivme_W1", "mesafe_W1", "genislik_ort", "genislik_W1",
            "derinlik_ort", "derinlik_W1", "hiz_asim", "ivme_asim", "carpisma", "saha_disi"]
YUZDE = {"hiz_asim", "ivme_asim", "carpisma", "saha_disi", "hiz_asim_m", "ivme_asim_m"}


def tablo(rs, model, kurulum, tohum, alan) -> dict:
    """{kat: kattaki test maçlarının ortalaması} (IDSSE 1 maç, Metrica 3)."""
    d = {}
    for r in rs:
        if r["model"] == model and r["kurulum"] == kurulum and r["tohum"] == str(tohum):
            d.setdefault(r["kat_modeli"], []).append(float(r[alan]))
    return {k: float(np.mean(v)) for k, v in d.items()}


def as1_kurali(rs, kurulum, alan, a=CV, b=TR):
    """a − b, aynı (kat, tohum) çiftleri: (a gerçeğe yakın çift, çift sayısı, karar). Eşik önceden sabit: 21 çiftte
    ≥15, tek tohumlu karşılaştırmada (7 çift) ≥5."""
    iyi = n = 0
    for t in (0, 1, 2):
        ta, tb = tablo(rs, a, kurulum, t, alan), tablo(rs, b, kurulum, t, alan)
        for k in set(ta) & set(tb):
            n += 1
            iyi += ta[k] < tb[k]
    esik = {21: 15, 7: 5}.get(n)
    karar = ("eksik" if esik is None else f"{a} daha gerçekçi" if iyi >= esik else
             f"{b} daha gerçekçi" if n - iyi >= esik else "fark yok")
    return iyi, n, karar


def as1_hukmu(rs) -> str:
    """Difüzyon planı (2026-12-03): A'da takım genişliği VE derinliği W1'inde difüzyon hem Transformer-puruzsuz hem
    CVAE'den iyiyse "destekleniyor", biri tutarsa "kısmi", değilse "desteklenmiyor"."""
    tut = [all(as1_kurali(rs, "A", f"{a}_W1", DF, b)[2] == f"{DF} daha gerçekçi" for a in ("genislik", "derinlik"))
           for b in (TR_P, CV)]
    return "destekleniyor" if all(tut) else "kısmi" if any(tut) else "desteklenmiyor"


def ozet(rs):
    if not rs:
        raise SystemExit("Sonuç CSV'si yok — önce ölçüm koş")
    sutunlar = SUTUNLAR + [a for a in ("hiz_asim_m", "ivme_asim_m") if a in rs[0]]   # _m: Metrica eşiği
    for kur in ("A", "B"):
        print(f"\n## Kurulum {kur} (son 3 s; tohum başına 7 kat ortalaması → tohumlar üzerinden ortalama ± std; "
              f"oranlar %)\n")
        print("| Model | Tohum | " + " | ".join(sutunlar) + " |")
        print("|---|---|" + "---|" * len(sutunlar))
        for m in dict.fromkeys(r["model"] for r in rs if r["kurulum"] == kur):
            tohumlar = sorted({r["tohum"] for r in rs if r["model"] == m and r["kurulum"] == kur})
            hucre = []
            for a in sutunlar:
                v = np.array([np.mean(list(tablo(rs, m, kur, t, a).values())) for t in tohumlar])
                v = v * 100 if a in YUZDE else v
                hucre.append(f"{v.mean():.2f}" + (f" ± {v.std():.2f}" if len(v) > 1 else ""))
            kat = min(len(tablo(rs, m, kur, t, "ADE")) for t in tohumlar)
            print(f"| {m} | {','.join(tohumlar)} ({kat} kat) | " + " | ".join(hucre) + " |")
        print(f"\nAS1 kuralı ({kur}; W1 küçük = gerçeğe yakın; 21 çiftte ≥15, 7 çiftte ≥5):")
        for x, y in [(CV, TR), (DF, TR), (DF, CV), (DF, TR_P)]:
            for a in gc.DAGILIMLAR:
                iyi, n, karar = as1_kurali(rs, kur, f"{a}_W1", x, y)
                if n:
                    print(f"- {x} vs {y}, {a}: {x} gerçeğe yakın {iyi}/{n} → **{karar}**")
    if any(r["model"] == DF for r in rs):
        print(f"\n**AS1 hükmü (difüzyon, A, genişlik + derinlik W1): {as1_hukmu(rs)}**")


def esik_hesapla(veri="idsse"):
    hizlar, ivmeler = [], []
    for m in (MACLAR if veri == "idsse" else metrica.MACLAR):
        d = np.load(VERI_KOK / veri / f"{m}.npz")
        assert float(d["hz"]) == 10, d["hz"]
        pos, mask, seg = torch.from_numpy(d["pos"][:, SAV]), torch.from_numpy(d["mask"][:, SAV]), d["segment_id"]
        for s in np.unique(seg):
            i = np.flatnonzero(seg == s)
            hizlar.append(gc.hiz(pos[i][None], mask[i][None]).numpy())
            ivmeler.append(gc.ivme(pos[i][None], mask[i][None]).numpy())
    h, a = gc.esik(np.concatenate(hizlar), np.concatenate(ivmeler))
    print(f"{veri} savunmacı %99,9: hız {h:.2f} m/s, ivme {a:.2f} m/s²")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yerel", action="store_true", help="eski yerel modeller (tohum 0) — geliştirme")
    p.add_argument("--devam", action="store_true", help="CSV'de olan satırları atla")
    p.add_argument("--kat", default="hepsi", help="yalnız bu test maçının katı")
    p.add_argument("--ozet", action="store_true")
    p.add_argument("--esik", action="store_true")
    p.add_argument("--veri", default="idsse", choices=["idsse", "metrica"], help="test verisi (metrica = sıfır atış)")
    p.add_argument("--bolum", default="test", choices=["test", "dogrulama"], help="IDSSE katının hangi maçı")
    p.add_argument("--bicim-modelleri", action="store_true", help="çıkış biçimi deneyinin modelleri (ayar/a3_<biçim>)")
    p.add_argument("--sg", action="store_true", help="A'da Transformer/CVAE için Savitzky–Golay satırları da")
    a = p.parse_args()
    if a.bolum == "dogrulama" and a.veri != "idsse":
        raise SystemExit("--bolum dogrulama yalnız IDSSE ile")
    veri = "dogrulama" if a.bolum == "dogrulama" else a.veri
    yol = CSV[veri]
    modeller = BICIM if a.bicim_modelleri else YEREL if a.yerel else L4
    if a.esik:
        return esik_hesapla(a.veri)
    if a.ozet:
        return ozet(oku(yol))
    bitmis = {tuple(r[k] for k in ANAHTAR) for r in oku(yol)} if a.devam else set()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    katlar = [k for k in mac_disari_katlar(MACLAR) if a.kat in ("hepsi", k["test"][0])]
    print(f"Cihaz {cihaz} | {len(modeller)} model | veri {veri} | SG {a.sg} | {len(katlar)} kat", flush=True)
    yeni = []
    for kat in katlar:
        for r in kat_satirlari(kat, modeller, bitmis, cihaz, veri, a.sg):
            yeni.append(r)
            yaz(yeni, yol)   # yarıda kesilirse kayıp olmasın
        print(f"Kat {kat['test'][0]}: tamam", flush=True)
    print(f"CSV: {yol} ({len(yeni)} yeni satır)")


if __name__ == "__main__":
    betik_calistir(main)
