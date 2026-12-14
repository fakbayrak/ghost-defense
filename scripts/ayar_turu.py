"""Transformer ayar turu + transfer C varyantları + tohum tekrarı (plan docs/plans/2026-11-20-transformer-ayar-turu.md).

Her iş = bir (aday, kurulum, tohum, kat) koşusu; `transformer_egit.py` / `transfer.py` alt süreç olarak çağrılır ve
kendi CSV'sine yazar (`outputs/sonuclar/ayar/<iş>.csv`). CSV'si olan iş bitmiş sayılır → kesilen oturumda aynı komut
kaldığı yerden sürer; paralel süreçler aynı dosyaya yazmaz.

Seçim YALNIZ doğrulama ADE'siyle (katın doğrulama maçı, son 3 s): aday, referanstan ortalama ≥ ESIK_M iyi ve
≥ ESIK_KAT/7 katta iyiyse kazanır. Test ADE yalnız raporlanır.

Kullanım:
    python scripts/ayar_turu.py --asama 1 --paralel 3     # Bölüm 1, aşama 1: aday 0–9 × 7 kat (A, tohum 0)
    python scripts/ayar_turu.py --asama 2 --paralel 3     # en iyi iki etkenin birleşimi (gerekirse)
    python scripts/ayar_turu.py --asama 3 --paralel 3     # kazanan: A tohum 1–2, B tohum 0–2
    python scripts/ayar_turu.py --asama t2 --paralel 3    # Bölüm 2: C-ref / C-lr3e-5 / C-dondur × n 1/3/5
    python scripts/ayar_turu.py --asama t3 --paralel 3    # Bölüm 3: A-ref1, C-ref1 (+ kazanan varyant) tohum 0–2
    python scripts/ayar_turu.py --asama b --paralel 3     # B denetimi: varsayılan B tohum 0 (kazanan A'da seçildi)
    python scripts/ayar_turu.py --asama b3 --paralel 3    # B'de varsayılan geçerse onun tohum 1–2'si
    python scripts/ayar_turu.py --asama l --paralel 3     # LSTM (şablon) A/B tohum 0–2, ilk koşu ayarları (L4 kıyası)
    python scripts/ayar_turu.py --asama c1 --paralel 3    # CVAE β × KL eşiği, A tohum 0 (plan 2026-11-27-cvae.md)
    python scripts/ayar_turu.py --asama c3 --paralel 3    # CVAE kazananı: A tohum 1–2, B tohum 0–2
    python scripts/ayar_turu.py --asama d1                # difüzyon x0 / v, A tohum 0, YEREL GPU (plan 2026-12-03-difuzyon.md)
    python scripts/ayar_turu.py --asama e --paralel 3     # etkileşimsiz ablasyon, a3 ayarı, A tohum 0–2 (plan 2026-11-29)
    python scripts/ayar_turu.py --asama p --paralel 3     # çıkış biçimi adim/puruzsuz, a3 ayarı, A tohum 0 (plan 2026-12-01)
    python scripts/ayar_turu.py --asama o --paralel 3     # PFF ön eğitim tohum 0–2 + B (plan 2026-12-01-transfer-l4-3-tohum)
    python scripts/ayar_turu.py --asama t4 --paralel 3    # transfer 3 tohum: A-ref n3/5, C-og n1/3/5, D n5
    python scripts/ayar_turu.py --asama r1y --kat J03WOH,J03WPY,J03WMX   # yerel 3 kat: r1 + d3_v referansı (r1_ref)
    python scripts/ayar_turu.py --asama r1 --paralel 3    # ortak üretim (savunma + top dışı hücum), A tohum 0: difüzyon + Transformer (plan 2026-12-10-tepki-veren-hucum.md)
    python scripts/ayar_turu.py --ozet                # birleşik CSV + Markdown özet + kararlar
    python scripts/ayar_turu.py --asama 1 --liste         # işleri yalnız listele
    python scripts/ayar_turu.py --asama 1 --kat J03WMX --sinir 1 --epoch 2   # duman testi
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ghostdef.data.idsse import MACLAR

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "outputs" / "sonuclar" / "ayar"
GUNLUK = KOK / "outputs" / "ayar_gunluk"
BIRLESIK = KOK / "outputs" / "sonuclar" / "ayar_turu.csv"
ESIK_M, ESIK_KAT = 0.05, 5

# (etiket, etken, değişiklik) — varsayılan: d 128, FF 256, 4 blok, dropout 0,1, lr 3e-4, wd 1e-4, batch 64 + bf16
ADAYLAR_1 = [
    ("a0_varsayilan", None, {}),
    ("a1_dropout0.2", "dropout", {"dropout": 0.2}),
    ("a2_dropout0.3", "dropout", {"dropout": 0.3}),
    ("a3_lr1e-4", "lr", {"lr": 1e-4}),
    ("a4_lr6e-4", "lr", {"lr": 6e-4}),
    ("a5_wd1e-2", "wd", {"wd": 1e-2}),
    ("a6_d96", "genislik", {"d": 96, "ff": 192}),
    ("a7_d192", "genislik", {"d": 192, "ff": 384}),
    ("a8_blok2", "derinlik", {"blok": 2}),
    ("a9_b128fp32", "batch", {"batch": 128, "fp32": True}),
]
REF = "a0_varsayilan"
# Bölüm 2: (etiket, koşul, ek argümanlar)
C_VARYANTLARI = [("C-ref", []), ("C-lr3e-5", ["--lr", "3e-5"]), ("C-dondur", ["--dondur"])]


# ---------------------------------------------------------------- sonuçlar ve kararlar
def satirlar() -> list:
    s = []
    for d in sorted(CIKTI.glob("*.csv")):
        with open(d, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["is"] = d.stem
                s.append(r)
    return s


def tablo(rs, etiket, kurulum="A", tohum=0, alan="dogrulama_ADE", n=None) -> dict:
    """{test_mac: değer} — transformer satırları için `etiket`, transfer satırları için etiket + n."""
    return {r["test_mac"]: float(r[alan]) for r in rs
            if r.get("etiket") == etiket and r["kurulum"] == kurulum and str(r.get("tohum") or 0) == str(tohum)
            and (n is None or str(r.get("mac_sayisi")) == str(n))}


def kiyasla(aday: dict, ref: dict):
    """(ortalama fark, iyi kat sayısı, ortak kat) — negatif fark = aday iyi."""
    ortak = sorted(set(aday) & set(ref))
    if not ortak:
        return np.nan, 0, 0
    fark = np.array([aday[k] - ref[k] for k in ortak])
    return float(fark.mean()), int((fark < 0).sum()), len(ortak)


def gecer(fark, iyi, n, esik_kat=ESIK_KAT, tam=7) -> bool:
    return n == tam and fark <= -ESIK_M and iyi >= esik_kat


def asama1_kazananlar(rs) -> list:
    """[(etiket, etken, değişiklik, fark)] eşiği geçenler, farka göre sıralı."""
    ref = tablo(rs, REF)
    k = []
    for etiket, etken, deg in ADAYLAR_1[1:]:
        fark, iyi, n = kiyasla(tablo(rs, etiket), ref)
        if gecer(fark, iyi, n):
            k.append((etiket, etken, deg, fark))
    return sorted(k, key=lambda x: x[3])


def asama2_adayi(rs):
    """Farklı etkenlerden en iyi iki kazananın birleşimi; yoksa None."""
    en_iyi = {}
    for etiket, etken, deg, fark in asama1_kazananlar(rs):
        en_iyi.setdefault(etken, (etiket, deg, fark))
    if len(en_iyi) < 2:
        return None
    (e1, d1, _), (e2, d2, _) = sorted(en_iyi.values(), key=lambda x: x[2])[:2]
    return ("b1_" + e1.split("_", 1)[1] + "+" + e2.split("_", 1)[1], "birlesik", {**d1, **d2})


def kazanan(rs):
    """Aşama 1 kazananları + (geçerse) aşama 2 birleşimi arasında doğrulaması en iyi; yoksa varsayılan."""
    ref = tablo(rs, REF)
    adaylar = [(e, d) for e, _, d, _ in asama1_kazananlar(rs)]
    b = asama2_adayi(rs)
    if b is not None:
        fark, iyi, n = kiyasla(tablo(rs, b[0]), ref)
        if gecer(fark, iyi, n):
            adaylar.append((b[0], b[2]))
    if not adaylar:
        return REF, {}
    return min(adaylar, key=lambda a: np.mean(list(tablo(rs, a[0]).values())))


def b_secimi(rs):
    """B denetimi (2026-11-26 sapması): kazanan A'da seçildi; B'de varsayılan, kazanandan doğrulamada aynı eşikle
    (≥ESIK_M, ≥ESIK_KAT/7, tohum 0) iyiyse B için varsayılan kullanılır. Döner (etiket, değişiklik)."""
    e, d = kazanan(rs)
    if e == REF:
        return e, d
    fark, iyi, n = kiyasla(tablo(rs, REF, "B"), tablo(rs, e, "B"))
    return (REF, {}) if gecer(fark, iyi, n) else (e, d)


# CVAE (plan 2026-11-27-cvae.md): A lr 1e-4 (a3), B varsayılan lr 3e-4 (B denetimi)
CVAE_ADAYLARI = [(f"cv_b{b}_e{e}", {"cvae": True, "beta": b, "kl-esik": e}) for b in (0.5, 1) for e in (0, 2)]
CVAE_LR = {"A": {"lr": 1e-4}, "B": {}}
CVAE_ORT_PAYI = 0.05
CVAE_KL_TABAN = 0.5   # nat; 7 kat ortalama KL bunun altındaysa sonsal çökmüş → aday seçilmez (onaylı sapma 2026-11-28)


def cvae_kazanani(rs):
    """Çökmemiş adaylar arasında doğrulama minSADE'si en düşük olan; ortADE koşulunu (doğrulama ortADE ≤ Transformer
    (a3, A, t0) doğrulama ADE + pay, 7 kat ortalaması) geçen önce gelir. Geçen yoksa yine en düşük minSADE'li çökmemiş
    aday (fark raporlanır). Döner (etiket, değişiklik, ortADE koşulu geçti mi) ya da None (çökmemiş aday yok)."""
    tr = np.mean(list(tablo(rs, kazanan(rs)[0]).values()))
    ortalama = lambda e, alan: np.mean(list(tablo(rs, e, alan=alan).values()))
    adaylar = []
    for e, d in CVAE_ADAYLARI:
        if len(tablo(rs, e, alan="dogrulama_minSADE")) < 7 or ortalama(e, "kl") < CVAE_KL_TABAN:
            continue
        gecti = bool(ortalama(e, "dogrulama_ortADE") <= tr + CVAE_ORT_PAYI)
        adaylar.append((not gecti, ortalama(e, "dogrulama_minSADE"), e, d, gecti))
    if not adaylar:
        return None
    return min(adaylar, key=lambda a: a[:2])[2:]


# Difüzyon (plan 2026-12-03-difuzyon.md): d1 yerel GPU'da aday seçimi (A, tohum 0, lr 1e-4 = a3); seçim yalnız
# doğrulamayla, L4 modellerine referans yok
DIF_ADAYLARI = [(f"df_{t}", {"difuzyon": True, "tahmin": t, "lr": 1e-4}) for t in ("x0", "v")]
DIF_APD_TABAN = 1.0   # m; 7 kat ortalama doğrulama APD'si bunun altındaysa çökmüş sayılır
DIF_CFG_ESIK = 5.60   # m; kazananın doğrulama ortADE'si bunu aşarsa CFG adayı denenir (a3 puruzsuz 5,50 + 0,10)


def dif_kazanani(rs):
    """Çökmemiş (APD ≥ taban) adaylar arasında doğrulama minSADE'si en düşük olan → (etiket, değişiklik) ya da None."""
    ortalama = lambda e, alan: np.mean(list(tablo(rs, e, alan=alan).values()))
    adaylar = [(ortalama(e, "dogrulama_minSADE"), e, d) for e, d in DIF_ADAYLARI
               if len(tablo(rs, e, alan="dogrulama_minSADE")) == 7 and ortalama(e, "dogrulama_APD") >= DIF_APD_TABAN]
    return min(adaylar, key=lambda a: a[0])[1:] if adaylar else None


# d3 (L4): d1 kazananı, A ve B × 3 tohum. d1'de 4/7 katta en iyi epoch ≥ 45 (sınır 60) → epoch 100 (2026-12-04 onayı).
# B lr denetimi (tohum 0, doğrulama minSADE): Transformer'da A'nın lr'si B'yi bozmuştu → B'nin varsayılanı 3e-4 de denenir.
DIF_EPOCH = 100
DIF_B_LR = 3e-4


def dif_d3(rs):
    """(etiket, değişiklik): d1 kazananı; etiket `d3_` önekli, d1'in yerel CSV'leriyle çakışmasın."""
    v = dif_kazanani(rs)
    if v is None:
        raise SystemExit("d3: d1 kazananı yok (d1 CSV'leri eksik ya da hepsi çökmüş)")
    return "d3_" + v[0].split("_", 1)[1], {**v[1], "epoch": DIF_EPOCH}


def dif_b_secimi(rs):
    """B'de lr 3e-4, kazananın lr'sini doğrulama minSADE'de ≥0,05 m ve ≥5/7 katta geçerse o; yoksa kazanan."""
    e, d = dif_d3(rs)
    eb = f"{e}_lr{DIF_B_LR:g}"
    m = lambda et: tablo(rs, et, "B", alan="dogrulama_minSADE")
    return (eb, {**d, "lr": DIF_B_LR}) if gecer(*kiyasla(m(eb), m(e))) else (e, d)


# Etkileşimsiz ablasyon (plan 2026-11-29-etkilesimsiz-l4.md): a3 ayarı + savunmacılar birbirini görmez
ETK_REF = "a3_lr1e-4"
ETK = ("a3_etk", {**dict((e, d) for e, _, d in ADAYLAR_1)[ETK_REF], "etkilesimsiz": True})


# Çıkış biçimi (plan 2026-12-01-titreme-cikis-bicimi.md): a3 ayarı + bicim; referans `konum` = a3 tohum 0 (L4'te var)
BICIMLER = [(f"a3_{b}", {**ETK[1], "bicim": b}) for b in ("adim", "puruzsuz")]
for _, d in BICIMLER:
    del d["etkilesimsiz"]


def etk_farki(rs, alan="ADE"):
    """etkileşimsiz − a3, aynı (kat, tohum) çiftleri (A): (farklar, etkileşimli daha iyi çift sayısı)."""
    f = []
    for t in (0, 1, 2):
        ref = tablo(rs, ETK_REF, tohum=t, alan=alan)
        f += [v - ref[k] for k, v in tablo(rs, ETK[0], tohum=t, alan=alan).items() if k in ref]
    f = np.array(f)
    return f, int((f > 0).sum())


def etk_sonucu(f, iyi) -> str:
    """Yorum kuralı (plandan, sonuçlardan önce sabit): ≥ESIK_M m ortalama ve ≥15/21 çift."""
    if len(f) != 21:
        return "eksik"
    if f.mean() >= ESIK_M and iyi >= 15:
        return "etkileşim faydalı"
    if f.mean() <= -ESIK_M and len(f) - iyi >= 15:
        return "etkileşimsiz daha iyi"
    return "anlamlı fark yok"


def c_kazanani(rs):
    """Bölüm 2: C-ref'e göre n 1/3/5 × 7 kat (21 çift) birlikte; eşik ≥15/21 kat ve ≥0,05 m. Yoksa None."""
    en_iyi = None
    for etiket, _ in C_VARYANTLARI[1:]:
        f = [kiyasla(tablo(rs, etiket, n=n), tablo(rs, "C-ref", n=n)) for n in (1, 3, 5)]
        n_ortak = sum(x[2] for x in f)
        fark = np.average([x[0] for x in f], weights=[x[2] for x in f]) if n_ortak else np.nan
        if gecer(fark, sum(x[1] for x in f), n_ortak, esik_kat=15, tam=21):
            if en_iyi is None or fark < en_iyi[1]:
                en_iyi = (etiket, fark)
    return en_iyi and en_iyi[0]


# Ortak üretim r1 (plan 2026-12-10-tepki-veren-hucum.md): d3_v A ayarları (dif_d3) ve a3-puruzsuz ayarları + --ortak, A tohum 0
R1_DF, R1_TR = "r1_df", "r1_tr"
R1_REF = "r1_ref"   # r1y (yerel katlar): d3_v A ayarlarıyla aynı cihazda referans (E1); L4 katlarında mevcut d3_v


# r1s (plan 5b, yerel): sabır sınaması — sabır 16 + en az 40 epoch; ref = r1_tr'nin ortak olmayan karşılığı (a3_puruzsuz)
R1S_TR, R1S_REF = "r1_tr_s16", "ref_s16"
R1S_SABIR = {"sabir": 16, "en-az-epoch": 40}


def r1s_ayarlari():
    a3 = dict(BICIMLER)["a3_puruzsuz"]
    return {R1S_TR: {**a3, "ortak": True, **R1S_SABIR}, R1S_REF: {**a3, **R1S_SABIR}}


# r1b (Kademe 1b Adım 2, plan 2026-12-12-kademe1b-iyilestirme.md): r1_df'ten ince ayar; yalnız savunma %50 maskesi + ivme cezası λ
LAM = None   # main --lam ile doldurur
R1B_ORANLAR = "0.5,0.214,0.143,0.143"


def r1b_ayari(rs, lam: float) -> tuple:
    d = {**r1_ayarlari(rs)[R1_DF], "epoch": 30, "sabir": 8, "en-az-epoch": 10,
         "uret-oranlar": R1B_ORANLAR, "ivme-ceza": lam, "baslangic": f"ayar/{R1_DF}/t0"}
    return f"r1b_df_l{lam:g}", d


def r1_ayarlari(rs):
    """{etiket: değişiklik}: ortak difüzyon (d1 kazananı, DIF_EPOCH) ve ortak Transformer (a3 puruzsuz, lr 1e-4)."""
    return {R1_DF: {**dif_d3(rs)[1], "ortak": True}, R1_TR: {**dict(BICIMLER)["a3_puruzsuz"], "ortak": True}}


# ---------------------------------------------------------------- işler
def deg_arg(deg: dict) -> list:
    a = []
    for k, v in deg.items():
        a += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return a


def transformer_isi(etiket, deg, kurulum, tohum, kat, epoch):
    is_id = f"tr_{etiket}_{kurulum}_t{tohum}_{kat}"
    k = [sys.executable, str(KOK / "scripts" / "transformer_egit.py"), "--kurulum", kurulum, "--kat", kat,
         "--tohum", str(tohum), "--etiket", etiket, "--cikti", str(CIKTI / f"{is_id}.csv"),
         "--model-klasor", f"ayar/{etiket}/t{tohum}", *deg_arg(deg)]
    return is_id, k + (["--epoch", str(epoch)] if epoch else [])


def transfer_isi(etiket, kosul, ek, n, tohum, kat, epoch):
    is_id = f"tf_{etiket}_{n}_t{tohum}_{kat}"
    k = [sys.executable, str(KOK / "scripts" / "transfer.py"), "--kosul", kosul, "--mac", str(n), "--kat", kat,
         "--tohum", str(tohum), "--etiket", etiket, "--cikti", str(CIKTI / f"{is_id}.csv"), *ek]
    return is_id, k + (["--epoch", str(epoch)] if epoch else [])


# Transfer L4, 3 tohum (plan 2026-12-01-transfer-l4-3-tohum.md): ön eğitim tohum başına L4'te; C onunla ince ayar
OG_ETIKET, C_OG = "og", "C-og"


def og_yolu(tohum: int) -> Path:
    return KOK / "outputs" / "modeller" / "ayar" / "onegitim" / f"t{tohum}" / "A_esik0.pt"


def onegitim_isi(tohum, epoch):
    is_id = f"og_t{tohum}"
    k = [sys.executable, str(KOK / "scripts" / "onegitim.py"), "--esik", "0", "--test-idsse", "--tohum", str(tohum),
         "--model-klasor", f"ayar/onegitim/t{tohum}", "--cikti", str(CIKTI / f"{is_id}.csv")]
    return is_id, k + (["--epoch", str(epoch)] if epoch else [])


def t4_isleri(katlar, epoch) -> list:
    """A-ref n 3/5 ve D n 5 hemen; C-og yalnız ön eğitimi bitmiş (og CSV'si olan) tohumlar için."""
    j = [transfer_isi("A-ref", "A", [], n, t, k, epoch) for n in (3, 5) for t in (0, 1, 2) for k in katlar]
    j += [transfer_isi("D", "D", [], 5, t, k, epoch) for t in (0, 1, 2) for k in katlar]
    hazir = [t for t in (0, 1, 2) if (CIKTI / f"og_t{t}.csv").exists()]
    if len(hazir) < 3:
        print(f"Uyarı: ön eğitimi bitmeyen tohumların C işleri listelenmedi (hazır: {hazir}); --asama o")
    j += [transfer_isi(C_OG, "C", ["--onegitim", str(og_yolu(t))], n, t, k, epoch)
          for n in (1, 3, 5) for t in hazir for k in katlar]
    return j


def transfer_farki(rs, etiket, n, ref="A-ref", alan="ADE"):
    """koşul − ref test ADE, aynı (kat, tohum) çiftleri: (farklar, koşulun iyi olduğu çift sayısı)."""
    f = []
    for t in (0, 1, 2):
        r = tablo(rs, ref, tohum=t, n=n, alan=alan)
        f += [v - r[k] for k, v in tablo(rs, etiket, tohum=t, n=n, alan=alan).items() if k in r]
    f = np.array(f)
    return f, int((f < 0).sum())


def transfer_sonucu(f, iyi) -> str:
    """Yorum kuralı (plandan, sonuçlardan önce sabit): ≥ESIK_M m ortalama ve ≥15/21 çift."""
    if len(f) != 21:
        return "eksik"
    if f.mean() <= -ESIK_M and iyi >= 15:
        return "transfer faydalı"
    if f.mean() >= ESIK_M and len(f) - iyi >= 15:
        return "transfer zararlı"
    return "anlamlı fark yok"


LSTM_ETIKET = "lstm"


def lstm_isi(kurulum, tohum, kat, epoch):
    is_id = f"ls_{LSTM_ETIKET}_{kurulum}_t{tohum}_{kat}"
    k = [sys.executable, str(KOK / "scripts" / "lstm_egit.py"), "--sablon", "--kurulum", kurulum, "--kat", kat,
         "--tohum", str(tohum), "--etiket", LSTM_ETIKET, "--cikti", str(CIKTI / f"{is_id}.csv"),
         "--model-klasor", f"ayar/{LSTM_ETIKET}/t{tohum}"]
    epoch = epoch or (60 if kurulum == "B" else None)   # ilk koşuyla aynı: B en çok 60 epoch (LSTM planı)
    return is_id, k + (["--epoch", str(epoch)] if epoch else [])


def eksik(on_asama: str, rs) -> list:
    """Önceki aşamanın (7 katın tamamıyla) CSV'si olmayan işleri; karar bunlar bitmeden verilmez."""
    return [i for i, _ in isler(on_asama, rs, MACLAR, None) if not (CIKTI / f"{i}.csv").exists()]


def isler(asama: str, rs, katlar, epoch) -> list:
    on = {"2": ["1"], "3": ["1", "2"], "t3": ["t2"], "b": ["3"], "b3": ["b"], "c3": ["c1"], "d3": ["d1"], "d3b": ["d3"]}.get(asama, [])
    for o in on:
        if eksik(o, rs):
            raise SystemExit(f"Aşama {asama} için önce aşama {o} bitmeli ({len(eksik(o, rs))} iş eksik)")
    j = []
    if asama == "1":
        j = [transformer_isi(e, d, "A", 0, k, epoch) for k in katlar for e, _, d in ADAYLAR_1]
    elif asama == "2":
        b = asama2_adayi(rs)
        if b is None:
            print("Aşama 2 gereksiz: farklı etkenlerden en az iki kazanan yok.")
        else:
            j = [transformer_isi(b[0], b[2], "A", 0, k, epoch) for k in katlar]
    elif asama == "3":
        e, d = kazanan(rs)
        print(f"Kazanan: {e} {d}")
        j = [transformer_isi(e, d, "B", t, k, epoch) for t in (0, 1, 2) for k in katlar]
        j += [transformer_isi(e, d, "A", t, k, epoch) for t in (1, 2) for k in katlar]
    elif asama == "t2":
        j = [transfer_isi(e, "C", ek, n, 0, k, epoch) for n in (1, 3, 5) for k in katlar for e, ek in C_VARYANTLARI]
    elif asama == "t3":
        j = [transfer_isi("A-ref", "A", [], 1, t, k, epoch) for t in (0, 1, 2) for k in katlar]
        j += [transfer_isi("C-ref", "C", [], 1, t, k, epoch) for t in (1, 2) for k in katlar]
        v = c_kazanani(rs)
        if v:
            ek = dict(C_VARYANTLARI)[v]
            j += [transfer_isi(v, "C", ek, 1, t, k, epoch) for t in (1, 2) for k in katlar]
    elif asama == "b":
        if kazanan(rs)[0] != REF:
            j = [transformer_isi(REF, {}, "B", 0, k, epoch) for k in katlar]
    elif asama == "b3":
        e, d = b_secimi(rs)
        print(f"B seçimi: {e} {d}")
        if e == REF and kazanan(rs)[0] != REF:
            j = [transformer_isi(REF, {}, "B", t, k, epoch) for t in (1, 2) for k in katlar]
    elif asama == "l":
        j = [lstm_isi(kur, t, k, epoch) for t in (0, 1, 2) for kur in ("A", "B") for k in katlar]
    elif asama == "c1":
        j = [transformer_isi(e, {**d, **CVAE_LR["A"]}, "A", 0, k, epoch) for k in katlar for e, d in CVAE_ADAYLARI]
    elif asama == "e":
        ref = [transformer_isi(ETK_REF, {}, "A", t, k, None)[0] for t in (0, 1, 2) for k in MACLAR]
        if any(not (CIKTI / f"{i}.csv").exists() for i in ref):
            raise SystemExit(f"Aşama e için önce {ETK_REF} A tohum 0–2 × 7 kat bitmeli")
        j = [transformer_isi(*ETK, "A", t, k, epoch) for t in (0, 1, 2) for k in katlar]
    elif asama == "o":
        j = [onegitim_isi(t, epoch) for t in (0, 1, 2)]
    elif asama == "t4":
        j = t4_isleri(katlar, epoch)
    elif asama == "d1":
        j = [transformer_isi(e, d, "A", 0, k, epoch) for e, d in DIF_ADAYLARI for k in katlar]
    elif asama == "d3":
        e, d = dif_d3(rs)
        print(f"Difüzyon d3: {e} {d}")
        j = [transformer_isi(e, d, "B", 0, k, epoch) for k in katlar]
        j += [transformer_isi(f"{e}_lr{DIF_B_LR:g}", {**d, "lr": DIF_B_LR}, "B", 0, k, epoch) for k in katlar]
        j += [transformer_isi(e, d, "A", t, k, epoch) for t in (0, 1, 2) for k in katlar]
    elif asama == "d3b":
        e, d = dif_b_secimi(rs)
        print(f"Difüzyon B seçimi: {e}")
        j = [transformer_isi(e, d, "B", t, k, epoch) for t in (1, 2) for k in katlar]
    elif asama == "p":
        j = [transformer_isi(e, d, "A", 0, k, epoch) for e, d in BICIMLER for k in katlar]
    elif asama in ("r1", "r1y"):
        ayarlar = r1_ayarlari(rs)
        if asama == "r1y":
            ayarlar[R1_REF] = dif_d3(rs)[1]
        print(f"Ortak üretim r1: {ayarlar}")
        j = [transformer_isi(e, d, "A", 0, k, epoch) for e, d in ayarlar.items() for k in katlar]
    elif asama == "r1b":
        e, d = r1b_ayari(rs, LAM)
        print(f"Kademe 1b ince ayar: {e} {d}")
        j = [transformer_isi(e, d, "A", 0, k, epoch) for k in katlar]
    elif asama == "r1s":
        j = [transformer_isi(e, d, "A", 0, k, epoch) for e, d in r1s_ayarlari().items() for k in katlar]
    elif asama == "c3":
        v = cvae_kazanani(rs)
        print(f"CVAE kazananı: {v}")
        if v is None:
            raise SystemExit("CVAE: çökmemiş aday yok (hepsinde KL < taban) — c3 koşulmaz, sonucu raporla")
        e, d, _ = v
        j = [transformer_isi(e, {**d, **CVAE_LR["A"]}, "A", t, k, epoch) for t in (1, 2) for k in katlar]
        j += [transformer_isi(e, {**d, **CVAE_LR["B"]}, "B", t, k, epoch) for t in (0, 1, 2) for k in katlar]
    return j


def kos(is_id, komut) -> tuple:
    GUNLUK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(GUNLUK / f"{is_id}.log", "w", encoding="utf-8") as g:
        ortam = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # günlük dosyası UTF-8 (Windows'ta cp1254 olmasın)
        kod = subprocess.run(komut, stdout=g, stderr=subprocess.STDOUT, cwd=KOK, env=ortam).returncode
    durum = "tamam" if kod == 0 and (CIKTI / f"{is_id}.csv").exists() else f"HATA ({kod})"
    print(f"{time.strftime('%H:%M:%S')} {is_id}: {durum}, {time.time() - t0:.0f} s", flush=True)
    return is_id, kod


# ---------------------------------------------------------------- özet
def ozet(rs):
    if not rs:
        raise SystemExit(f"{CIKTI} altında sonuç yok")
    alanlar = list(dict.fromkeys(k for r in rs for k in r))
    with open(BIRLESIK, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(rs)
    ort = lambda d: f"{np.mean(list(d.values())):.3f}" if d else "—"
    gpular = sorted({r.get("gpu", "?") for r in rs})
    if len(gpular) > 1:   # aynı ortam kuralı (plan): farklı GPU'daki koşular kıyaslanmamalı
        print(f"**UYARI: sonuçlar birden çok GPU türünden: {gpular}**\n")

    print(f"## Aşama 1–2 (A, tohum 0; seçim doğrulama ADE'siyle, eşik ≥{ESIK_M} m ve ≥{ESIK_KAT}/7 kat)\n")
    print("| Aday | Kat | Doğrulama ADE | Fark (ref) | İyi kat | Geçer | Test ADE |")
    print("|---|---|---|---|---|---|---|")
    ref = tablo(rs, REF)
    b = asama2_adayi(rs)
    for e in [a[0] for a in ADAYLAR_1] + ([b[0]] if b else []):
        v = tablo(rs, e)
        fark, iyi, n = kiyasla(v, ref)
        print(f"| {e} | {len(v)} | {ort(v)} | {fark:+.3f} | {iyi}/{n} | {'✓' if gecer(fark, iyi, n) else ''} | "
              f"{ort(tablo(rs, e, alan='ADE'))} |")
    e, d = kazanan(rs)
    print(f"\nKazanan: **{e}** {d or '(varsayılan korunur)'}\n")

    print("## Aşama 3 (kazanan, 3 tohum; tohum başına 7 kat ortalaması → ortalama ± std)\n")
    print("| Kurulum | Aday | Tohum | Test ADE | Test FDE | Doğrulama ADE |")
    print("|---|---|---|---|---|---|")
    for kurulum, et in (("A", e), ("B", e), ("B", REF), ("A", LSTM_ETIKET), ("B", LSTM_ETIKET)):
        if kurulum == "B" and et == REF and e == REF:
            continue
        tohumlar = [t for t in (0, 1, 2) if len(tablo(rs, et, kurulum, t)) == 7]
        if not tohumlar:
            continue
        m = lambda alan: [np.mean(list(tablo(rs, et, kurulum, t, alan).values())) for t in tohumlar]
        f = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f}"
        print(f"| {kurulum} | {et} | {','.join(map(str, tohumlar))} | {f(m('ADE'))} | {f(m('FDE'))} | "
              f"{f(m('dogrulama_ADE'))} |")
    if e != REF and tablo(rs, REF, "B"):
        fark, iyi, n = kiyasla(tablo(rs, REF, "B"), tablo(rs, e, "B"))
        print(f"\nB denetimi (tohum 0, doğrulama): varsayılan − {e} = {fark:+.3f} m, {iyi}/{n} katta iyi → "
              f"B seçimi **{b_secimi(rs)[0]}**")

    if any(tablo(rs, c) for c, _ in CVAE_ADAYLARI):
        tr_dog = np.mean(list(tablo(rs, e).values()))
        print(f"\n## CVAE (K örnek; seçim doğrulama minSADE, koşul ortADE ≤ Transformer {tr_dog:.3f} + {CVAE_ORT_PAYI}; "
              f"KL < {CVAE_KL_TABAN} çökmüş, seçilmez)\n")
        print("| Aday | Kurulum | Tohum | Kat | Doğ. minSADE | Doğ. ortADE | Test ADE | Test ortADE | Test minSADE "
              "| APD | KL |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for c, _ in CVAE_ADAYLARI:
            for kurulum in ("A", "B"):
                for t in (0, 1, 2):
                    v = tablo(rs, c, kurulum, t, "dogrulama_minSADE")
                    if v:
                        o = lambda alan: ort(tablo(rs, c, kurulum, t, alan))
                        print(f"| {c} | {kurulum} | {t} | {len(v)} | {ort(v)} | {o('dogrulama_ortADE')} | {o('ADE')} | "
                              f"{o('ortADE')} | {o('minSADE')} | {o('APD')} | {o('kl')} |")
        v = cvae_kazanani(rs)
        durum = (f"{v[0]} (ortADE koşulu {'geçti' if v[2] else 'GEÇMEDİ — çeşitliliğin bedeli'})" if v
                 else "yok (c1 eksik ya da hepsi çökmüş)")
        print(f"\nCVAE kazananı: {durum}")

    if any(tablo(rs, e, alan="dogrulama_minSADE") for e, _ in DIF_ADAYLARI):
        print("\n## Difüzyon d1 (A, tohum 0, yerel; seçim doğrulama minSADE, APD ≥ 1 m; S doğrulamada)\n")
        print("| Aday | Kat | Doğ. minSADE | Doğ. ortADE | Doğ. APD | S (kat başına) | Test ADE | Test minSADE | Test APD |")
        print("|---|---|---|---|---|---|---|---|---|")
        for e, _ in DIF_ADAYLARI:
            v = tablo(rs, e, alan="dogrulama_minSADE")
            if v:
                o = lambda alan: ort(tablo(rs, e, alan=alan))
                S = ",".join(str(int(x)) for x in tablo(rs, e, alan="S").values())
                print(f"| {e} | {len(v)} | {ort(v)} | {o('dogrulama_ortADE')} | {o('dogrulama_APD')} | {S} | "
                      f"{o('ADE')} | {o('minSADE')} | {o('APD')} |")
        v = dif_kazanani(rs)
        if v:
            oa = np.mean(list(tablo(rs, v[0], alan="dogrulama_ortADE").values()))
            print(f"\nDifüzyon kazananı: {v[0]} (doğrulama ortADE {oa:.3f}; > {DIF_CFG_ESIK} ise CFG adayı)")
        else:
            print("\nDifüzyon kazananı: yok (d1 eksik ya da hepsi çökmüş)")

    if any(r["is"].startswith("tr_d3_") for r in rs):
        e, _ = dif_d3(rs)
        eb = f"{e}_lr{DIF_B_LR:g}"
        print(f"\n## Difüzyon d3 (L4, epoch ≤ {DIF_EPOCH}; tohum başına 7 kat ortalaması → ortalama ± std)\n")
        print("| Kurulum | Aday | Tohum (kat) | Test minSADE | Test ortADE | Test APD | Test ADE | Doğ. minSADE | En iyi epoch |")
        print("|---|---|---|---|---|---|---|---|---|")
        for kurulum, et in (("A", e), ("B", e), ("B", eb)):
            v = {t: tablo(rs, et, kurulum, t, "minSADE") for t in (0, 1, 2)}
            v = {t: d for t, d in v.items() if d}
            if not v:
                continue
            f = lambda alan: (lambda m: f"{np.mean(m):.3f} ± {np.std(m):.3f}")(
                [np.mean(list(tablo(rs, et, kurulum, t, alan).values())) for t in v])
            ep = max(x for t in v for x in tablo(rs, et, kurulum, t, "en_iyi_epoch").values())
            kats = ",".join(f"{t}({len(d)})" for t, d in v.items())
            print(f"| {kurulum} | {et} | {kats} | {f('minSADE')} | {f('ortADE')} | {f('APD')} | {f('ADE')} | "
                  f"{f('dogrulama_minSADE')} | ≤{ep:.0f} |")
        if len(tablo(rs, eb, "B", alan="dogrulama_minSADE")) == 7:
            m = lambda et: tablo(rs, et, "B", alan="dogrulama_minSADE")
            fark, iyi, n = kiyasla(m(eb), m(e))
            print(f"\nB lr denetimi (tohum 0, doğrulama minSADE): {eb} − {e} = {fark:+.3f} m, {iyi}/{n} katta iyi → "
                  f"B seçimi **{dif_b_secimi(rs)[0]}**")

    f, iyi = etk_farki(rs)
    if len(f):
        fd, _ = etk_farki(rs, "dogrulama_ADE")
        print(f"\n## Etkileşimsiz ablasyon (A, test ADE; {ETK[0]} − {ETK_REF}, aynı kat × tohum)\n")
        print(f"Fark {f.mean():+.3f} ± {f.std():.3f} m (doğrulama {fd.mean():+.3f}), etkileşimli daha iyi: "
              f"{iyi}/{len(f)} → **{etk_sonucu(f, iyi)}** (eşik ≥{ESIK_M} m ve ≥15/21)")

    print("\n## Transfer (Bölüm 2–3; A, 7 kat ortalaması)\n")
    print("| Etiket | n | Tohum | Kat | Doğrulama ADE | Test ADE | Fark (C-ref, test) |")
    print("|---|---|---|---|---|---|---|")
    etiketler = list(dict.fromkeys(r["etiket"] for r in rs if r["is"].startswith("tf_")))
    for et in etiketler:
        for n in (1, 3, 5):
            for t in (0, 1, 2):
                v = tablo(rs, et, tohum=t, n=n)
                if not v:
                    continue
                test = tablo(rs, et, tohum=t, n=n, alan="ADE")
                fark, iyi, k = kiyasla(test, tablo(rs, "C-ref", tohum=t, n=n, alan="ADE"))
                fs = f"{fark:+.3f} ({iyi}/{k})" if et != "C-ref" and k else ""
                print(f"| {et} | {n} | {t} | {len(v)} | {ort(v)} | {ort(test)} | {fs} |")
    print(f"\nBölüm 2 kazananı (doğrulama, 21 çift): {c_kazanani(rs) or 'yok (C-ref korunur)'}")

    if any(r["is"].startswith("og_") for r in rs):
        print("\n## Transfer L4, 3 tohum (A; test ADE; tohum başına 7 kat ortalaması → ortalama ± std)\n")
        print("| Koşul | n | Tohum (kat) | Test ADE | Fark (− A-ref) | İyi çift | Karar |")
        print("|---|---|---|---|---|---|---|")
        for et, n in [(OG_ETIKET, None)] + [(e, n) for n in (1, 3, 5) for e in ("A-ref", C_OG, "D")]:
            v = {t: tablo(rs, et, tohum=t, n=n, alan="ADE") for t in (0, 1, 2)}
            v = {t: d for t, d in v.items() if d}
            if not v:
                continue
            m = np.array([np.mean(list(d.values())) for d in v.values()])
            fs = iyis = karar = ""
            if et in (C_OG, "D"):
                f, iyi = transfer_farki(rs, et, n)
                fs, iyis, karar = f"{f.mean():+.3f} ± {f.std():.3f}", f"{iyi}/{len(f)}", transfer_sonucu(f, iyi)
            kats = ",".join(f"{t}({len(d)})" for t, d in v.items())
            ad = "B (yalnız PFF)" if et == OG_ETIKET else et
            print(f"| {ad} | {n or 0} | {kats} | {m.mean():.3f} ± {m.std():.3f} | {fs} | {iyis} | {karar} |")
    print(f"Birleşik CSV: {BIRLESIK}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asama", choices=["1", "2", "3", "t2", "t3", "b", "b3", "l", "c1", "c3", "e", "p", "o", "t4", "d1", "d3", "d3b", "r1", "r1y", "r1s", "r1b"])
    p.add_argument("--paralel", type=int, default=1, help="aynı anda koşan süreç sayısı")
    p.add_argument("--kat", default="hepsi", help="yalnız bu test maçlarının katları, virgülle (duman testi / cihazlara bölme)")
    p.add_argument("--sinir", type=int, default=None, help="en çok bu kadar iş koş (duman testi / süre ölçümü)")
    p.add_argument("--epoch", type=int, default=None, help="epoch sınırını ez (yalnız duman testi)")
    p.add_argument("--lam", type=float, default=None, help="r1b: ivme cezası ağırlığı λ")
    p.add_argument("--liste", action="store_true", help="işleri listele, koşma")
    p.add_argument("--ozet", action="store_true")
    a = p.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    global LAM
    LAM = a.lam
    if a.asama == "r1b" and not a.lam:
        raise SystemExit("--asama r1b için --lam gerekli")
    if a.ozet:
        return ozet(satirlar())
    if not a.asama:
        raise SystemExit("--asama ya da --ozet gerekli")
    katlar = MACLAR if a.kat == "hepsi" else a.kat.split(",")
    hepsi = isler(a.asama, satirlar(), katlar, a.epoch)
    bekleyen = [(i, k) for i, k in hepsi if not (CIKTI / f"{i}.csv").exists()]
    print(f"Aşama {a.asama}: {len(hepsi)} iş, {len(hepsi) - len(bekleyen)} bitmiş, {len(bekleyen)} bekliyor"
          + (f", ilk {a.sinir} koşulacak" if a.sinir else "") + f" | paralel {a.paralel}", flush=True)
    bekleyen = bekleyen[:a.sinir]
    if a.liste:
        for i, k in bekleyen:
            print(i, " ".join(k[1:]))
        return
    with ThreadPoolExecutor(max_workers=a.paralel) as ex:
        sonuc = list(ex.map(lambda x: kos(*x), bekleyen))
    hatali = [i for i, kod in sonuc if kod != 0]
    if hatali:
        raise SystemExit(f"{len(hatali)} iş hatalı (günlük: {GUNLUK}): {hatali}")


if __name__ == "__main__":
    main()
