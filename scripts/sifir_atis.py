"""Kayıtlı modelleri yeniden eğitmeden test eder (P3; plan docs/plans/2026-11-20-metrica-sifir-atis.md).

  --veri metrica : her IDSSE kat modeli (ve tek PFF modeli) Metrica'nın 3 maçında, maç başına ayrı satır.
                   Metrica hiçbir eğitim/şablon/seçimde kullanılmaz; her model kendi kayıtlı şablonuyla.
  --topz0        : aynı modeller IDSSE'de kendi test maçlarında top z = 0 ile (Metrica'da z yok → düşüşün
                   z eksikliğinden gelen payı). Model adlarına " · top z=0" eklenir.

Kullanım:
    .venv/Scripts/python scripts/sifir_atis.py --veri metrica [--devam]
    .venv/Scripts/python scripts/sifir_atis.py --topz0 [--devam]
    python scripts/sifir_atis.py --veri metrica --l4 [--devam]   # Colab: L4 modelleri, 3 tohum → *_l4.csv
Çıktılar: outputs/sonuclar/sifiratis_metrica.csv, outputs/sonuclar/topz0_idsse.csv, sifiratis_metrica_l4.csv
          (model, kurulum, kat_modeli, test_mac, pencere, ADE, FDE, ADE_tam; anahtar satırlar üzerine yazılır).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ghostdef import metrikler
from ghostdef.baseline.basit import SabitHiz, TopaGoreRolOrtalamasi
from ghostdef.data import metrica
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, degerlendir, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.lstm import RolLSTM
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
MOD = KOK / "modeller"
ONEGITIM = MOD / "onegitim" / "A_esik0.pt"

# (model adı — diğer CSV'lerle aynı, sınıf, kurulum, kat başına yol şablonu ya da tek model yolu)
SINIR_AGLARI = [
    ("LSTM (rol başına, şablon)", RolLSTM, "A", "lstm_sablon/A/{kat}.pt"),
    ("LSTM (rol başına, şablon)", RolLSTM, "B", "lstm_sablon/B/{kat}.pt"),
    ("Transformer (şablon)", HayaletTransformer, "A", "transformer/A/{kat}.pt"),
    ("Transformer (şablon)", HayaletTransformer, "B", "transformer/B/{kat}.pt"),
    ("Transfer B (yalnız PFF)", HayaletTransformer, "A", None),
    ("Transfer C (5 maç)", HayaletTransformer, "A", "transfer/C5/{kat}.pt"),
    ("Transfer D (5 maç)", HayaletTransformer, "A", "transfer/D5/{kat}.pt"),
]
# --l4: Colab L4'te eğitilen 3 tohumlu modeller (ayar turu + plan 2026-11-27-l4-lstm-metrica.md); tohum model adında
L4_AGLARI = [
    (f"{ad} · t{t}", sinif, kurulum, f"ayar/{klasor}/t{t}/{kurulum}/{{kat}}.pt")
    for t in (0, 1, 2)
    for ad, sinif, kurulum, klasor in [
        ("LSTM (şablon, L4)", RolLSTM, "A", "lstm"),
        ("LSTM (şablon, L4)", RolLSTM, "B", "lstm"),
        ("Transformer (şablon, L4, lr 1e-4)", HayaletTransformer, "A", "a3_lr1e-4"),
        ("Transformer (şablon, L4, lr 3e-4)", HayaletTransformer, "B", "a0_varsayilan"),
        ("Difüzyon (L4)", HayaletDifuzyon, "A", "d3_v"),             # plan 2026-12-07-ana-deney-sonuclari.md
        ("Difüzyon (L4)", HayaletDifuzyon, "B", "d3_v_lr0.0003"),    # B: d3 lr denetimi (3e-4)
    ]
] + [
    # transfer L4 (plan 2026-12-03-metrica-harita-l4-transfer.md): Drive'daki transfer/ → yerelde ayar/transfer/; tohum 0 kökte
    (f"{ad} · t{t}", HayaletTransformer, "A", yol.format(t=t, tk="" if t == 0 else f"t{t}/"))
    for t in (0, 1, 2)
    for ad, yol in [
        ("Transfer B (yalnız PFF, L4)", "ayar/onegitim/t{t}/A_esik0.pt"),   # {kat} yok → tek model
        ("Transfer C-og (5 maç, L4)", "ayar/transfer/C-og5/{tk}{{kat}}.pt"),
        ("Transfer D (5 maç, L4)", "ayar/transfer/D5/{tk}{{kat}}.pt"),
    ]
]
TOPZ0_MODELLERI ={"Transformer (şablon)", "Transfer B (yalnız PFF)", "Transfer C (5 maç)", "Transfer D (5 maç)"}
BASELINE = [("Topa göre rol ort. (şablon)", TopaGoreRolOrtalamasi, "A/B"), ("Sabit hız (şablon)", SabitHiz, "B")]
ANAHTAR = ("model", "kurulum", "kat_modeli", "test_mac")


def sablon_al(k: dict) -> Sablon:
    return Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))


def test_kumeleri(veri: str, kat: dict, kurulum: str, sab: Sablon) -> dict:
    """{test_mac: PencereVeriSeti}. Metrica: 3 maç ayrı; topz0: katın IDSSE test maçı, top z = 0."""
    if veri == "metrica":
        return {m: PencereVeriSeti([m], klasor=VERI_KOK / "metrica", kurulum=kurulum, adim=10, sablon=sab)
                for m in metrica.MACLAR}
    m = kat["test"][0]
    return {m: PencereVeriSeti([m], kurulum=kurulum, adim=10, sablon=sab, top_z_kullan=False)}


def satir(model, kurulum, kat_modeli, test_mac, n, g, tam):
    return {"model": model, "kurulum": kurulum, "kat_modeli": kat_modeli, "test_mac": test_mac, "pencere": n,
            "ADE": g["ADE"], "FDE": g["FDE"], "ADE_tam": tam.get("ADE", np.nan),
            **{k: g.get(k, np.nan) for k in ("minSADE", "ortADE", "APD")}}   # üretkenlerde dolu


def sinir_aglari(veri, ek, katlar, bitmis, cihaz, aglar=SINIR_AGLARI):
    for ad, sinif, kurulum, yol in aglar:
        if veri == "topz0" and ad not in TOPZ0_MODELLERI:
            continue
        for kat in katlar:
            km = kat["test"][0]
            tek = yol is None or "{kat}" not in yol   # kat başına değil, tek PFF modeli
            if tek and veri == "metrica" and km != katlar[0]["test"][0]:
                continue   # tek PFF modeli: Metrica'da bir kez yeter
            dosya = ONEGITIM if yol is None else MOD / yol.format(kat=km)
            kat_modeli = "PFF" if tek and veri == "metrica" else km
            if veri == "metrica" and all((ad + ek, kurulum, kat_modeli, m) in bitmis for m in metrica.MACLAR):
                continue
            if veri == "topz0" and (ad + ek, kurulum, kat_modeli, km) in bitmis:
                continue
            if not dosya.exists():   # ör. d3b bitmeden B difüzyon t1–2 → sonra --devam
                print(f"YOK: {dosya} — atlandı", flush=True)
                continue
            model, k = yukle(dosya, sinif, cihaz)
            for m, ds in test_kumeleri(veri, kat, kurulum, sablon_al(k)).items():
                y = cihaza(ds.yigin(), cihaz)
                H, L = ds.gecmis, ds.uzunluk
                torch.manual_seed(0)   # üretken örnekler tekrarlanabilir (deterministiklerde etkisiz)
                g = degerlendir(model, y, H, L)
                tam = degerlendir(model, y, 0, L) if kurulum == "A" else {}
                yield satir(ad + ek, kurulum, kat_modeli, m, len(ds), g, tam)
            print(f"{ad}{ek} {kurulum} {kat_modeli}: tamam", flush=True)


def baselinelar(katlar, bitmis):
    for kat in katlar:
        km = kat["test"][0]
        sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
        egitim = PencereVeriSeti(kat["egitim"], sablon=sab)
        for m, ds in test_kumeleri("metrica", kat, "B", sab).items():
            y = ds.yigin()
            H, L = ds.gecmis, ds.uzunluk
            for ad, sinif, kurulum in BASELINE:
                if (ad, kurulum, km, m) in bitmis:
                    continue
                t = sinif().fit(egitim).tahmin(y)
                olc = lambda bas: metrikler.hepsi(t[:, :, bas:L], y["hedef"][:, bas:L],
                                                  y["mask"][:, bas:L, N_TAKIM:TOP])
                yield satir(ad, kurulum, km, m, len(ds), olc(H), olc(0) if kurulum != "B" else {})
        print(f"Baseline'lar {km}: tamam", flush=True)


def yaz(yol: Path, yeni: list):
    eski = []
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            eski = list(csv.DictReader(f))
    anahtarlar = {tuple(str(r[a]) for a in ANAHTAR) for r in yeni}
    satirlar = [r for r in eski if tuple(r[a] for a in ANAHTAR) not in anahtarlar] + yeni
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yeni[0]))
        w.writeheader()
        w.writerows(satirlar)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--veri", choices=["metrica"])
    g.add_argument("--topz0", action="store_true")
    p.add_argument("--devam", action="store_true", help="CSV'de olan satırları atla")
    p.add_argument("--l4", action="store_true", help="yalnız Colab L4 modelleri (3 tohum), baseline'sız → *_l4.csv")
    a = p.parse_args()
    veri = "topz0" if a.topz0 else a.veri
    if a.l4 and veri != "metrica":
        raise SystemExit("--l4 yalnız --veri metrica ile")
    yol = KOK / "sonuclar" / ("topz0_idsse.csv" if a.topz0 else
                              "sifiratis_metrica_l4.csv" if a.l4 else "sifiratis_metrica.csv")
    ek = " · top z=0" if a.topz0 else ""
    bitmis = set()
    if a.devam and yol.exists():
        with open(yol, encoding="utf-8") as f:
            bitmis = {tuple(r[k] for k in ANAHTAR) for r in csv.DictReader(f)}
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    katlar = mac_disari_katlar(MACLAR)
    print(f"Cihaz {cihaz} | veri {veri}", flush=True)
    yeni = []
    kaynaklar = [sinir_aglari(veri, ek, katlar, bitmis, cihaz, L4_AGLARI if a.l4 else SINIR_AGLARI)]
    if veri == "metrica" and not a.l4:
        kaynaklar.insert(0, baselinelar(katlar, bitmis))
    for kaynak in kaynaklar:
        for r in kaynak:
            yeni.append(r)
            if len(yeni) % 3 == 0:
                yaz(yol, yeni)   # yarıda kesilirse kayıp olmasın
    if yeni:
        yaz(yol, yeni)
    print(f"CSV: {yol} ({len(yeni)} yeni satır)")


if __name__ == "__main__":
    betik_calistir(main)
