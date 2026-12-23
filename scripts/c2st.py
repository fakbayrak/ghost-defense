"""C2ST — IDSSE (7 kat) ve Metrica (3 maç sıfır atış) gerçekçilik ayırt edici değerlendirmesi.

Plan: docs/plans/2026-12-19-c2st.md.
Kurulum A L4 modelleri (outputs/modeller/ayar/), son 3 s (T=30, 10 Hz, adim=10).
Çıktılar (outputs/sonuclar/):
  c2st_kat.csv   — (veri, model, tohum, kat_modeli, test_mac) başına 3 ayırt edici AUC/ACC
  c2st_ozet.csv  — veri ve model başına ort ± std + önceden sabit AS1 kuralı
  c2st_onem.csv  — veri ve model başına HGB-tümü permütasyon özellik önemi
  c2st_ozet.png  — Okabe–Ito renkli, Türkçe karakterli, 0,50 referans çizgili şekil

Kullanım:
  .venv/Scripts/python scripts/c2st.py --veri hepsi
  .venv/Scripts/python scripts/c2st.py --veri idsse --devam
  .venv/Scripts/python scripts/c2st.py --ozet
"""
from ghostdef.grafik import tr_kaydet
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ghostdef import c2st
from ghostdef.data import metrica
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, tahmin_et, yukle
from ghostdef.modeller.cvae import HayaletCVAE
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.lstm import RolLSTM
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
MOD = KOK / "modeller"
SON = KOK / "sonuclar"
KAT_CSV = SON / "c2st_kat.csv"
OZET_CSV = SON / "c2st_ozet.csv"
ONEM_CSV = SON / "c2st_onem.csv"
OZET_PNG = SON / "c2st_ozet.png"

ANAHTAR = ("veri", "model", "tohum", "kat_modeli", "test_mac")
LSTM, TR, TR_P = "LSTM", "Transformer", "Transformer (pürüzsüz)"
CV, DF, DF_ORT, GVG = "CVAE", "Difüzyon", "Difüzyon (örnek ort.)", "Gerçek vs. Gerçek"
MODEL_SIRA = [LSTM, TR, TR_P, CV, DF, DF_ORT, GVG]

# Okabe–Ito renk paleti (scripts/ana_sonuclar.py ile uyumlu)
RENK = {
    LSTM: "#E69F00",
    TR: "#0072B2",
    TR_P: "#56B4E9",
    CV: "#009E73",
    DF: "#D55E00",
    DF_ORT: "#CC79A7",
    GVG: "#999999",
}

AYIRT_EDICILER = [
    ("hgb_tum", "HGB (tümü)"),
    ("hgb_sekil", "HGB (şekil+bağlam)"),
    ("cnn", "1D-CNN"),
]

# (ad, sınıf, yol şablonu, tohumlar) — Kurulum A, L4 ağırlıkları
L4_A = [
    (LSTM, RolLSTM, "ayar/lstm/t{t}/A/{kat}.pt", (0, 1, 2)),
    (TR, HayaletTransformer, "ayar/a3_lr1e-4/t{t}/A/{kat}.pt", (0, 1, 2)),
    (TR_P, HayaletTransformer, "ayar/a3_puruzsuz/t0/A/{kat}.pt", (0,)),
    (CV, HayaletCVAE, "ayar/cv_b1_e2/t{t}/A/{kat}.pt", (0, 1, 2)),
    (DF, HayaletDifuzyon, "ayar/d3_v/t{t}/A/{kat}.pt", (0, 1, 2)),
]


def test_maclari(veri: str, kat: dict) -> list[tuple[str, Path]]:
    if veri == "metrica":
        return [(m, VERI_KOK / "metrica") for m in metrica.MACLAR]
    return [(kat["test"][0], VERI_KOK / "idsse")]


def _csv_oku(yol: Path) -> list[dict]:
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _kat_yaz(yeni: list[dict], yol: Path = KAT_CSV) -> None:
    if not yeni:
        return
    anahtarlar = {tuple(str(r[a]) for a in ANAHTAR) for r in yeni}
    satirlar = [r for r in _csv_oku(yol) if tuple(r[a] for a in ANAHTAR) not in anahtarlar] + yeni
    yol.parent.mkdir(parents=True, exist_ok=True)
    alanlar = list(yeni[0].keys())
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)


def _onem_birlestir_yaz(yeni_kayitlar: dict[tuple[str, str], list[np.ndarray]], yol: Path = ONEM_CSV) -> None:
    """`(veri, model) -> [onem_dizisi, ...]` sözlüğünü mevcut CSV ile birleştirip yazar."""
    if not yeni_kayitlar:
        return
    eskiler = [r for r in _csv_oku(yol) if (r["veri"], r["model"]) not in yeni_kayitlar]
    satirlar = list(eskiler)
    sekil_set = set(c2st.SEKIL_BAGLAM_ADLAR)
    for (veri, model), diziler in yeni_kayitlar.items():
        mat = np.stack(diziler, axis=0)
        ort = mat.mean(axis=0)
        std = mat.std(axis=0)
        sira = np.argsort(-ort)
        for rnk, j in enumerate(sira, start=1):
            ad = c2st.OZELLIK_ADLARI[int(j)]
            grup = "şekil+bağlam" if ad in sekil_set else "kinematik"
            satirlar.append({
                "veri": veri,
                "model": model,
                "sira": rnk,
                "ozellik": ad,
                "grup": grup,
                "onem_ort": f"{float(ort[j]):.6f}",
                "onem_std": f"{float(std[j]):.6f}",
            })
    sira_map = {m: i for i, m in enumerate(MODEL_SIRA)}
    satirlar.sort(key=lambda r: (r["veri"], sira_map.get(r["model"], 99), int(r["sira"])))
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["veri", "model", "sira", "ozellik", "grup", "onem_ort", "onem_std"])
        w.writeheader()
        w.writerows(satirlar)


def _degerlendir_cift(sav_g, sav_s, hucum, top, mask, X_g, sekil_idx, yari,
                      cihaz: str, tohum: int) -> tuple[dict, np.ndarray]:
    """Tek (gerçek, sahte) çifti üzerinde HGB-tümü (+önem), HGB-şekil ve 1D-CNN."""
    X_s, _, _ = c2st.pencere_ozellikleri(sav_s, hucum, top, mask)
    h_tum = c2st.hgb_c2st(X_g, X_s, yari, tohum=tohum, onem_hesapla=True)
    h_sek = c2st.hgb_c2st(X_g[:, sekil_idx], X_s[:, sekil_idx], yari, tohum=tohum, onem_hesapla=False)
    cn = c2st.cnn_c2st(sav_g, sav_s, hucum, top, mask, yari, cihaz=cihaz, tohum=tohum)
    sonuc = {
        "hgb_tum_auc": round(h_tum["auc"], 6),
        "hgb_tum_acc": round(h_tum["acc"], 6),
        "hgb_sekil_auc": round(h_sek["auc"], 6),
        "hgb_sekil_acc": round(h_sek["acc"], 6),
        "cnn_auc": round(cn["auc"], 6),
        "cnn_acc": round(cn["acc"], 6),
    }
    return sonuc, h_tum["onem"]


def veri_kos(veri: str, bitmis: set[tuple], cihaz: str, metrica_tohum: str = "hepsi") -> None:
    katlar = mac_disari_katlar(MACLAR)
    onem_havuz: dict[tuple[str, str], list[np.ndarray]] = {}
    t_bas = time.time()

    for kat in katlar:
        km = kat["test"][0]
        maclar = test_maclari(veri, kat)
        sab_kat = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
        onbellek: dict[tuple, tuple] = {}

        def veri_al(m: str, klasor: Path, sablon: Sablon):
            a = (m, sablon.savunma.tobytes())
            if a not in onbellek:
                ds = PencereVeriSeti([m], klasor=klasor, kurulum="A", adim=10, sablon=sablon)
                y, H = cihaza(ds.yigin(), cihaz), ds.gecmis
                yari = c2st.pencere_devresi(m, klasor, uzunluk=ds.uzunluk, adim=10)
                assert len(yari) == len(ds), (m, len(yari), len(ds))
                sav_g = y["hedef"][:, H:].cpu().numpy()
                hucum = y["hucum"][:, H:].cpu().numpy()
                top = y["top"][:, H:].cpu().numpy()
                mask = y["mask"][:, H:].cpu().numpy()
                seg_id = y["segment"].cpu().numpy()
                X_g, _, sekil_idx = c2st.pencere_ozellikleri(sav_g, hucum, top, mask)
                onbellek[a] = (y, H, yari, sav_g, hucum, top, mask, seg_id, X_g, sekil_idx)
            return onbellek[a]

        # Gerçek vs. Gerçek (akıl sağlığı kontrolü, tohum 0)
        for m, klasor in maclar:
            if (veri, GVG, "0", km, m) in bitmis:
                continue
            t0 = time.time()
            _, _, yari, sav_g, hucum, top, mask, seg_id, _, _ = veri_al(m, klasor, sab_kat)
            r = c2st.gercek_vs_gercek(sav_g, hucum, top, mask, seg_id, yari, cihaz=cihaz, tohum=0)
            satir = {
                "veri": veri, "model": GVG, "tohum": 0, "kat_modeli": km, "test_mac": m,
                "n_pencere": len(yari),
                **{k: round(v, 6) for k, v in r.items()},
            }
            _kat_yaz([satir])
            bitmis.add((veri, GVG, "0", km, m))
            print(f"[{veri}] {GVG} {km}/{m}: HGB={r['hgb_tum_auc']:.3f} şekil={r['hgb_sekil_auc']:.3f} "
                  f"CNN={r['cnn_auc']:.3f} ({time.time()-t0:.1f}s)", flush=True)

        # Model koşuları
        for ad, sinif, yol_sablon, tohumlar in L4_A:
            if veri == "metrica" and metrica_tohum == "0":
                tohumlar = (0,)
            for t in tohumlar:
                dosya = MOD / yol_sablon.format(t=t, kat=km)
                if not dosya.exists():
                    print(f"[{veri}] ATLANDI (yok): {dosya}", flush=True)
                    continue
                hedef_adlar = [ad, DF_ORT] if (ad == DF and veri == "idsse" and t == 0) else [ad]
                if all((veri, a, str(t), km, m) in bitmis for a in hedef_adlar for m, _ in maclar):
                    continue

                model, k = yukle(dosya, sinif, cihaz)
                if ad in (CV, DF):
                    # Ana satırlarda yalnız tek örnek (k=0) kullanılır; tüm tohum/veride aynı K=1 akışı.
                    model.K = 1
                sab_m = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
                for m, klasor in maclar:
                    y, H, yari, sav_g, hucum, top, mask, _, X_g, sekil_idx = veri_al(m, klasor, sab_m)
                    yeni = []
                    if (veri, ad, str(t), km, m) not in bitmis:
                        t0 = time.time()
                        model.K = 1 if ad in (CV, DF) else getattr(model, "K", 1)
                        torch.manual_seed(t)
                        if torch.cuda.is_available() and str(cihaz).startswith("cuda"):
                            torch.cuda.manual_seed_all(t)
                        tah = tahmin_et(model, y).float()   # [B, K, L, 11, 2]
                        sav_s = tah[:, 0, H:].cpu().numpy()
                        sonuc, onem = _degerlendir_cift(
                            sav_g, sav_s, hucum, top, mask, X_g, sekil_idx, yari, cihaz=cihaz, tohum=t
                        )
                        yeni.append({
                            "veri": veri, "model": ad, "tohum": t, "kat_modeli": km, "test_mac": m,
                            "n_pencere": len(yari), **sonuc,
                        })
                        onem_havuz.setdefault((veri, ad), []).append(onem)
                        bitmis.add((veri, ad, str(t), km, m))
                        print(f"[{veri}] {ad} t{t} {km}/{m}: HGB={sonuc['hgb_tum_auc']:.3f} "
                              f"şekil={sonuc['hgb_sekil_auc']:.3f} CNN={sonuc['cnn_auc']:.3f} "
                              f"({time.time()-t0:.1f}s)", flush=True)

                    # Ek kontrol: Difüzyon (örnek ort.) yalnız IDSSE tohum 0 (7 kat), K=20 ortalaması
                    if ad == DF and veri == "idsse" and t == 0 and (veri, DF_ORT, str(t), km, m) not in bitmis:
                        t1 = time.time()
                        model.K = 20
                        torch.manual_seed(t)
                        if torch.cuda.is_available() and str(cihaz).startswith("cuda"):
                            torch.cuda.manual_seed_all(t)
                        tah20 = tahmin_et(model, y).float()
                        model.K = 1
                        sav_ort = tah20[:, :, H:].mean(dim=1).cpu().numpy()
                        sonuc_o, onem_o = _degerlendir_cift(
                            sav_g, sav_ort, hucum, top, mask, X_g, sekil_idx, yari, cihaz=cihaz, tohum=t
                        )
                        yeni.append({
                            "veri": veri, "model": DF_ORT, "tohum": t, "kat_modeli": km, "test_mac": m,
                            "n_pencere": len(yari), **sonuc_o,
                        })
                        onem_havuz.setdefault((veri, DF_ORT), []).append(onem_o)
                        bitmis.add((veri, DF_ORT, str(t), km, m))
                        print(f"[{veri}] {DF_ORT} t{t} {km}/{m}: HGB={sonuc_o['hgb_tum_auc']:.3f} "
                              f"şekil={sonuc_o['hgb_sekil_auc']:.3f} CNN={sonuc_o['cnn_auc']:.3f} "
                              f"({time.time()-t1:.1f}s)", flush=True)

                    _kat_yaz(yeni)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        print(f"[{veri}] Kat {km} tamam ({(time.time()-t_bas)/60:.1f} dk)", flush=True)

    _onem_birlestir_yaz(onem_havuz)
    print(f"[{veri}] BİTTİ — toplam {(time.time()-t_bas)/60:.2f} dk", flush=True)


# ---------------------------------------------------------------- özet, AS1 ve grafik
def _tablo(rs: list[dict], veri: str, model: str, tohum: str, alan: str) -> dict[str, float]:
    """{kat_modeli: o kattaki test maçlarının ortalaması} (IDSSE 1 maç, Metrica 3 maç)."""
    d: dict[str, list[float]] = {}
    for r in rs:
        if r["veri"] == veri and r["model"] == model and str(r["tohum"]) == str(tohum):
            d.setdefault(r["kat_modeli"], []).append(float(r[alan]))
    return {k: float(np.mean(v)) for k, v in d.items()}


def as1_karsilastir(rs: list[dict], veri: str, rakip: str, alan: str) -> tuple[float, int, int, str]:
    """Difüzyon − rakip aynı (kat, tohum) çiftleri: (ΔAUC, iyi_çift, n, hüküm).

    Önceden sabit kural (plan 2026-12-19-c2st.md):
      Difüzyon ortalama ≥ 0,02 düşük AUC ve ≥ 15/21 (7 çiftte ≥ 5/7) çiftte önde ise anlamlı daha gerçekçi.
    """
    farklar, iyi = [], 0
    for t in ("0", "1", "2"):
        td = _tablo(rs, veri, DF, t, alan)
        tr = _tablo(rs, veri, rakip, t, alan)
        for k in sorted(set(td) & set(tr)):
            df = td[k] - tr[k]
            farklar.append(df)
            iyi += int(td[k] < tr[k])
    n = len(farklar)
    if n == 0:
        return float("nan"), 0, 0, "eksik"
    dauc = float(np.mean(farklar))
    esik = {21: 15, 7: 5}.get(n)
    if esik is None:
        hukum = "eksik"
    elif dauc <= -0.02 and iyi >= esik:
        hukum = "Difüzyon daha gerçekçi"
    elif dauc >= 0.02 and (n - iyi) >= esik:
        hukum = f"{rakip} daha gerçekçi"
    else:
        hukum = "fark yok"
    return dauc, iyi, n, hukum


def ozet_olustur(kat_yol: Path = KAT_CSV, ozet_yol: Path = OZET_CSV,
                 onem_yol: Path = ONEM_CSV, png_yol: Path = OZET_PNG) -> None:
    rs = _csv_oku(kat_yol)
    if not rs:
        raise SystemExit(f"Sonuç CSV'si yok: {kat_yol}")

    veriler = [v for v in ("idsse", "metrica") if any(r["veri"] == v for r in rs)]
    ozet_satirlar = []
    for veri in veriler:
        modeller = [m for m in MODEL_SIRA if any(r["veri"] == veri and r["model"] == m for r in rs)]
        print(f"\n## {veri.upper()} — C2ST Özet (ideal ROC-AUC = 0,50; tohum başına kat ortalaması → ort ± std)\n")
        print("| Model | Tohum | Kat | HGB (tümü) AUC | HGB (tümü) ACC | HGB (şekil) AUC | HGB (şekil) ACC | 1D-CNN AUC | 1D-CNN ACC |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m in modeller:
            tohumlar = sorted({r["tohum"] for r in rs if r["veri"] == veri and r["model"] == m})
            kat_say = min(len(_tablo(rs, veri, m, t, "hgb_tum_auc")) for t in tohumlar)
            sat = {"veri": veri, "model": m, "n_tohum": len(tohumlar), "n_kat": kat_say}
            hucre = []
            for a, _ in AYIRT_EDICILER:
                for met in ("auc", "acc"):
                    alan = f"{a}_{met}"
                    tv = np.array([np.mean(list(_tablo(rs, veri, m, t, alan).values())) for t in tohumlar])
                    ort = float(tv.mean())
                    std = float(tv.std()) if len(tv) > 1 else None
                    sat[f"{alan}_ort"] = f"{ort:.6f}"
                    sat[f"{alan}_std"] = "" if std is None else f"{std:.6f}"
                    hucre.append(f"{ort:.3f}" + ("" if std is None else f" ± {std:.3f}"))

            for a, _ in AYIRT_EDICILER:
                if m in (DF, GVG):
                    sat[f"as1_{a}_dauc"] = ""
                    sat[f"as1_{a}_iyi"] = ""
                    sat[f"as1_{a}_n"] = ""
                    sat[f"as1_{a}_hukum"] = ""
                else:
                    dauc, iyi, n, hukum = as1_karsilastir(rs, veri, m, f"{a}_auc")
                    sat[f"as1_{a}_dauc"] = "" if np.isnan(dauc) else f"{dauc:.6f}"
                    sat[f"as1_{a}_iyi"] = iyi if n else ""
                    sat[f"as1_{a}_n"] = n if n else ""
                    sat[f"as1_{a}_hukum"] = hukum
            ozet_satirlar.append(sat)
            print(f"| {m} | {','.join(tohumlar)} | {kat_say} | " + " | ".join(hucre) + " |")

        print(f"\nAS1 kuralı ({veri.upper()}; Difüzyon − rakip ≤ −0,02 ve ≥15/21 veya ≥5/7):")
        for s in [x for x in ozet_satirlar if x["veri"] == veri and x["model"] not in (DF, GVG)]:
            parcalar = []
            for a, a_etiket in AYIRT_EDICILER:
                if s[f"as1_{a}_n"]:
                    parcalar.append(
                        f"{a_etiket}: Δ={float(s[f'as1_{a}_dauc']):+.3f} ({s[f'as1_{a}_iyi']}/{s[f'as1_{a}_n']}) → **{s[f'as1_{a}_hukum']}**"
                    )
            print(f"- vs {s['model']}: " + " | ".join(parcalar))

    ozet_yol.parent.mkdir(parents=True, exist_ok=True)
    with open(ozet_yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ozet_satirlar[0].keys()))
        w.writeheader()
        w.writerows(ozet_satirlar)
    print(f"\nÖzet CSV: {ozet_yol}")

    # En önemli ilk 3 özellik (varsa)
    onem_sat = _csv_oku(onem_yol)
    if onem_sat:
        print("\n## En Çok Ele Veren İlk 3 Özellik (HGB-tümü permütasyon önemi)")
        for veri in veriler:
            print(f"\n### {veri.upper()}")
            for m in MODEL_SIRA:
                ilk = [r for r in onem_sat if r["veri"] == veri and r["model"] == m and int(r["sira"]) <= 3]
                if ilk:
                    txt = ", ".join(f"{r['ozellik']} ({float(r['onem_ort']):.3f})" for r in ilk)
                    print(f"- {m}: {txt}")

    _sekil_ciz(ozet_satirlar, veriler, png_yol)
    print(f"Şekil: {png_yol}")


def _sekil_ciz(ozet_satirlar: list[dict], veriler: list[str], png_yol: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    n_pan = len(veriler)
    fig, axes = plt.subplots(1, n_pan, figsize=(7.2 * n_pan, 5.2), sharey=True, squeeze=False)
    basliklar = {"idsse": "IDSSE (ana test, 7 kat)", "metrica": "Metrica (sıfır atış, 3 maç)"}

    for ax, veri in zip(axes[0], veriler):
        satirlar = {r["model"]: r for r in ozet_satirlar if r["veri"] == veri}
        modeller = [m for m in MODEL_SIRA if m in satirlar]
        x = np.arange(len(AYIRT_EDICILER))
        gen = 0.80 / max(len(modeller), 1)
        bas_ofset = -0.40 + gen / 2

        ax.axhline(0.50, color="#333333", linestyle="--", linewidth=1.2, zorder=1, label="İdeal (0,50)")
        for i, m in enumerate(modeller):
            r = satirlar[m]
            deger = [float(r[f"{a}_auc_ort"]) for a, _ in AYIRT_EDICILER]
            hata = [0.0 if r[f"{a}_auc_std"] == "" else float(r[f"{a}_auc_std"]) for a, _ in AYIRT_EDICILER]
            ax.bar(
                x + bas_ofset + i * gen, deger, width=gen * 0.92,
                color=RENK.get(m, "#777777"), edgecolor="white", linewidth=0.5,
                yerr=hata if any(h > 0 for h in hata) else None,
                error_kw={"elinewidth": 1.0, "capsize": 2, "ecolor": "#222222"},
                label=m, zorder=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([etiket for _, etiket in AYIRT_EDICILER], fontsize=10)
        ax.set_ylim(0.45, 1.04)
        ax.set_title(basliklar.get(veri, veri.upper()), fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("ROC-AUC (0,50'ye yakın = daha gerçekçi)", fontsize=10)

    # Ortak efsane (tekrarları at)
    handles, labels = [], []
    gorulen = set()
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in gorulen:
                handles.append(h)
                labels.append(l)
                gorulen.add(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=min(len(labels), 4), frameon=False, fontsize=9)
    fig.suptitle("C2ST — Gerçek vs. Hayalet Ayırt Etme Başarısı (Kurulum A)", fontsize=12.5, fontweight="bold", y=1.06)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    png_yol.parent.mkdir(parents=True, exist_ok=True)
    tr_kaydet(fig, png_yol, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="hepsi", choices=["idsse", "metrica", "hepsi"])
    p.add_argument("--devam", action="store_true", help="c2st_kat.csv'de olan satırları atla")
    p.add_argument("--ozet", action="store_true", help="yalnız özet CSV + şekil üret")
    p.add_argument("--cihaz", default="cuda", help="cuda veya cpu")
    p.add_argument("--metrica-tohum", default="0", choices=["hepsi", "0"],
                   help="Metrica'da 3 tohum veya yalnız tohum 0 (varsayılan: 0)")
    p.add_argument("--tf32", action="store_true",
                   help="matmul TF32 hızlandırmasını aç (ort |fark| ~5,6 mm)")
    a = p.parse_args()

    if a.ozet:
        return ozet_olustur()

    if a.tf32:
        torch.set_float32_matmul_precision("high")

    cihaz = a.cihaz if (a.cihaz != "cuda" or torch.cuda.is_available()) else "cpu"
    bitmis = {tuple(r[k] for k in ANAHTAR) for r in _csv_oku(KAT_CSV)} if a.devam else set()
    veriler = ["idsse", "metrica"] if a.veri == "hepsi" else [a.veri]
    print(f"Cihaz: {cihaz} | veri: {veriler} | devam: {a.devam} | metrica_tohum: {a.metrica_tohum}", flush=True)
    t_genel = time.time()
    for v in veriler:
        veri_kos(v, bitmis, cihaz, metrica_tohum=a.metrica_tohum)
    ozet_olustur()
    print(f"Toplam süre: {(time.time()-t_genel)/60:.2f} dk", flush=True)


if __name__ == "__main__":
    betik_calistir(main)
