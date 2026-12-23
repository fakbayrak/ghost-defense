"""Ana deney sonuçları: model zinciri tablosu + şekiller (plan 2026-12-07-ana-deney-sonuclari.md, adım 5–6).
Yeni ölçüm yok; mevcut CSV'lerden birleştirir. Birim: IDSSE = kat başına 1 test maçı, Metrica = kat × 3 maç; tohum başına
birimlerin ortalaması → tohumlar üzerinden ortalama ± std (np.std, ddof=0; gercekcilik.py --ozet ile aynı).

Kaynaklar:
  doğruluk (ADE/ortADE, minSADE₂₀)  IDSSE: saglamlik.csv ("temiz" koşulu; gercekcilik.csv ADE'siyle birebir, betik doğrular)
                                     Metrica: sifiratis_metrica_l4.csv (yoksa gercekcilik_metrica.csv: baseline, pürüzsüz)
  gerçekçilik (APD, ivme aşımı, W1)  gercekcilik.csv | gercekcilik_metrica.csv (düz model satırı; "(örnek ort.)" değil)
  maç bazında / takım ayrımı        saglamlik.csv temiz | ana_mac_takim.csv (scripts/ana_mac_takim.py)

Kullanım: .venv/Scripts/python scripts/ana_sonuclar.py
Çıktı (outputs/sonuclar/): ana_tablo.csv/.md, ana_mac.csv, ana_takim.csv, ana_zincir.png, ana_gercekcilik.png,
ana_mac.png, saglamlik.png (saglamlik.sekil'den).
"""
from ghostdef.grafik import tr_kaydet
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

SON = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar"
URETKEN = {"CVAE", "Difüzyon"}
A_ZINCIR = ["Topa göre rol ort.", "LSTM", "Transformer", "Transformer pürüzsüz", "CVAE", "Difüzyon",
            "Transfer C (5 maç)", "Transfer D (5 maç)"]
B_ZINCIR = ["Sabit hız", "LSTM", "Transformer", "CVAE", "Difüzyon"]
# Renk körü dostu (Okabe–Ito); saglamlik.png de aynı tabloyu kullanır
RENK = {"Topa göre rol ort.": "#999999", "Sabit hız": "#999999", "LSTM": "#E69F00", "Transformer": "#0072B2",
        "Transformer pürüzsüz": "#56B4E9", "CVAE": "#009E73", "Difüzyon": "#D55E00",
        "Transfer C (5 maç)": "#CC79A7", "Transfer D (5 maç)": "#000000"}
# kaynak CSV'lerdeki model adı → kısa ad ("· tN" soneki önceden atılır)
AD = {"Topa göre rol ort. (şablon)": "Topa göre rol ort.", "Topa göre rol ort.": "Topa göre rol ort.",
      "Sabit hız (şablon)": "Sabit hız", "Sabit hız": "Sabit hız", "LSTM (şablon, L4)": "LSTM", "LSTM": "LSTM",
      "Transformer (şablon, L4, lr 1e-4)": "Transformer", "Transformer (şablon, L4, lr 3e-4)": "Transformer",
      "Transformer": "Transformer", "Transformer pürüzsüz (L4)": "Transformer pürüzsüz",
      "Transformer (puruzsuz)": "Transformer pürüzsüz", "CVAE (L4)": "CVAE", "CVAE": "CVAE",
      "Difüzyon (L4)": "Difüzyon", "Difüzyon": "Difüzyon", "Transfer C-og (5 maç, L4)": "Transfer C (5 maç)",
      "Transfer D (5 maç, L4)": "Transfer D (5 maç)"}
OLCUTLER = [("ADE", "ADE / ortADE (m)"), ("minSADE", "minSADE₂₀ (m)"), ("APD", "APD (m)"),
            ("ivme_asim", "İvme aşımı (%)"), ("genislik_W1", "Genişlik W1 (m)"), ("derinlik_W1", "Derinlik W1 (m)")]
VERILER = ["IDSSE", "Metrica"]


def kisa(ad: str):
    """Kaynak model adı → (kısa ad | None, tohum)."""
    m = re.fullmatch(r"(.*) · t(\d)", ad)
    ad, tohum = (m[1], int(m[2])) if m else (ad, None)
    return AD.get(ad), tohum


def oku(ad):
    return pd.read_csv(SON / ad)


def _kisalt(df, tohum_sutunu=True):
    k = df["model"].map(kisa)
    df = df.assign(ad=[x[0] for x in k])
    if "tohum" not in df or not tohum_sutunu:
        df["tohum"] = [x[1] or 0 for x in k]
    return df[df.ad.notna()].drop(columns="model").rename(columns={"ad": "model"})


def dogruluk(veri: str) -> pd.DataFrame:
    """Birim başına satır: veri, model, kurulum, tohum, birim, ADE (ADE/ortADE), minSADE."""
    if veri == "IDSSE":
        d = oku("saglamlik.csv")
        d = _kisalt(d[d.kosul == "temiz"]).rename(columns={"test_mac": "birim"})
    else:
        d = _kisalt(oku("sifiratis_metrica_l4.csv"), tohum_sutunu=False)
        d = d[d.model != "Transfer B (yalnız PFF)"].assign(birim=lambda x: x.kat_modeli + "/" + x.test_mac)
    d = d.assign(ADE_=np.where(d.model.isin(URETKEN), d.ortADE, d.ADE),
                 minSADE=np.where(d.model.isin(URETKEN), d.minSADE, np.nan))
    d = d[["model", "kurulum", "tohum", "birim", "ADE_", "minSADE"]].rename(columns={"ADE_": "ADE"})
    return d


def gerceklik(veri: str) -> pd.DataFrame:
    g = oku("gercekcilik.csv" if veri == "IDSSE" else "gercekcilik_metrica.csv")
    ort = g[g.model.str.endswith(" (örnek ort.)")].assign(model=lambda x: x.model.str.replace(" (örnek ort.)", "", regex=False))
    g = _kisalt(g)   # "(örnek ort.)" satırları eşleşmez, düşer; "Gerçek" de
    ort = _kisalt(ort)
    g = g.merge(ort[["model", "kurulum", "tohum", "kat_modeli", "test_mac", "ADE"]].rename(columns={"ADE": "ortADE_g"}),
                on=["model", "kurulum", "tohum", "kat_modeli", "test_mac"], how="left")
    ivme = "ivme_asim_m" if "ivme_asim_m" in g and veri == "Metrica" else "ivme_asim"
    g = g.assign(birim=g.kat_modeli + "/" + g.test_mac, ivme_asim=g[ivme] * 100)
    return g[["model", "kurulum", "tohum", "birim", "ADE", "APD", "ivme_asim", "genislik_W1", "derinlik_W1",
              "ortADE_g"]].rename(columns={"ADE": "ADE_g", "APD": "APD_g"})


def birlesik(veri: str) -> pd.DataFrame:
    """Doğruluk + gerçekçilik; birim anahtarı veri kaynağına göre (IDSSE: test maçı, Metrica: kat/maç)."""
    d, g = dogruluk(veri), gerceklik(veri)
    if veri == "IDSSE":
        g["birim"] = g.birim.str.split("/").str[1]
    k = ["model", "kurulum", "tohum", "birim"]
    b = d.merge(g, on=k, how="outer")
    # sifiratis'te olmayan (baseline, pürüzsüz) → ADE gercekcilik'ten
    # üretkenlerde (Metrica CVAE: sifiratis_metrica_l4'te yok) ortADE = gercekcilik "(örnek ort.)" satırının ADE'si
    b["ADE"] = b.ADE.fillna(b.ADE_g.where(~b.model.isin(URETKEN), b.ortADE_g))
    b["APD"] = b.APD_g.where(b.model.isin(URETKEN))
    return b.drop(columns=["ADE_g", "APD_g", "ortADE_g"])


def ozetle(b: pd.DataFrame) -> pd.DataFrame:
    """Tohum başına birim ortalaması → tohumlar üzerinden ortalama/std."""
    sut = [o for o, _ in OLCUTLER]
    t = b.groupby(["model", "kurulum", "tohum"])[sut].mean().reset_index()
    n = b.groupby(["model", "kurulum", "tohum"]).birim.nunique().groupby(["model", "kurulum"]).first()
    a = t.groupby(["model", "kurulum"])[sut].agg(["mean", "std"])
    a.columns = [f"{o}_{s}" for o, s in a.columns]
    a["std_n"] = t.groupby(["model", "kurulum"]).tohum.nunique()
    for o in sut:   # np.std (ddof=0), repo konvansiyonu; tek tohumda std yok
        a[f"{o}_std"] = t.groupby(["model", "kurulum"])[o].apply(lambda v: v.std(ddof=0) if v.notna().sum() > 1 else np.nan)
    a = a.rename(columns={"std_n": "tohum_sayisi"}).join(n.rename("birim_sayisi")).reset_index()
    return a.rename(columns={f"{o}_mean": f"{o}_ort" for o in sut})


def tablo() -> pd.DataFrame:
    parcalar = []
    for veri in VERILER:
        o = ozetle(birlesik(veri))
        o.insert(0, "veri", veri)
        parcalar.append(o)
    t = pd.concat(parcalar)
    sira = {(k, m): i for k, zincir in (("A", A_ZINCIR), ("B", B_ZINCIR)) for i, m in enumerate(zincir)}
    t = t[[(k, m) in sira for k, m in zip(t.kurulum, t.model)]]
    t["_s"] = [sira[(k, m)] for k, m in zip(t.kurulum, t.model)]
    return t.sort_values(["veri", "kurulum", "_s"]).drop(columns="_s").reset_index(drop=True)


def hucre(o, s, basamak=2):
    if pd.isna(o):
        return "—"
    f = f"{o:.{basamak}f}".replace(".", ",")
    return f + (f" ± {s:.{basamak}f}".replace(".", ",") if pd.notna(s) else "")


def markdown(t: pd.DataFrame) -> str:
    cikti = ["# Ana tablo — model zinciri (otomatik üretildi: scripts/ana_sonuclar.py)\n",
             "Tohum başına birim (IDSSE: 7 kat/test maçı; Metrica: 7 kat × 3 maç) ortalaması, tohumlar üzerinden ortalama ± std "
             "(3 tohum; baseline'lar ve Transformer pürüzsüz tek tohum → std yok). ADE/ortADE: deterministiklerde ADE, "
             "üretkenlerde ortalama hayalet hatası (ortADE); minSADE₂₀ ve APD yalnız üretkenlerde. İvme/W1: son 3 s, A kurulumu "
             "kıyası için; Metrica ivme aşımı Metrica'nın kendi eşiğiyle. Transfer satırlarında gerçekçilik ölçülmedi (—).\n"]
    for veri in VERILER:
        for kur in "AB":
            s = t[(t.veri == veri) & (t.kurulum == kur)]
            cikti.append(f"\n## {veri} — kurulum {kur}\n")
            cikti.append("| Model | tohum | " + " | ".join(a for _, a in OLCUTLER) + " |")
            cikti.append("|---|---|" + "---|" * len(OLCUTLER))
            for _, r in s.iterrows():
                cikti.append(f"| {r.model} | {int(r.tohum_sayisi)} | " + " | ".join(
                    hucre(r[f"{o}_ort"], r[f"{o}_std"], 1 if o == "ivme_asim" else 2) for o, _ in OLCUTLER) + " |")
    return "\n".join(cikti) + "\n"


# ---------------------------------------------------------------- maç bazında / takım
def mac_bazinda() -> pd.DataFrame:
    d = dogruluk("IDSSE")
    d = d[d.kurulum == "A"]
    t = d.groupby(["model", "birim", "tohum"])[["ADE", "minSADE"]].mean().reset_index()
    a = t.groupby(["model", "birim"]).agg(ADE_ort=("ADE", "mean"), ADE_std=("ADE", lambda v: v.std(ddof=0) if len(v) > 1 else np.nan),
                                         minSADE_ort=("minSADE", "mean"),
                                         minSADE_std=("minSADE", lambda v: v.std(ddof=0) if v.notna().sum() > 1 else np.nan),
                                         tohum_sayisi=("tohum", "nunique")).reset_index()
    a = a.rename(columns={"birim": "test_mac"})
    a = a[a.model.isin(A_ZINCIR)]
    a["_s"] = a.model.map(A_ZINCIR.index)
    return a.sort_values(["_s", "test_mac"]).drop(columns="_s").reset_index(drop=True)


def takim_farki(esik_m=0.05) -> pd.DataFrame:
    """Düsseldorf savunurken − rakip savunurken (ana metrik), (tohum, maç) çiftleri üzerinden."""
    x = _kisalt(pd.read_csv(SON / "ana_mac_takim.csv"), tohum_sutunu=True)
    x["ana"] = np.where(x.model.isin(URETKEN), x.ortADE, x.ADE)
    p = x.pivot_table(index=["model", "tohum", "test_mac"], columns="takim", values="ana").reset_index()
    p["fark"] = p.dusseldorf_savunur - p.rakip_savunur
    w = x.pivot_table(index=["model", "tohum", "test_mac"], columns="takim", values="pencere").reset_index()
    satir = []
    for m, g in p.groupby("model"):
        n = len(g)
        esik = math.ceil(0.7 * n)
        poz = int((g.fark > 0).sum())
        ort = g.fark.mean()
        karar = ("Düsseldorf savunurken daha kötü" if ort >= esik_m and poz >= esik else
                 "Düsseldorf savunurken daha iyi" if ort <= -esik_m and (n - poz) >= esik else "anlamlı fark yok")
        wm = w[w.model == m]
        satir.append({"model": m, "cift_sayisi": n, "dusseldorf_savunur_ADE": g.dusseldorf_savunur.mean(),
                      "rakip_savunur_ADE": g.rakip_savunur.mean(), "fark_ort": ort, "fark_poz_cift": poz,
                      "esik_cift": esik, "karar": karar,
                      "pencere_dusseldorf": int(wm.dusseldorf_savunur.sum() / g.tohum.nunique()),
                      "pencere_rakip": int(wm.rakip_savunur.sum() / g.tohum.nunique())})
    r = pd.DataFrame(satir)
    r["_s"] = r.model.map(A_ZINCIR.index)
    return r.sort_values("_s").drop(columns="_s").reset_index(drop=True)


# ---------------------------------------------------------------- tutarlılık
def dogrula():
    """saglamlik.csv temiz == gercekcilik.csv ADE (aynı model/tohum/maç), kat/tohum sayıları beklenen."""
    s = _kisalt(oku("saglamlik.csv").query("kosul == 'temiz'"))
    g = _kisalt(oku("gercekcilik.csv"))
    m = s.merge(g, on=["model", "kurulum", "tohum", "test_mac"], suffixes=("_s", "_g"))
    d = (m.ADE_s - m.ADE_g).abs()
    # deterministikler birebir; üretkenlerde örnekleme tohum akışı betiklere göre farklı → örnekleme gürültüsü (≤0,02 m)
    fark = d[~m.model.isin(URETKEN)].max()
    assert len(m) > 100 and fark < 1e-3 and d[m.model.isin(URETKEN)].max() < 0.02, (len(m), fark)
    for veri in VERILER:
        t = ozetle(birlesik(veri))
        for ad in ("Transformer", "CVAE", "Difüzyon", "LSTM"):
            for kur in "AB":
                r = t[(t.model == ad) & (t.kurulum == kur)].iloc[0]
                assert r.tohum_sayisi == 3 and r.birim_sayisi == (7 if veri == "IDSSE" else 21), (veri, ad, kur, r.to_dict())
    return fark


# ---------------------------------------------------------------- şekiller
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def sekil_zincir(t):
    plt = _plt()
    fig, eks = plt.subplots(2, 2, figsize=(13, 8))
    for i, veri in enumerate(VERILER):
        for j, (kur, zincir) in enumerate((("A", A_ZINCIR), ("B", B_ZINCIR))):
            ax = eks[i, j]
            s = t[(t.veri == veri) & (t.kurulum == kur)].set_index("model").reindex(zincir)
            x = np.arange(len(zincir))
            # Daraltılmış eksen: çubuk yerine nokta (çubuk sıfırdan başlamazsa yanıltır); baseline ölçek dışı → üst kenarda ok
            ogren = s.drop(index=zincir[0])
            alt = np.nanmin([ogren.ADE_ort.min(), ogren.minSADE_ort.min()])
            ust = ogren.ADE_ort.max()
            pay = 0.08 * (ust - alt)
            ax.set_ylim(alt - pay, ust + 2 * pay)
            ymax = ax.get_ylim()[1]
            for xi, m in zip(x, zincir):
                v, e = s.loc[m, "ADE_ort"], s.loc[m, "ADE_std"]
                if v > ymax:
                    ax.plot(xi, ymax - pay * 0.6, marker="^", ms=10, color=RENK[m], clip_on=False)
                    ax.text(xi, ymax - pay * 1.4, f"{v:.2f} ↑".replace(".", ","), ha="center", va="top", fontsize=8)
                    continue
                ax.errorbar(xi, v, yerr=0 if pd.isna(e) else e, fmt="o", ms=9, color=RENK[m], capsize=4, elinewidth=1.5)
                ax.text(xi + 0.12, v, f"{v:.2f}".replace(".", ","), ha="left", va="center", fontsize=8)
            ax.errorbar(x, s.minSADE_ort, yerr=s.minSADE_std.fillna(0), fmt="D", mfc="white", mec="black", ecolor="black",
                        ms=6, capsize=2, label="minSADE₂₀ (üretken)")
            ax.set_xlim(-0.5, len(zincir) - 0.3)
            ax.set_xticks(x, zincir, rotation=30, ha="right")
            ax.set(title=f"{veri} — kurulum {kur} ({'hayalet, savunma verilmez' if kur == 'A' else 'savunmanın 2 s geçmişi verilir'})",
                   ylabel="ADE, son 3 s (m; üretkende ortADE)")
            ax.grid(axis="y", alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Model zinciri: ortalama ± std (3 tohum; baseline ve pürüzsüz tek tohum)")
    fig.tight_layout()
    tr_kaydet(fig, SON / "ana_zincir.png", dpi=150)


def sekil_gercekcilik(t):
    plt = _plt()
    s = t[(t.veri == "IDSSE") & (t.kurulum == "A")].set_index("model")
    modeller = [m for m in A_ZINCIR if pd.notna(s.loc[m, "genislik_W1_ort"])]
    g0 = oku("gercekcilik.csv")
    gercek_asim = g0[(g0.model == "Gerçek") & (g0.kurulum == "A")].ivme_asim.mean() * 100
    fig, eks = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (o, bas, ref) in zip(eks, [("genislik_W1", "Takım genişliği W1 (m; küçük = gerçeğe yakın)", 0),
                                       ("derinlik_W1", "Takım derinliği W1 (m; küçük = gerçeğe yakın)", 0),
                                       ("ivme_asim", "İvme eşiği aşımı (%; gerçekte ≈%0,1)", gercek_asim)]):
        x = np.arange(len(modeller))
        ax.bar(x, s.loc[modeller, f"{o}_ort"], yerr=s.loc[modeller, f"{o}_std"].fillna(0),
               color=[RENK[m] for m in modeller], capsize=3, width=0.7)
        ax.axhline(ref, color="black", ls="--", lw=1, label="Gerçek")
        ax.set_xticks(x, modeller, rotation=35, ha="right")
        ax.set_title(bas, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("AS1 gerçekçilik — IDSSE, kurulum A (7 kat; ortalama ± std, 3 tohum)")
    fig.tight_layout()
    tr_kaydet(fig, SON / "ana_gercekcilik.png", dpi=150)


def sekil_mac(mac, takim):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [3, 1.6]})
    maclar = sorted(mac.test_mac.unique())
    zincir = [m for m in A_ZINCIR if m in set(mac.model)]
    gen = 0.8 / len(zincir)
    for k, m in enumerate(zincir):
        s = mac[mac.model == m].set_index("test_mac").reindex(maclar)
        ax.bar(np.arange(len(maclar)) + (k - (len(zincir) - 1) / 2) * gen, s.ADE_ort, gen, yerr=s.ADE_std.fillna(0),
               color=RENK[m], label=m, capsize=1.5, error_kw={"lw": 0.8})
    ax.set_xticks(np.arange(len(maclar)), [f"{m}\n{'Köln–Bayern' if m == 'J03WMX' else 'Bochum–Leverkusen' if m == 'J03WN1' else 'Düsseldorf'}"
                                           for m in maclar], fontsize=8)
    ax.set(ylabel="ADE, son 3 s (m; üretkende ortADE)", title="Maç bazında ADE — kurulum A (katın test maçı; 3 tohum ± std)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 12.8)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    if len(takim):
        z = [m for m in zincir if m in set(takim.model)]
        x = np.arange(len(z))
        bx.bar(x - 0.2, takim.set_index("model").loc[z, "dusseldorf_savunur_ADE"], 0.4, color="#0072B2", label="Düsseldorf savunurken")
        bx.bar(x + 0.2, takim.set_index("model").loc[z, "rakip_savunur_ADE"], 0.4, color="#E69F00", label="Rakip savunurken")
        bx.set_xticks(x, z, rotation=40, ha="right", fontsize=7)
        bx.set(ylabel="ADE (m)", title="Düsseldorf maçları (5): savunan takıma göre")
        bx.grid(axis="y", alpha=0.3)
        bx.legend(fontsize=7)
    fig.tight_layout()
    tr_kaydet(fig, SON / "ana_mac.png", dpi=150)


def main():
    fark = dogrula()
    print(f"Tutarlılık: saglamlik.csv temiz − gercekcilik.csv ADE, deterministiklerde en büyük fark {fark:.1e} m")
    t = tablo()
    t.to_csv(SON / "ana_tablo.csv", index=False, encoding="utf-8")
    (SON / "ana_tablo.md").write_text(markdown(t), encoding="utf-8")
    mac = mac_bazinda()
    mac.to_csv(SON / "ana_mac.csv", index=False, encoding="utf-8")
    takim = takim_farki() if (SON / "ana_mac_takim.csv").exists() else pd.DataFrame()
    if len(takim):
        takim.to_csv(SON / "ana_takim.csv", index=False, encoding="utf-8")
    sekil_zincir(t)
    sekil_gercekcilik(t)
    sekil_mac(mac, takim)
    import saglamlik   # AS3 bozulma eğrisi (ana_sonuclar renk/ad tablosunu kullanır)
    saglamlik.sekil(saglamlik.oku())
    print(t.to_string())
    print(mac.to_string())
    print(takim.to_string() if len(takim) else "takım ayrımı yok")


if __name__ == "__main__":
    main()
