"""Pas modeli şekilleri: pas_guvenilirlik.png (PFF ve SB hedefsiz: lojistik/HGB/Transformer, ölçekli, tohum 0) ve
pas_gorunurluk.png (P2: Transformer güvenilirlik eğrileri + koşul başına log-loss ± tohum std). SB hedefsiz için lojistik
OOF'u adım 3'te yoktu; aynı bölme/seçim kuralıyla burada üretilip outputs/pas/gorunurluk/ altında saklanır.
Kullanım: .venv/Scripts/python scripts/pas_grafik.py  (önce pas_gorunurluk.py)"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ghostdef import metrikler
from ghostdef.data import pas
from ghostdef.modeller import pas as pm
from pas_egit import SONUC, _lr_sec

KOK = Path(__file__).resolve().parents[1]
KLASOR = KOK / "outputs" / "pas" / "gorunurluk"
ETIKET = {"lojistik": "Lojistik", "hgb": "HGB", "transformer": "Transformer"}
RENK = {"lojistik": "tab:green", "hgb": "tab:orange", "transformer": "tab:blue"}
KOSUL_AD = {"pff_tam": "PFF tam", "pff_kadraj": "PFF kadraj içi", "pff_gorunur": "PFF yalnız VISIBLE",
            "sb_hedefsiz": "SB 360 hedefsiz", "sb_pffhedef": "SB 360 + PFF hedefi"}


def sb_hedefsiz_lojistik() -> dict:
    yol = KLASOR / "oof_sb_hedefsiz_lojistik.npz"
    if not yol.exists():
        d, idx = pm.hazirla(pas.yukle("sb"), "sb")
        kat = {"yukseklik": pm.kategoriler(d, "yukseklik"), "govde": pm.kategoriler(d, "govde")}
        mac = pm.pff_mac(d, "sb")
        pff_mac = pm.pff_mac(pm.hazirla(pas.yukle("pff"), "pff")[0], "pff")
        kat_of = pm.kat_ata(set(pff_mac))
        kat_s = np.array([kat_of[m] for m in mac])
        y = d["etiket"].astype(np.float32)
        X, _ = pm.ozellikler(d, "sb", kat, True)
        p, po = np.zeros(len(y)), np.zeros(len(y))
        for k in range(pm.N_KAT):
            test = kat_s == k
            dog_m = pm.dogrulama_maclari({m for m in set(mac) if kat_of[m] != k}, k, tohum=0)
            dog = np.isin(mac, list(dog_m)) & ~test
            tr = ~test & ~dog
            f, _ = _lr_sec(X[tr], y[tr], X[dog], y[dog])
            T = pm.sicaklik_bul(pm.logit_den(f(X[dog])), y[dog])
            p[test] = f(X[test])
            po[test] = pm.sigmoid(pm.logit_den(p[test]) / T)
        np.savez_compressed(yol, satir=idx, y=y.astype(int), p_lojistik=p, p_lojistik_olcekli=po)
    return dict(np.load(yol))


def guvenilirlik_sekli():
    veri = {}
    for ad in ("pff", "sb_hedefsiz"):
        z = dict(np.load(KOK / "outputs" / "pas" / f"oof_{ad}.npz"))
        if ad == "sb_hedefsiz":
            lr = sb_hedefsiz_lojistik()
            assert (lr["satir"] == z["satir"]).all() and (lr["y"] == z["y"]).all()
            z.update(p_lojistik_olcekli=lr["p_lojistik_olcekli"])
        veri[ad] = z
    fig, ax = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True)
    for c, (ad, baslik) in enumerate((("pff", "PFF (tam 22 oyuncu)"), ("sb_hedefsiz", "StatsBomb 360 (hedefsiz, kısmi görünürlük)"))):
        z = veri[ad]
        ax[0, c].plot([0, 1], [0, 1], "k--", lw=1, label="Mükemmel kalibrasyon")
        for m in ETIKET:
            p = z[f"p_{m}_olcekli"]
            ort, oran, _ = metrikler.guvenilirlik(p, z["y"])
            ax[0, c].plot(ort, oran, "o-", ms=4, color=RENK[m], label=f"{ETIKET[m]} (ECE {metrikler.ece(p, z['y']):.4f})")
            ax[1, c].hist(p, bins=30, range=(0, 1), histtype="step", color=RENK[m], lw=1.5, label=ETIKET[m])
        ax[0, c].set(title=baslik, ylabel="Gözlenen başarı oranı", ylim=(0, 1))
        ax[0, c].legend(loc="upper left", fontsize=8)
        ax[1, c].set(xlabel="Tahmin edilen başarı olasılığı (sıcaklık ölçekli)", ylabel="Pas sayısı", yscale="log")
        ax[0, c].grid(alpha=.3)
    fig.suptitle("Pas isabet modeli güvenilirlik diyagramları (8 kat dışarıda tahminler, tohum 0)")
    fig.tight_layout()
    fig.savefig(SONUC / "pas_guvenilirlik.png", dpi=150)


def gorunurluk_sekli():
    satir = list(csv.DictReader(open(SONUC / "pas_gorunurluk.csv", encoding="utf-8")))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    for n, ad in KOSUL_AD.items():
        z = np.load(KLASOR / f"oof_{n}.npz")
        ort, oran, _ = metrikler.guvenilirlik(z["tr0_olcekli"], z["y"])
        ax[0].plot(ort, oran, "o-", ms=3, label=ad)
    ax[0].set(title="Transformer güvenilirliği (eşleşen paslar, tohum 0, ölçekli)", xlabel="Tahmin edilen olasılık",
              ylabel="Gözlenen başarı oranı", ylim=(0, 1))
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    x = np.arange(len(KOSUL_AD))
    f = lambda tur, model: {r["kosul"]: r for r in satir if r["tur"] == tur and r["model"] == model and r["olcekli"] == "1"}
    ts, hg = f("ort_std", "transformer"), f("oof", "hgb")
    ax[1].bar(x, [float(ts[n]["log_loss"]) for n in KOSUL_AD], yerr=[float(ts[n]["log_loss_std"]) for n in KOSUL_AD],
              capsize=4, color="tab:blue", label="Transformer (3 tohum ort. ± std)")
    ax[1].plot(x, [float(hg[n]["log_loss"]) for n in KOSUL_AD], "D", color="tab:orange", label="HGB")
    ax[1].set(xticks=x, xticklabels=list(KOSUL_AD.values()), ylabel="Log-loss (8 kat dışarıda tahmin)",
              title="Görünürlük koşullarına göre log-loss (aynı 51 870 pas)")
    ax[1].tick_params(axis="x", rotation=20)
    lo = min(float(r["log_loss"]) for r in ts.values())
    ax[1].set_ylim(lo - 0.03, max(float(r["log_loss"]) for r in ts.values()) + 0.02)
    ax[1].legend(fontsize=8)
    ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(SONUC / "pas_gorunurluk.png", dpi=150)


if __name__ == "__main__":
    guvenilirlik_sekli()
    if (SONUC / "pas_gorunurluk.csv").exists():
        gorunurluk_sekli()
