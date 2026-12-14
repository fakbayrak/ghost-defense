"""Pas modeli P2 görünürlük deneyi (plan 2026-12-14-pas-modeli, adım 4): yalnız EŞLEŞEN paslar, tüm koşullarda aynı satırlar
ve aynı 8 kat (`pas_katlar.csv` ile aynı bölme), etiket = PFF etiketi.
Koşullar: pff_tam | pff_kadraj (360 visible_area içi) | pff_gorunur (yalnız VISIBLE) | sb_hedefsiz | sb_pffhedef (SB 360 + PFF hedefi).
Modeller: HGB (deterministik) + Transformer (tohum 0,1,2), ham ve sıcaklık ölçekli. Çıktı: outputs/sonuclar/pas_gorunurluk.csv
(tur = oof | ort_std | fark | yanlilik), OOF'lar outputs/pas/gorunurluk/.
Kullanım: .venv/Scripts/python scripts/pas_gorunurluk.py [--kat 0 1] [--yeniden] [--ozet]"""
import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef import egitim, metrikler
from ghostdef.data import pas
from ghostdef.modeller import pas as pm
from pas_egit import SONUC, _csv, _hgb_sec

KOK = Path(__file__).resolve().parents[1]
KLASOR = KOK / "outputs" / "pas" / "gorunurluk"
KOSULLAR = ["pff_tam", "pff_kadraj", "pff_gorunur", "sb_hedefsiz", "sb_pffhedef"]
TOHUMLAR = (0, 1, 2)
M = {"log_loss": metrikler.log_loss, "brier": metrikler.brier, "roc_auc": metrikler.roc_auc, "ece": metrikler.ece}


def hazirlik():
    p, s = pas.yukle("pff"), pas.yukle("sb")
    kat = {}
    for ad, d in (("pff", p), ("sb", s)):
        h, _ = pm.hazirla(d, ad)
        kat[ad] = {"yukseklik": pm.kategoriler(h, "yukseklik"), "govde": pm.kategoriler(h, "govde")}
    kat_of = pm.kat_ata(set(pm.pff_mac(pm.hazirla(p, "pff")[0], "pff")))
    for r in csv.DictReader(open(SONUC / "pas_katlar.csv", encoding="utf-8")):      # aynı bölme olduğunun kanıtı
        assert r["rol"] != "test" or kat_of[r["pff_mac_id"]] == int(r["kat"])
    i = np.flatnonzero((p["sb_satir"] >= 0) & ~np.isnan(p["hedef_xy"]).any(1))
    onbellek = KLASOR / "poligon.pkl"
    if onbellek.exists():
        pol = pickle.loads(onbellek.read_bytes())
    else:
        pol = pas.sb_poligonlari(s, p["sb_satir"][i])
        KLASOR.mkdir(parents=True, exist_ok=True)
        onbellek.write_bytes(pickle.dumps(pol))
    kayma = pas.pff_sb_kayma(p, s, i)
    kos = pas.gorunurluk_kosullari(p, s, i, pol, kayma)
    print(f"eşleşen+hedefli {len(i)} pas, {len(set(p['mac_id'][i]))} maç; kayma 0 (küçük grup) {(np.abs(kayma).sum(1) == 0).sum()} satır", flush=True)
    return p, s, i, kos, kat, kat_of


def kat_kos(k, i, kos, kat, kat_of, cihaz):
    mac = np.asarray(kos["pff_tam"][0]["mac_id"]).astype(str)
    kat_s = np.array([kat_of[m] for m in mac])
    dog_m = pm.dogrulama_maclari({m for m in set(mac) if kat_of[m] != k}, k, tohum=0)
    test = kat_s == k
    dog = np.isin(mac, list(dog_m)) & ~test
    tr = ~test & ~dog
    y = kos["pff_tam"][0]["etiket"].astype(np.float32)
    sonuc = {}
    for ad, (d, kay, hs) in kos.items():
        t0 = time.time()
        X, _ = pm.ozellikler(d, kay, kat[kay], hs)
        f, b = _hgb_sec(X[tr], y[tr], X[dog], y[dog])
        T = pm.sicaklik_bul(pm.logit_den(f(X[dog])), y[dog])
        ph = f(X[test])
        r = dict(satir=i[test], y=y[test].astype(int), mac=mac[test], hgb=ph, hgb_olcekli=pm.sigmoid(pm.logit_den(ph) / T))
        oy, mk, ps = pm.jetonlar(d, kay, kat[kay], hs)
        girdi = lambda m: (oy[m], mk[m], ps[m])
        for t in TOHUMLAR:
            model = pm.transformer_egit((*girdi(tr), y[tr]), (*girdi(dog), y[dog]), cihaz, t)
            z_dog, z_test = (pm.logit_tahmin(model, girdi(m)).cpu().numpy() for m in (dog, test))
            T = pm.sicaklik_bul(z_dog, y[dog])
            r[f"tr{t}"], r[f"tr{t}_olcekli"] = pm.sigmoid(z_test), pm.sigmoid(z_test / T)
        sonuc[ad] = r
        print(f"kat {k} {ad}: n tr/dog/test {tr.sum()}/{dog.sum()}/{test.sum()} süre {time.time() - t0:.0f} s", flush=True)
    return sonuc


def _seri(ara: dict, ad: str):
    """Kat sonuçlarını birleştirir (pff satırına göre sıralı): {ad_model: dizi}, kat dizisi."""
    ks = sorted(ara)
    c = lambda a: np.concatenate([ara[k][ad][a] for k in ks])
    s = np.argsort(c("satir"))
    cikti = {a: c(a)[s] for a in ara[ks[0]][ad]}
    cikti["kat"] = np.concatenate([np.full(len(ara[k][ad]["y"]), k) for k in ks])[s]
    return cikti


def ozetle(ara: dict, n_boot: int = 1000):
    KLASOR.mkdir(parents=True, exist_ok=True)
    oof = {ad: _seri(ara, ad) for ad in KOSULLAR}
    for ad, z in oof.items():
        np.savez_compressed(KLASOR / f"oof_{ad}.npz", **z)
    ref = oof["pff_tam"]
    for ad in KOSULLAR:
        assert (oof[ad]["satir"] == ref["satir"]).all() and (oof[ad]["y"] == ref["y"]).all()    # aynı satırlar
    satirlar, fark = [], []
    tahmin = lambda z, model, ol, t: z[(f"tr{t}" if model == "transformer" else "hgb") + ("_olcekli" if ol else "")]
    for ad in KOSULLAR:
        z = oof[ad]
        for model in ("hgb", "transformer"):
            for ol in (0, 1):
                tum = {}
                for t in (TOHUMLAR if model == "transformer" else (0,)):
                    p = tahmin(z, model, ol, t)
                    tum[t] = {n: f(p, z["y"]) for n, f in M.items()}
                    h = dict(tur="oof", kosul=ad, model=model, olcekli=ol, tohum=t if model == "transformer" else "det.", n=len(p), **tum[t])
                    if t == 0:
                        for n, f in M.items():
                            h[f"{n}_ga_alt"], h[f"{n}_ga_ust"] = metrikler.mac_bootstrap(p, z["y"], z["mac"], f, n=n_boot)
                    satirlar.append(h)
                if model == "transformer":
                    satirlar.append(dict(tur="ort_std", kosul=ad, model=model, olcekli=ol, tohum="ort_std", n=len(z["y"]),
                                         **{n: np.mean([tum[t][n] for t in TOHUMLAR]) for n in M},
                                         **{f"{n}_std": np.std([tum[t][n] for t in TOHUMLAR], ddof=1) for n in M}))
                if ad == "pff_tam":
                    continue
                # kat × tohum eşleştirilmiş fark (koşul − pff_tam)
                fl, fa = [], []
                for t in (TOHUMLAR if model == "transformer" else (0,)):
                    for k in range(pm.N_KAT):
                        m = z["kat"] == k
                        a, b = tahmin(z, model, ol, t)[m], tahmin(ref, model, ol, t)[m]
                        fl.append(metrikler.log_loss(a, z["y"][m]) - metrikler.log_loss(b, z["y"][m]))
                        fa.append(metrikler.roc_auc(a, z["y"][m]) - metrikler.roc_auc(b, z["y"][m]))
                fl, fa = np.array(fl), np.array(fa)
                fark.append(dict(tur="fark", kosul=ad, model=model, olcekli=ol, n=len(fl), fark_log_loss_ort=fl.mean(),
                                 fark_log_loss_std=fl.std(ddof=1), daha_kotu_sayisi=int((fl > 0).sum()), fark_roc_auc_ort=fa.mean()))
    satirlar += fark + yanlilik()
    alanlar = list(dict.fromkeys(a for r in satirlar for a in r))
    yol = SONUC / "pas_gorunurluk.csv"
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)
    print("yazıldı", yol)


def yanlilik():
    """Mevcut tohum-0 PFF OOF'unda eşleşen vs eşleşmeyen satırlarda metrikler (seçim yanlılığı; yeniden eğitim yok)."""
    p = pas.yukle("pff")
    z = np.load(KOK / "outputs" / "pas" / "oof_pff.npz")
    esl = p["sb_satir"][z["satir"]] >= 0
    vis = p["oyuncu_gorunur"][z["satir"]][np.arange(len(z["satir"])), p["oyuncu_pasor"][z["satir"]].argmax(1)]
    cikti = []
    for ad, m in (("eslesen", esl), ("eslesmeyen", ~esl)):
        for model in ("hgb", "transformer"):
            for ol in (0, 1):
                pr = z[f"p_{model}" + ("_olcekli" if ol else "")][m]
                cikti.append(dict(tur="yanlilik", kosul="pff_tam_oof_" + ad, model=model, olcekli=ol, n=int(m.sum()),
                                  basari_orani=z["y"][m].mean(), pasor_visible=vis[m].mean(), **{n: f(pr, z["y"][m]) for n, f in M.items()}))
    return cikti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kat", type=int, nargs="*", default=list(range(pm.N_KAT)))
    ap.add_argument("--yeniden", action="store_true")
    ap.add_argument("--ozet", action="store_true")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p, s, i, kos, kat, kat_of = hazirlik()
    yol = lambda k: KLASOR / "ara" / f"kat{k}.pkl"
    yol(0).parent.mkdir(parents=True, exist_ok=True)
    if not a.ozet:
        for k in a.kat:
            if yol(k).exists() and not a.yeniden:
                print(f"kat {k}: var, atlandı")
                continue
            t0 = time.time()
            yol(k).write_bytes(pickle.dumps(kat_kos(k, i, kos, kat, kat_of, cihaz)))
            print(f"kat {k} toplam {time.time() - t0:.0f} s", flush=True)
    ara = {k: pickle.loads(yol(k).read_bytes()) for k in range(pm.N_KAT) if yol(k).exists()}
    if len(ara) == pm.N_KAT:
        ozetle(ara)
    else:
        print(f"{len(ara)}/{pm.N_KAT} kat tamam; özet yazılmadı")


if __name__ == "__main__":
    egitim.betik_calistir(main)
