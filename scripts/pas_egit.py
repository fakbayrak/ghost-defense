"""Pas isabet modeli zinciri: naif → lojistik → HistGradientBoosting → Transformer (+ sıcaklık ölçekleme), 8 maç-bazlı kat.

Kaynaklar: `pff` (tam 22 oyuncu), `sb` (360, kısmi), `sb_hedefsiz` (SB'de hedefe bağlı girdiler çıkarılmış ablasyon; yalnız
hgb + transformer). Seçim (hiperparametre, erken durdurma, T) yalnız eğitim maçlarından ayrılan 8 doğrulama maçıyla; test
maçlarına seçimde bakılmaz. Kat başına ara sonuç `outputs/pas/ara/kat{k}.pkl`; 8 kat da varsa CSV + OOF yazılır.

Kullanım: .venv/Scripts/python scripts/pas_egit.py [--kat 0] [--yeniden] [--ozet] [--tohum 1]
"""
import argparse
import csv
import itertools
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ghostdef import egitim, metrikler
from ghostdef.data import pas
from ghostdef.modeller import pas as pm

KOK = Path(__file__).resolve().parents[1]
SONUC = KOK / "outputs" / "sonuclar"
ARA = KOK / "outputs" / "pas" / "ara"
KAYNAKLAR = {"pff": ("pff", False), "sb": ("sb", False), "sb_hedefsiz": ("sb", True)}
MODELLER = {"pff": ["naif", "lojistik", "hgb", "transformer"], "sb": ["naif", "lojistik", "hgb", "transformer"],
            "sb_hedefsiz": ["naif", "hgb", "transformer"]}
TOHUM = 0


def _lr_sec(Xtr, ytr, Xdog, ydog):
    sc = StandardScaler().fit(Xtr)
    en = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
        ll = metrikler.log_loss(m.predict_proba(sc.transform(Xdog))[:, 1], ydog)
        if en is None or ll < en[0]:
            en = (ll, C, m)
    return lambda X: en[2].predict_proba(sc.transform(X))[:, 1], {"C": en[1]}


def _hgb_sec(Xtr, ytr, Xdog, ydog):
    en = None
    for lr, yaprak in itertools.product((0.05, 0.1), (15, 31)):
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=yaprak, max_iter=400, early_stopping=False,
                                           random_state=TOHUM).fit(Xtr, ytr)
        ll = [metrikler.log_loss(p[:, 1], ydog) for p in m.staged_predict_proba(Xdog)]
        i = int(np.argmin(ll))
        if en is None or ll[i] < en[0]:
            en = (ll[i], m, i, {"lr": lr, "yaprak": yaprak, "iter": i + 1})

    def tahmin(X):
        return next(itertools.islice(en[1].staged_predict_proba(X), en[2], None))[:, 1]
    return tahmin, en[3]


def ara_yol(k: int, tohum: int = 0) -> Path:
    return ARA / (f"t{tohum}" if tohum else "") / f"kat{k}.pkl"


def oof_yol(ad: str, tohum: int = 0) -> Path:
    return KOK / "outputs" / "pas" / (f"t{tohum}" if tohum else "") / f"oof_{ad}.npz"


def kat_kos(k: int, kat_of: dict, cihaz, veriler: dict, tohum: int = 0) -> dict:
    """tohum = yalnız model tohumu (Transformer); bölme TOHUM'da sabit. tohum != 0: yalnız Transformer (naif/lojistik/HGB
    deterministik: HGB'de alt örnekleme/erken durdurma yok, random_state etkisiz)."""
    sonuc = {}
    for ad, (kay, hs) in KAYNAKLAR.items():
        t0 = time.time()
        d, idx, mac = veriler[kay]
        kat_s = np.array([kat_of[m] for m in mac])
        egitim_maclari = {m for m in set(mac) if kat_of[m] != k}
        dog_m = pm.dogrulama_maclari(egitim_maclari, k, tohum=TOHUM)
        test = kat_s == k
        dog = np.isin(mac, list(dog_m)) & ~test
        tr = ~test & ~dog
        y = d["etiket"].astype(np.float32)
        X, _ = pm.ozellikler(d, kay, veriler[kay + "_kat"], hs)
        p, p_ol, bilgi = {}, {}, {}
        if not tohum:
            p["naif"] = np.full(test.sum(), y[tr].mean())
        for model, sec in (("lojistik", _lr_sec), ("hgb", _hgb_sec)):
            if tohum or model not in MODELLER[ad]:
                continue
            f, b = sec(X[tr], y[tr], X[dog], y[dog])
            T = pm.sicaklik_bul(pm.logit_den(f(X[dog])), y[dog])
            p[model], bilgi[model] = f(X[test]), {**b, "T": T}
            p_ol[model] = pm.sigmoid(pm.logit_den(p[model]) / T)
        oy, mk, ps = pm.jetonlar(d, kay, veriler[kay + "_kat"], hs)
        girdi = lambda m: (oy[m], mk[m], ps[m])
        model = pm.transformer_egit((*girdi(tr), y[tr]), (*girdi(dog), y[dog]), cihaz, tohum,
                                    log=lambda s: print(s, flush=True))
        z_dog = pm.logit_tahmin(model, girdi(dog)).cpu().numpy()
        z_test = pm.logit_tahmin(model, girdi(test)).cpu().numpy()
        T = pm.sicaklik_bul(z_dog, y[dog])
        p["transformer"], p_ol["transformer"], bilgi["transformer"] = pm.sigmoid(z_test), pm.sigmoid(z_test / T), {"T": T}
        sonuc[ad] = dict(satir=idx[test], y=y[test].astype(int), mac=mac[test], p=p, p_olcekli=p_ol, bilgi=bilgi,
                         n=(int(tr.sum()), int(dog.sum()), int(test.sum())))
        print(f"kat {k} {ad}: n tr/dog/test {sonuc[ad]['n']} süre {time.time() - t0:.0f} s  {bilgi}", flush=True)
    return sonuc


def _satirlar(kat_sonuc: dict):
    """(kaynak, model, olcekli, kat, n, metrikler) satırları."""
    for k, per in sorted(kat_sonuc.items()):
        for ad, r in per.items():
            for olcekli, pd_ in ((0, r["p"]), (1, r["p_olcekli"])):
                for m, p in pd_.items():
                    yield ad, m, olcekli, k, r["y"], p, r["mac"]


def ozetle(kat_sonuc: dict, n_boot: int = 1000):
    """pas_kat.csv, pas_ozet.csv, outputs/pas/oof_*.npz."""
    kat_satir = []
    for ad, m, ol, k, y, p, _ in _satirlar(kat_sonuc):
        kat_satir.append(dict(kaynak=ad, model=m, olcekli=ol, kat=k, n=len(y), **metrikler.pas_hepsi(p, y)))
    _csv(SONUC / "pas_kat.csv", kat_satir)
    naif_ll = {(r["kaynak"], r["kat"]): r["log_loss"] for r in kat_satir if r["model"] == "naif"}
    ozet = []
    for ad in KAYNAKLAR:
        oof = {}
        for k in sorted(kat_sonuc):
            r = kat_sonuc[k][ad]
            for m, p in r["p"].items():
                oof.setdefault((m, 0), []).append(p)
            for m, p in r["p_olcekli"].items():
                oof.setdefault((m, 1), []).append(p)
        y = np.concatenate([kat_sonuc[k][ad]["y"] for k in sorted(kat_sonuc)])
        mac = np.concatenate([kat_sonuc[k][ad]["mac"] for k in sorted(kat_sonuc)])
        satir = np.concatenate([kat_sonuc[k][ad]["satir"] for k in sorted(kat_sonuc)])
        kat = np.concatenate([np.full(len(kat_sonuc[k][ad]["y"]), k) for k in sorted(kat_sonuc)])
        s = np.argsort(satir)
        (KOK / "outputs" / "pas").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(oof_yol(ad), satir=satir[s], kat=kat[s], y=y[s], mac=mac[s],
                            **{f"p_{m}" + ("_olcekli" if ol else ""): np.concatenate(v)[s] for (m, ol), v in oof.items()})
        for (m, ol), v in oof.items():
            p = np.concatenate(v)
            satir_k = [r for r in kat_satir if r["kaynak"] == ad and r["model"] == m and r["olcekli"] == ol]
            satir_k = sorted(satir_k, key=lambda r: r["kat"])
            h = dict(kaynak=ad, model=m, olcekli=ol, n=len(y))
            for ad_m, f in (("log_loss", metrikler.log_loss), ("brier", metrikler.brier), ("roc_auc", metrikler.roc_auc),
                            ("ece", metrikler.ece)):
                a, u = metrikler.mac_bootstrap(p, y, mac, f, n=n_boot)
                h.update({ad_m: f(p, y), f"{ad_m}_ga_alt": a, f"{ad_m}_ga_ust": u,
                          f"{ad_m}_kat_ort": np.mean([r[ad_m] for r in satir_k]), f"{ad_m}_kat_std": np.std([r[ad_m] for r in satir_k])})
            h["naife_gore_kazanc_kat"] = sum(r["log_loss"] < naif_ll[(ad, r["kat"])] for r in satir_k)
            h["kat_sayisi"] = len(satir_k)
            ozet.append(h)
    _csv(SONUC / "pas_ozet.csv", ozet)


def oof_yaz(kat_sonuc: dict, tohum: int):
    """Tohum != 0: yalnız Transformer OOF'u (outputs/pas/t{tohum}/oof_*.npz); CSV'lere dokunmaz."""
    for ad in KAYNAKLAR:
        ks = sorted(kat_sonuc)
        c = lambda f: np.concatenate([f(kat_sonuc[k][ad]) for k in ks])
        satir = c(lambda r: r["satir"])
        s = np.argsort(satir)
        yol = oof_yol(ad, tohum)
        yol.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(yol, satir=satir[s], kat=np.concatenate([np.full(len(kat_sonuc[k][ad]["y"]), k) for k in ks])[s],
                            y=c(lambda r: r["y"])[s], mac=c(lambda r: r["mac"])[s],
                            p_transformer=c(lambda r: r["p"]["transformer"])[s],
                            p_transformer_olcekli=c(lambda r: r["p_olcekli"]["transformer"])[s])


def _csv(yol, satirlar):
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kat", type=int, nargs="*", default=list(range(pm.N_KAT)))
    ap.add_argument("--yeniden", action="store_true")
    ap.add_argument("--ozet", action="store_true", help="eğitmeden yalnız ara sonuçlardan CSV yaz")
    ap.add_argument("--tohum", type=int, default=0, help="model tohumu (0 = mevcut sonuçlar); bölme sabit")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    veriler = {}
    for kay in ("pff", "sb"):
        d, idx = pm.hazirla(pas.yukle(kay), kay)
        veriler[kay] = (d, idx, pm.pff_mac(d, kay))
        veriler[kay + "_kat"] = {"yukseklik": pm.kategoriler(d, "yukseklik"), "govde": pm.kategoriler(d, "govde")}
        print(f"{kay}: {len(idx)} satır (çıkarılan {len(pas.yukle(kay)['etiket']) - len(idx)}), {len(set(veriler[kay][2]))} maç", flush=True)
    kat_of = pm.kat_ata(set(veriler["pff"][2]))
    assert set(veriler["sb"][2]) <= set(kat_of), "SB maçı PFF katlarında yok"
    satirlar = []
    for k in range(pm.N_KAT):                 # kat k'nın turunda her maçın rolü
        dm = pm.dogrulama_maclari({x for x, kk in kat_of.items() if kk != k}, k, tohum=TOHUM)
        for m in sorted(kat_of):
            satirlar.append(dict(pff_mac_id=m, kat=k, rol="test" if kat_of[m] == k else "dogrulama" if m in dm else "egitim"))
    if not a.tohum:
        _csv(SONUC / "pas_katlar.csv", satirlar)
    ara_yol(0, a.tohum).parent.mkdir(parents=True, exist_ok=True)
    if not a.ozet:
        for k in a.kat:
            yol = ara_yol(k, a.tohum)
            if yol.exists() and not a.yeniden:
                print(f"kat {k}: ara sonuç var, atlandı")
                continue
            t0 = time.time()
            yol.write_bytes(pickle.dumps(kat_kos(k, kat_of, cihaz, veriler, a.tohum)))
            print(f"kat {k} toplam {time.time() - t0:.0f} s", flush=True)
    kayitli = {k: pickle.loads(ara_yol(k, a.tohum).read_bytes()) for k in range(pm.N_KAT) if ara_yol(k, a.tohum).exists()}
    if len(kayitli) == pm.N_KAT:
        t0 = time.time()
        oof_yaz(kayitli, a.tohum) if a.tohum else ozetle(kayitli)
        print(f"özet yazıldı ({time.time() - t0:.0f} s)")
    else:
        print(f"{len(kayitli)}/{pm.N_KAT} kat tamam; özet yazılmadı")


if __name__ == "__main__":
    egitim.betik_calistir(main)
