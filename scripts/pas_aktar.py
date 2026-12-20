"""Pas demosu dışa aktarımı (plan 2026-12-16-sunum-tepki-pas-demo, S2): ~38 pas seçkisi + hedef ızgarası ısı haritaları.

Girdi: P3 çıktıları (outputs/pas/hayalet/*.npz + sonuc.npz) ve 8 katlı pas modelleri (outputs/modeller/pas/kat{k}.pt).
Her pas, kendi test katının modeliyle değerlendirilir (model o maçı eğitimde görmedi). Hayalet = TİPİK savunma (ideal değil).
Çıktı: outputs/pas_demo/paslar.json (yalnız yerel demo; git dışı, ham veri dağıtımı değil).
Kullanım: .venv/Scripts/python scripts/pas_aktar.py [--cihaz cpu|cuda]
"""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch

import pas_hayalet as P            # scripts/pas_hayalet.py (aynı klasör)
from ghostdef.data import pas_hayalet as ph
from ghostdef.modeller import pas as pm

KOK = P.KOK
CIKTI = KOK / "outputs" / "pas_demo" / "paslar.json"
NX, NY = 53, 35                      # ısı ızgarası: ~2 m adım, sınırlar dahil
GX, GY = np.linspace(0, 105, NX), np.linspace(0, 68, NY)
KISA, UZUN = 10.0, 35.0              # m
RNG = np.random.default_rng(0)


def sec(sonuc, d, h):
    """Kategori başına rastgele (sabit tohum) seçim; yalnız 11 savunmacısı dolu paslar. Dönüş: [(i, kategori)] (i: h/sonuc satırı)."""
    y, delta = sonuc["y"], sonuc["delta"]
    uz = np.linalg.norm(d["hedef_xy"][h["satir"]] - d["pasor_xy"][h["satir"]], axis=1)
    tam = h["var"].all(1)
    kullanildi, cikti = set(), []

    def al(ad, maske, n, hav=None):
        aday = np.flatnonzero(maske & tam)
        if hav is not None:
            aday = hav(aday)
        aday = [i for i in aday if i not in kullanildi]
        for i in RNG.choice(aday, n, replace=False):
            kullanildi.add(int(i))
            cikti.append((int(i), ad))

    def ust(frac, yon):   # Δ'nın uç %frac'ı (yon +1 büyük, -1 küçük)
        return lambda a: a[(yon * delta[a]) >= np.quantile(yon * delta[tam], 1 - frac)]
    yakin = lambda a: a[np.abs(delta[a]) < 0.005]
    for e, ad_e in ((1, "başarılı"), (0, "başarısız")):
        al(f"gerçek savunma tipikten kolay (Δ büyük +), {ad_e}", y == e, 4 if e else 3, ust(0.02, +1))
        al(f"gerçek savunma tipikten zor (Δ büyük −), {ad_e}", y == e, 4, ust(0.02, -1))
        al(f"gerçek ≈ tipik (Δ ≈ 0), {ad_e}", y == e, 4 if e else 3, yakin)
        al(f"kısa pas, {ad_e}", (y == e) & (uz < KISA), 3)
        al(f"uzun pas, {ad_e}", (y == e) & (uz > UZUN), 3 if e else 4)
    return cikti


def isi_haritalari(d, i_tab, model, T, gercek, var, gor, hay, cihaz):
    """Hedef ızgarası (GX×GY) için başarı olasılığı: gerçek savunma [G], hayalet = K örneğin ortalaması [G].
    Hedef konumu ızgara noktası; `oyuncu_hedef` bayrağı kapatılır (varsayımsal top varış noktası; alıcı yok)."""
    G = NX * NY
    xy = np.stack(np.meshgrid(GX, GY), -1).reshape(-1, 2)       # satır-öncelikli: y, sonra x
    kat = {"yukseklik": pm.kategoriler(d, "yukseklik"), "govde": pm.kategoriler(d, "govde")}

    def f(tablo):
        return pm.sigmoid(pm.logit_tahmin(model, pm.jetonlar(tablo, "pff", kat, False)).cpu().numpy() / T)

    def tablo(n):
        t = {a: np.repeat(v[i_tab:i_tab + 1], n, 0) for a, v in d.items()}
        t["oyuncu_hedef"] = np.zeros_like(t["oyuncu_hedef"])
        t["hedef_xy"] = np.tile(xy, (n // G, 1)) if n > 1 else t["hedef_xy"]
        return t
    t = tablo(G)
    pg = f(ph.savunma_degistir(t, np.repeat(gercek[None], G, 0), np.repeat(var[None], G, 0), np.repeat(gor[None], G, 0)))
    K = len(hay)
    tk = tablo(G * K)
    ph_ = f(ph.savunma_degistir(tk, np.repeat(hay, G, 0), np.repeat(var[None], G * K, 0), np.repeat(gor[None], G * K, 0)))
    return pg, ph_.reshape(K, G).mean(0)


def b64(p):
    return base64.b64encode(np.round(np.asarray(p) * 255).astype(np.uint8).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cihaz", default="cpu")
    cihaz = torch.device(ap.parse_args().cihaz)
    d, idx, mac, kat, kat_of = P.veri()
    h, _ = P.yukle_hayalet(P.cikti_klasoru(""))
    sonuc = dict(np.load(P.cikti_klasoru("") / "sonuc.npz"))
    assert np.array_equal(sonuc["satir"], h["satir"]), "sonuc.npz ile hayalet izleri aynı sırada değil"
    oof = np.load(KOK / "outputs" / "pas" / "oof_pff.npz")
    sira = {int(s): i for i, s in enumerate(oof["satir"])}
    ad = P.takim_adlari()
    secki = sec(sonuc, d, h)
    modeller = {}
    pasar, fark_hedef, fark_oof = [], [], []
    for n, (i, kategori) in enumerate(secki):
        r = int(h["satir"][i])                       # filtrelenmiş pas tablosundaki satır
        m = str(mac[r])
        k = kat_of[m]
        if k not in modeller:
            modeller[k] = P.pas_modeli(k, cihaz)
        model, T = modeller[k]
        pg, ph_ = isi_haritalari(d, r, model, T, h["gercek"][i], h["var"][i], h["gor"][i], h["hay"][i], cihaz)
        # kendi kendini sınama 1: dışa aktarılan p_gerçek, P3'ün sonuc.npz değeriyle aynı yoldan yeniden hesaplanır
        kt = {"yukseklik": kat["yukseklik"], "govde": kat["govde"]}
        tek = {a: v[r:r + 1] for a, v in d.items()}
        yeni = pm.sigmoid(pm.logit_tahmin(model, pm.jetonlar(ph.savunma_degistir(tek, h["gercek"][i:i + 1], h["var"][i:i + 1], h["gor"][i:i + 1]),
                                                              "pff", kt, False)).cpu().numpy() / T)[0]
        assert abs(yeni - sonuc["p_gercek"][i]) < 2e-3, (m, yeni, sonuc["p_gercek"][i])
        # 2: ham anlık görüntü p'si, OOF'taki (eski eğitim) değerle yakın (yeniden eğitim farkı; kat testi)
        fark_oof.append(abs(sonuc["p_snap"][i] - oof["p_transformer_olcekli"][sira[int(idx[r])]]))
        # 3: gerçek hedefte bayrağı kapalı ısı değeri ile p_gerçek (ısı yaklaşımının sapması)
        hx, hy = d["hedef_xy"][r]
        fark_hedef.append(abs(pg[int(np.argmin(np.abs(GY - hy))) * NX + int(np.argmin(np.abs(GX - hx)))] - sonuc["p_gercek"][i]))
        o = d["oyuncu_xy"][r]
        takim = int(d["takim"][r])
        ark = ad[m][takim]
        rak = ad[m][1 - takim]
        pasar.append({
            "id": n, "kategori": kategori, "mac": m, "hucum_takim": ark, "savunan_takim": rak,
            "donem": int(d["period"][r]), "dakika": round(float(d["t"][r]) / 60, 1),
            "basari": int(sonuc["y"][i]), "uzunluk": round(float(np.linalg.norm(d["hedef_xy"][r] - d["pasor_xy"][r])), 1),
            "pasor": [round(float(v), 2) for v in d["pasor_xy"][r]], "hedef": [round(float(v), 2) for v in d["hedef_xy"][r]],
            "hucum": [[round(float(a), 2), round(float(b), 2)] if d["oyuncu_var"][r, j] else None for j, (a, b) in enumerate(o[:11])],
            "pasor_no": int(np.argmax(d["oyuncu_pasor"][r, :11])), "hedef_no": int(np.argmax(d["oyuncu_hedef"][r, :11])) if d["oyuncu_hedef"][r, :11].any() else -1,
            "gercek_sav": [[round(float(a), 2), round(float(b), 2)] for a, b in h["gercek"][i]],
            "hayalet_sav": [[round(float(a), 2), round(float(b), 2)] for a, b in h["hay"][i].mean(0)],
            "p": {"gercek": round(float(sonuc["p_gercek"][i]), 4), "hayalet": round(float(sonuc["p_hay"][i].mean()), 4),
                  "hayalet_det": round(float(sonuc["p_det"][i]), 4), "savunmasiz": round(float(sonuc["p_savunmasiz"][i]), 4)},
            "delta": round(float(sonuc["delta"][i]), 4),
            "isi_gercek": b64(pg), "isi_hayalet": b64(ph_),
        })
        print(f"{n + 1}/{len(secki)} {m} {kategori}: p {pasar[-1]['p']}", flush=True)
    assert max(fark_oof) < 0.05 and np.mean(fark_oof) < 0.01, ("OOF ile p_snap tutarsız", np.mean(fark_oof), max(fark_oof))
    ozet = {r["kosul"]: r for r in csv.DictReader(open(KOK / "outputs" / "sonuclar" / "pas_hayalet.csv", encoding="utf-8"))}
    fark = {r["a"] + "|" + r["eksi_b"]: float(r["dlog_loss"]) for r in csv.DictReader(open(KOK / "outputs" / "sonuclar" / "pas_hayalet_fark.csv", encoding="utf-8"))}
    ll = lambda k: float(ozet[k]["log_loss"])
    cikti = {
        "izgara": {"nx": NX, "ny": NY, "x": [0, 105], "y": [0, 68]},
        "ozet": {"n": int(ozet["gercek_islenmis"]["n"]), "log_loss": {"gercek": ll("gercek_islenmis"), "hayalet": ll("hayalet_ort"),
                 "hayalet_det": ll("hayalet_det"), "savunmasiz": ll("savunmasiz")},
                 "kapanan_bosluk": 1 - fark["hayalet_ort|gercek_islenmis"] / fark["savunmasiz|gercek_islenmis"]},
        "paslar": pasar,
    }
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(json.dumps(cikti, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"yazıldı {CIKTI} ({CIKTI.stat().st_size / 1e6:.2f} MB), {len(pasar)} pas")
    print(f"sınama: p_gerçek yeniden hesap tamam; |p_snap − OOF| ort {np.mean(fark_oof):.4f} maks {max(fark_oof):.4f}; "
          f"ızgara en yakın hedefte |ısı − p_gerçek| ort {np.mean(fark_hedef):.3f} maks {max(fark_hedef):.3f}")


if __name__ == "__main__":
    main()
