"""Tepki veren hücum (Kademe 1) değerlendirmesi: E1-W1, E2, E3, E4 (plan docs/plans/2026-12-10-tepki-veren-hucum.md).

Yerel 7 kat, IDSSE bir-maçı-dışarıda-bırak, katın test maçı (pencere adımı 10 kare), K = 20, DDIM S = 5, kurulum A.
Modeller (outputs/modeller/ayar/): difüzyon `r1_df`, deterministik ortak Transformer `r1_tr_s16`, E1 referansı `r1_ref` (d3_v ayarı).
Ölçütlerin eşikleri planda sonuçlardan önce sabitlendi; burada değiştirilmez. Yorum gerektiren noktalar `HUKUM_NOTLARI`'nda.

Kullanım:
    .venv/Scripts/python scripts/tepki_degerlendir.py --kat J03WMX       # tek kat (duman testi), tepki_kat.csv'ye ekler
    .venv/Scripts/python scripts/tepki_degerlendir.py --devam            # eksik katları koş + özet
    .venv/Scripts/python scripts/tepki_degerlendir.py --ozet             # yalnız CSV'den tablolar, hükümler, şekil
Kademe 1b (plan docs/plans/2026-12-12-kademe1b-iyilestirme.md): eğitimsiz çıkarım düzeltmesi (saha izdüşümü, DDIM adımı S):
    .venv/Scripts/python scripts/tepki_degerlendir.py --dogrulama            # aday seçimi, YALNIZ doğrulama maçları → tepki1b_dogrulama.csv
    .venv/Scripts/python scripts/tepki_degerlendir.py --izdusum --S 5 --onek tepki1b   # seçilen yapılandırmayla test (bir kez), tepki1b_*
Çıktılar (outputs/sonuclar/): tepki_kat.csv (kat × model ham ölçütler), tepki_E1..E4.csv (kat satırları + ORT),
tepki_hukum.csv, tepki_ozet.png; E4 pencere düzeyi Δ'lar outputs/tepki/E4_<kat>.npz.
"""
from ghostdef.grafik import tr_kaydet
import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ghostdef import gercekcilik as gc
from ghostdef import metrikler
from ghostdef.baseline.basit import SabitHiz, TopaGoreRolOrtalamasi
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.ortak_format import N_TAKIM, SAHA_X, SAHA_Y, TOP
from ghostdef.data.pencere import VERI_KOK, PencereVeriSeti
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, cihaza, ortak_uret, tahmin_et, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer

KOK = Path(__file__).resolve().parents[1] / "outputs"
SON = 20                    # ölçüm son 3 s (kare 20–49), tüm ölçütlerde
DF, TR, REF = "Difüzyon", "Transformer", "Referans (d3_v)"
GERCEK, ROL, SABIT = "Gerçek", "Topa göre rol ort. (hücum)", "Sabit hız (hücum)"
MODELLER = {DF: (HayaletDifuzyon, "ayar/r1_df/t0/A/{kat}.pt"), TR: (HayaletTransformer, "ayar/r1_tr_s16/t0/A/{kat}.pt"),
            REF: (HayaletDifuzyon, "ayar/r1_ref/t0/A/{kat}.pt")}
KAYDIRMA_M, ESIK_X = 8.0, SAHA_X / 2   # E4: yana kaydırma, "top rakip yarısında"
ONEK = "tepki"             # çıktı öneki (Kademe 1b: tepki1b); `main` --onek ile değiştirir
AYAR = {"izdusum": False, "S": None}   # difüzyon/Transformer'a uygulanan çıkarım düzeltmesi (REF'e asla uygulanmaz)
HUKUM_NOTLARI = [
    "E1 W1: hüküm 7 kat ortalamasıyla (r1_df W1 ≤ r1_ref W1 + 0,25 m, genişlik ve derinlik ayrı); ortADE kısmı r1_E1.csv (yerel).",
    "E2: hücum ortADE son 3 s'de, yalnız top dışı hücum maskesi; 'savunmayı kullanma' farkı = (savunma+hücum) − (yalnız hücum); "
    "rol ortalaması karşılaştırması 'yalnız top dışı hücum' ortADE'siyle (savunma verili), 'savunma+hücum' sayısı ayrıca raporlanır.",
    "E3: 7 kat ortalamasıyla hüküm (ivme aşımı ≤ %20; çarpışma ≤ 1,5 × gerçek; saha dışı ≤ %0,5); eşik = tüm IDSSE gerçek hücum p99,9. "
    "Çarpışma: en az biri üretilen hücumcu olan çiftler (diğeri tüm oyuncular), son 3 s; gerçek oran aynı çift kümesinde gerçek konumlarla.",
    "E4: pencere = tüm karelerde top x > 52,5 m; son hat = savunmacı yuvaları 1–10 (kaleci hariç) içinde son karede x'i en büyük 4 (geçerli); "
    "yön = savunmacının y'si − top y'si işareti (son kare, 0 → +); test = topa en yakın, kontrol = topa en uzak son hat savunmacısı; "
    "kaydırma tüm karelerde sabit 8 m, sahadan çıkan pencereler (test veya kontrol) atılır; boşluk noktası = kaydırılan savunmacının "
    "gerçek son-kare konumu. Hüküm: tüm pencerelerin Δ medyanı ≤ −0,5 m ve kat başına Δ medyanı < 0 ≥5/7 ve Δ_test < Δ_kontrol ≥5/7 (kat medyanları).",
]


# ---------------------------------------------------------------- E3 yardımcıları
def esik_hucum() -> tuple:
    """Gerçek hücumun (tüm IDSSE, 7 maç, tüm segment kareleri) %99,9 hız/ivme eşikleri (m/s, m/s²)."""
    hizlar, ivmeler = [], []
    for m in MACLAR:
        d = np.load(VERI_KOK / "idsse" / f"{m}.npz")
        assert float(d["hz"]) == 10, d["hz"]
        pos, mask, seg = torch.from_numpy(d["pos"][:, :N_TAKIM]), torch.from_numpy(d["mask"][:, :N_TAKIM]), d["segment_id"]
        for s in np.unique(seg):
            i = np.flatnonzero(seg == s)
            hizlar.append(gc.hiz(pos[i][None], mask[i][None]).numpy())
            ivmeler.append(gc.ivme(pos[i][None], mask[i][None]).numpy())
    return gc.esik(np.concatenate(hizlar), np.concatenate(ivmeler))


def carpisma_uretilen(t, valid, uret) -> float:
    """Çift (i<j; ikisi de geçerli; en az biri üretilen) CARPISMA_M'den yakın oranı. t [B,K,T,22,2], valid [B,T,22], uret [B,22]."""
    n = t.shape[3]
    ust = torch.triu(torch.ones(n, n, dtype=torch.bool, device=t.device), 1)
    u = uret[:, None, :]
    cift = valid[..., :, None] & valid[..., None, :] & (u[..., :, None] | u[..., None, :]) & ust   # [B,T,N,N]
    yakin = sum(((torch.cdist(t[:, k], t[:, k]) < gc.CARPISMA_M) & cift).sum() for k in range(t.shape[1]))
    return float(yakin / (cift.sum() * t.shape[1]).clamp_min(1))


def e3_olc(t, y, uret, esik, gercek) -> dict:
    """t [B,K,L,22,2] (verilenler gerçek konumda), uret [B,22]; üretilen hücumcular için son 3 s ölçütleri."""
    ts = y["top_sahibi"]
    mk = (y["mask"][..., :N_TAKIM] & ~ts[:, None])[:, SON:]
    th = t[:, :, SON:, :N_TAKIM]
    dg = gc.dagilimlar(th, mk)
    o = {"hiz_asim": float((dg["hiz"] > esik[0]).float().mean()), "ivme_asim": float((dg["ivme"] > esik[1]).float().mean()),
         "carpisma": carpisma_uretilen(t[:, :, SON:], y["mask"][:, SON:, :TOP], uret),
         "saha_disi": gc.saha_disi_orani(th, mk)}
    if gercek is not None:
        o |= {f"{a}_W1": gc.w1(dg[a], gercek[a]) for a in ("genislik", "derinlik")}
    return o


# ---------------------------------------------------------------- E4 yardımcıları
def bosluk_kaydir(y, kaydirma: float = KAYDIRMA_M) -> dict:
    """E4 için pencere seçimi + kaydırılmış savunma yörüngeleri. Dönüş: sec [B] bool (kullanılan pencereler), hedef_test /
    hedef_kontrol [B,L,11,2] (kaydırılmış savunma), nokta_test / nokta_kontrol [B,2] (boşluk noktası), ve atlama sayıları."""
    hedef, mask = y["hedef"], y["mask"][..., N_TAKIM:TOP]
    top = y["top"][:, -1, :2]
    rakip = (y["top"][..., 0] > ESIK_X).all(1)
    son = hedef[:, -1]                                                       # [B,11,2]
    aday = mask[:, -1].clone()
    aday[:, 0] = False                                                       # kaleci son hatta sayılmaz
    x = torch.where(aday, son[..., 0], torch.full_like(son[..., 0], -1e9))
    hat = torch.zeros_like(aday).scatter_(1, x.topk(4, dim=1).indices, True) & aday   # en geride 4 (geçerli)
    yeterli = hat.sum(1) == 4
    d = torch.linalg.norm(son - top[:, None], dim=-1)
    yakin = torch.where(hat, d, torch.full_like(d, float("inf"))).argmin(1)
    uzak = torch.where(hat, d, torch.full_like(d, -1.0)).argmax(1)
    b = torch.arange(len(hedef), device=hedef.device)

    def kaydir(i):
        yon = torch.where(son[b, i, 1] >= top[:, 1], 1.0, -1.0)
        h = hedef.clone()
        h[b, :, i, 1] += kaydirma * yon[:, None]
        return h, son[b, i], ((h[b, :, i, 1] >= 0) & (h[b, :, i, 1] <= SAHA_Y)).all(1)

    h_t, n_t, ic_t = kaydir(yakin)
    h_k, n_k, ic_k = kaydir(uzak)
    sec = rakip & yeterli & ic_t & ic_k
    return dict(sec=sec, hedef_test=h_t, hedef_kontrol=h_k, nokta_test=n_t, nokta_kontrol=n_k,
                n_rakip=int(rakip.sum()), n_yetersiz_hat=int((rakip & ~yeterli).sum()),
                n_saha_disi=int((rakip & yeterli & ~(ic_t & ic_k)).sum()))


def en_yakin_uretilen(t, y, nokta) -> torch.Tensor:
    """Son karede üretilen (top dışı, geçerli) hücumcuların boşluk noktasına en yakını; K örneğin ortalaması → [B]."""
    gecerli = (y["mask"][:, -1, :N_TAKIM] & ~y["top_sahibi"])[:, None]               # [B,1,11]
    d = torch.linalg.norm(t[:, :, -1, :N_TAKIM] - nokta[:, None, None], dim=-1)      # [B,K,11]
    return torch.where(gecerli, d, torch.full_like(d, float("inf"))).amin(2).mean(1)


@torch.no_grad()
def e4_delta(model, y, b: dict) -> tuple:
    """(Δ_test [n], Δ_kontrol [n]): kaydırmalı − kaydırmasız en yakın üretilen hücumcu uzaklığı; aynı gürültü tohumu."""
    ys = {k: v[b["sec"]] for k, v in y.items()}
    ys["uret"] = torch.cat([~ys["top_sahibi"], torch.zeros_like(ys["top_sahibi"])], 1)

    def uret(hedef):
        torch.manual_seed(0)
        return tahmin_et(model, {**ys, "hedef": hedef}).float()
    s = b["sec"]
    d0 = uret(ys["hedef"])
    dt = en_yakin_uretilen(uret(b["hedef_test"][s]), ys, b["nokta_test"][s]) - en_yakin_uretilen(d0, ys, b["nokta_test"][s])
    dk = en_yakin_uretilen(uret(b["hedef_kontrol"][s]), ys, b["nokta_kontrol"][s]) - en_yakin_uretilen(d0, ys, b["nokta_kontrol"][s])
    ok = torch.isfinite(dt) & torch.isfinite(dk)
    return dt[ok].cpu().numpy(), dk[ok].cpu().numpy()


# ---------------------------------------------------------------- kat değerlendirmesi
def yukle_model(ad, km, cihaz):
    sinif, yol = MODELLER[ad]
    model, k = yukle(KOK / "modeller" / yol.format(kat=km), sinif, cihaz)
    if ad != REF:
        model.saha_izdusum = AYAR["izdusum"]
        if AYAR["S"] and ad == DF:
            model.S = AYAR["S"]
    return model.eval(), Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"])), k


def uret_tahmin(model, y, uret):
    torch.manual_seed(0)
    return tahmin_et(model, {**y, "uret": uret}).float()


def kat_satirlari(kat, cihaz, esik) -> list:
    km = kat["test"][0]
    t0 = time.time()
    modeller, sab = {}, None
    for ad in MODELLER:
        modeller[ad], s, k = yukle_model(ad, km, cihaz)
        assert km in k["kat"]["test"], (ad, km)
        if sab is not None:   # üç model aynı kat → aynı şablon (aynı eğitim maçları)
            assert np.allclose(sab.savunma, s.savunma) and np.allclose(sab.hucum, s.hucum), ad
        sab = s
    ds = PencereVeriSeti(kat["test"], kurulum="A", adim=10, sablon=sab)
    y = cihaza(ds.yigin(), cihaz)
    ts = y["top_sahibi"]
    B = len(ts)
    mk = y["mask"][..., :N_TAKIM] & ~ts[:, None]                              # üretilen hücum (geçerli) [B,L,11]
    hucum, gerc_sav = y["hucum"], y["hedef"]
    sav_mask = y["mask"][..., N_TAKIM:TOP]
    satirlar = {ad: {"kat": km, "model": ad, "pencere": B} for ad in (*MODELLER, GERCEK, ROL, SABIT)}

    # E1-W1 (yalnız savunma maskesi; ortADE kontrol amaçlı)
    gercek_sav = gc.dagilimlar(gerc_sav[:, SON:], sav_mask[:, SON:])
    for ad in (DF, REF):
        torch.manual_seed(0)
        t = tahmin_et(modeller[ad], y).float()   # uret yok → yalnız savunma [B,K,L,11,2]
        t, m = t[:, :, SON:], sav_mask[:, SON:]
        dg = gc.dagilimlar(t, m)
        satirlar[ad] |= {"e1_ortADE": float(metrikler.ort_ade(t, gerc_sav[:, SON:], m)),
                         "e1_genislik_W1": gc.w1(dg["genislik"], gercek_sav["genislik"]),
                         "e1_derinlik_W1": gc.w1(dg["derinlik"], gercek_sav["derinlik"])}
        del t

    # E2 + E3: yalnız hücum maskesi (savunma verili) ve savunma + hücum maskesi
    u_h = torch.cat([~ts, torch.zeros_like(ts)], 1)
    u_b = ortak_uret(y)
    gercek_h = gc.dagilimlar(hucum[:, SON:], mk[:, SON:])
    tum22 = torch.cat([hucum, gerc_sav], 2)
    for ad in (DF, TR):
        for ad_m, u in (("e2_yalniz_hucum", u_h), ("e2_savunma_hucum", u_b)):
            p = uret_tahmin(modeller[ad], y, u)
            satirlar[ad][f"{ad_m}_ortADE"] = float(metrikler.ort_ade(p[:, :, SON:, :N_TAKIM], hucum[:, SON:], mk[:, SON:]))
        satirlar[ad] |= {f"e3_{a}": v for a, v in e3_olc(p, y, u_b, esik, gercek_h).items()}   # p = savunma + hücum maskesi
    satirlar[GERCEK] |= {f"e3_{a}": v for a, v in e3_olc(tum22[:, None], y, u_b, esik, None).items()}
    egitim = PencereVeriSeti(kat["egitim"], sablon=sab)
    egitim.pos[:, N_TAKIM:TOP], egitim.mask[:, N_TAKIM:TOP] = egitim.pos[:, :N_TAKIM].copy(), egitim.mask[:, :N_TAKIM].copy()
    rol = TopaGoreRolOrtalamasi().fit(egitim).tahmin({"top": y["top"].cpu()}).to(cihaz)   # savunma yuvaları hücumla değiştirildi
    sh = SabitHiz().tahmin({"savunma_gecmis": hucum[:, :ds.gecmis], "top": y["top"]})
    for ad, p in ((ROL, rol), (SABIT, sh)):
        satirlar[ad]["e2_yalniz_hucum_ortADE"] = float(metrikler.ort_ade(p[:, :, SON:], hucum[:, SON:], mk[:, SON:]))

    # E4
    b = bosluk_kaydir(y)
    n = int(b["sec"].sum())
    print(f"{km}: E4 pencere {n}/{B} (top rakip yarısı {b['n_rakip']}, son hat <4 geçerli {b['n_yetersiz_hat']}, "
          f"kaydırma sahadan çıkıyor {b['n_saha_disi']})", flush=True)
    npz = {}
    for ad in (DF, TR):
        dt, dk = e4_delta(modeller[ad], y, b)
        npz[f"{ad}_test"], npz[f"{ad}_kontrol"] = dt, dk
        satirlar[ad] |= {"e4_n": len(dt), "e4_dT_med": float(np.median(dt)), "e4_dK_med": float(np.median(dk)),
                         "e4_dT_ort": float(dt.mean()), "e4_dK_ort": float(dk.mean()), "e4_atlanan_hat": b["n_yetersiz_hat"],
                         "e4_atlanan_saha": b["n_saha_disi"], "e4_rakip": b["n_rakip"]}
    (KOK / "tepki").mkdir(exist_ok=True)
    np.savez(e4_yol(km), **npz)
    print(f"{km}: tamam ({time.time() - t0:.0f} s)", flush=True)
    return list(satirlar.values())


# ---------------------------------------------------------------- Kademe 1b: doğrulama ile aday seçimi
# Plan: önce izdüşüm + S 5; ivme kuralı tutmazsa S 10, sonra S 20. Seçim kuralı sonuçlardan önce sabit (7 kat ort., doğrulama maçları).
ADAYLAR = [("izdusum_S5", True, 5), ("izdusum_S10", True, 10), ("izdusum_S20", True, 20)]
KURAL = {"ivme_asim": 0.18, "saha_disi": 0.004, "ortADE_fark": 0.05}


def dogrulama_kat(ad, kat, cihaz, esik) -> dict:
    """Katın KENDİ doğrulama maçında: yalnız-savunma ölçütleri (E1 karşılığı) ve difüzyon için E3 (üretilen hücum)."""
    km = kat["test"][0]
    model, sab, k = yukle_model(ad, km, cihaz)
    assert km in k["kat"]["test"] and kat["dogrulama"][0] not in kat["test"] + kat["egitim"]
    y = cihaza(PencereVeriSeti(kat["dogrulama"], kurulum="A", adim=10, sablon=sab).yigin(), cihaz)
    sav_mask = y["mask"][..., N_TAKIM:TOP]
    gercek_sav = gc.dagilimlar(y["hedef"][:, SON:], sav_mask[:, SON:])
    torch.manual_seed(0)
    t = tahmin_et(model, y).float()[:, :, SON:]
    dg = gc.dagilimlar(t, sav_mask[:, SON:])
    o = {"kat": km, "pencere": len(y["top"]), "e1_ortADE": float(metrikler.ort_ade(t, y["hedef"][:, SON:], sav_mask[:, SON:])),
         "e1_genislik_W1": gc.w1(dg["genislik"], gercek_sav["genislik"]), "e1_derinlik_W1": gc.w1(dg["derinlik"], gercek_sav["derinlik"])}
    del t
    if ad == DF:
        mk = y["mask"][..., :N_TAKIM] & ~y["top_sahibi"][:, None]
        gercek_h = gc.dagilimlar(y["hucum"][:, SON:], mk[:, SON:])
        u = ortak_uret(y)
        o |= {f"e3_{a}": v for a, v in e3_olc(uret_tahmin(model, y, u), y, u, esik, gercek_h).items()}
    return o


def dogrulama(cihaz, esik):
    """Adayları sırayla 7 katın doğrulama maçlarında ölç; kuralı sağlayan ilk (en küçük S) seçilir, yoksa durur."""
    global AYAR
    katlar = mac_disari_katlar(MACLAR)
    satirlar, secilen = [], None

    def olc(ad_aday, ad, izdusum, S):
        global AYAR
        AYAR = {"izdusum": izdusum, "S": S}
        t0 = time.time()
        rs = [{"aday": ad_aday, **dogrulama_kat(ad, kat, cihaz, esik)} for kat in katlar]
        ort = {"aday": ad_aday, "kat": "ORT", **{a: float(np.mean([r[a] for r in rs])) for a in rs[0] if a not in ("aday", "kat")}}
        print(f"{ad_aday}: {time.time() - t0:.0f} s | " + " ".join(f"{a}={v:.4f}" for a, v in ort.items() if a not in ("aday", "kat", "pencere")), flush=True)
        satirlar.extend(rs + [ort])
        return rs, ort

    _, ref = olc("referans_r1_ref", REF, False, None)
    taban_rs, taban = olc("taban_r1_df_izdusumsuz_S5", DF, False, 5)
    for ad_aday, izd, S in ADAYLAR:
        rs, ort = olc(ad_aday, DF, izd, S)
        for r, b in zip(rs, taban_rs):
            r["ortADE_fark"] = r["e1_ortADE"] - b["e1_ortADE"]
        ort["ortADE_fark"] = ort["e1_ortADE"] - taban["e1_ortADE"]
        kat_say = {"aday": ad_aday, "kat": "KAT_SAYISI(kural sağlayan)",
                   "e3_ivme_asim": sum(r["e3_ivme_asim"] <= KURAL["ivme_asim"] for r in rs),
                   "e3_saha_disi": sum(r["e3_saha_disi"] <= KURAL["saha_disi"] for r in rs),
                   "ortADE_fark": sum(r["ortADE_fark"] <= KURAL["ortADE_fark"] for r in rs)}
        satirlar.append(kat_say)
        gecti = (ort["e3_ivme_asim"] <= KURAL["ivme_asim"] and ort["e3_saha_disi"] <= KURAL["saha_disi"]
                 and ort["ortADE_fark"] <= KURAL["ortADE_fark"])
        print(f"  kural: ivme {ort['e3_ivme_asim']:.4f}≤0,18 saha dışı {ort['e3_saha_disi']:.5f}≤0,004 ortADE fark {ort['ortADE_fark']:+.3f}≤0,05 → "
              f"{'SAĞLANDI' if gecti else 'sağlanmadı'}; kat sayıları {kat_say['e3_ivme_asim']}/{kat_say['e3_saha_disi']}/{kat_say['ortADE_fark']} (7)", flush=True)
        yaz(satirlar, csv_yol("dogrulama"))
        if gecti:
            secilen = (ad_aday, izd, S)
            break
    print("SEÇİLEN:", secilen or "HİÇBİRİ SAĞLAMADI → test koşulmaz", flush=True)
    print("referans ort.:", {a: round(v, 4) for a, v in ref.items() if a.startswith("e1")})


def dogrulama_r1b(etiket, katlar, cihaz, esik, tam: bool):
    """Kademe 1b Adım 2: r1b modeli, katın doğrulama maçı. tam=False (λ seçimi, tek kat): izdüşüm + S 5 → tepki1b_r1b_lambda_<etiket>.csv;
    tam=True: izdüşüm + S 5, sonra S 10 (kural sağlayan ilk) → tepki1b_r1b_dogrulama.csv. ortADE farkı Adım 1'in ölçtüğü
    r1_df izdüşümsüz S5 taban satırlarına göre (tepki1b_dogrulama.csv)."""
    global AYAR
    taban = {r["kat"]: float(r["e1_ortADE"]) for r in oku(csv_yol("dogrulama")) if r["aday"] == "taban_r1_df_izdusumsuz_S5" and r["kat"] != "ORT"}
    ad_csv = "r1b_dogrulama" if tam else f"r1b_lambda_{etiket}"
    satirlar = []
    for ad_aday, S in [("izdusum_S5", 5)] + ([("izdusum_S10", 10)] if tam else []):
        AYAR = {"izdusum": True, "S": S}
        t0 = time.time()
        rs = [{"aday": ad_aday, "etiket": etiket, **dogrulama_kat(DF, kat, cihaz, esik)} for kat in katlar]
        for r in rs:
            r["ortADE_fark"] = r["e1_ortADE"] - taban[r["kat"]]
        ort = {"aday": ad_aday, "etiket": etiket, "kat": "ORT", **{a: float(np.mean([r[a] for r in rs])) for a in rs[0] if a not in ("aday", "etiket", "kat")}}
        kat_say = {"aday": ad_aday, "etiket": etiket, "kat": "KAT_SAYISI(kural sağlayan)",
                   "e3_ivme_asim": sum(r["e3_ivme_asim"] <= KURAL["ivme_asim"] for r in rs),
                   "e3_saha_disi": sum(r["e3_saha_disi"] <= KURAL["saha_disi"] for r in rs),
                   "ortADE_fark": sum(r["ortADE_fark"] <= KURAL["ortADE_fark"] for r in rs)}
        satirlar += rs + [ort, kat_say]
        gecti = (ort["e3_ivme_asim"] <= KURAL["ivme_asim"] and ort["e3_saha_disi"] <= KURAL["saha_disi"] and ort["ortADE_fark"] <= KURAL["ortADE_fark"])
        print(f"{etiket} {ad_aday}: {time.time() - t0:.0f} s | " + " ".join(f"{a}={v:.4f}" for a, v in ort.items() if a not in ("aday", "etiket", "kat", "pencere"))
              + f" | kural {'SAĞLANDI' if gecti else 'sağlanmadı'}; kat sayıları {kat_say['e3_ivme_asim']}/{kat_say['e3_saha_disi']}/{kat_say['ortADE_fark']} ({len(rs)})", flush=True)
        yaz(satirlar, csv_yol(ad_csv))
        if gecti:
            break


# ---------------------------------------------------------------- CSV ve özet
def csv_yol(ad="kat") -> Path:
    return KOK / "sonuclar" / f"{ONEK}_{ad}.csv"


def e4_yol(km) -> Path:
    return KOK / "tepki" / f"E4_{km}.npz" if ONEK == "tepki" else KOK / "tepki" / f"E4_{ONEK}_{km}.npz"


def oku(yol=None) -> list:
    yol = yol or csv_yol()
    if not Path(yol).exists():
        return []
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yaz(rs, yol, alanlar=None):
    alanlar = alanlar or list(dict.fromkeys(a for r in rs for a in r))
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, restval="")
        w.writeheader()
        w.writerows(rs)


def kaydet_kat(yeni):
    anahtar = {(r["kat"], r["model"]) for r in yeni}
    yaz([r for r in oku() if (r["kat"], r["model"]) not in anahtar] + yeni, csv_yol())


def sayi(rs, model, alan) -> dict:
    return {r["kat"]: float(r[alan]) for r in rs if r["model"] == model and r.get(alan, "") != ""}


def tablo_yaz(ad, kolonlar: dict, katlar, ozet_satirlari: dict):
    """kolonlar {sütun: {kat: değer}}; katlar sırasıyla satır + ORT satırı + isteğe bağlı özet satırları → tepki_<ad>.csv."""
    satirlar = [{"kat": k, **{c: v.get(k, "") for c, v in kolonlar.items()}} for k in katlar]
    satirlar.append({"kat": "ORT", **{c: float(np.mean([v[k] for k in katlar if k in v])) for c, v in kolonlar.items()}})
    satirlar += [{"kat": a, **d} for a, d in ozet_satirlari.items()]
    yaz(satirlar, csv_yol(ad), ["kat", *kolonlar])


def say(a: dict, b: dict, katlar, kosul) -> int:
    return sum(bool(kosul(a[k], b[k])) for k in katlar)


def ozet():
    rs = oku()
    katlar = sorted({r["kat"] for r in rs})
    if len(katlar) < 7:
        print(f"UYARI: yalnız {len(katlar)} kat var; hükümler 7 kat için tanımlı")
    n = len(katlar)
    S = lambda m, a: sayi(rs, m, a)
    hukum = []

    def h(olcut, alt, deger, esik, sayim, gecti):
        hukum.append({"olcut": olcut, "alt": alt, "deger": deger, "esik": esik, "kat_sayisi": sayim,
                      "hukum": "geçti" if gecti else "kaldı"})
        print(f"{olcut} | {alt} | {deger} | eşik {esik} | {sayim} | {'GEÇTİ' if gecti else 'KALDI'}")

    # E1
    if ONEK == "tepki":
        e1 = {r["kat"]: r for r in oku(KOK / "sonuclar" / "r1_E1.csv") if r["cihaz"] == "yerel"}
        ortfark = {k: float(e1[k]["fark"]) for k in katlar if k in e1}
        cols = {"ortADE_df": {k: float(e1[k]["r1_df"]) for k in ortfark}, "ortADE_ref": {k: float(e1[k]["ref"]) for k in ortfark}}
    else:   # Kademe 1b: r1_E1.csv izdüşümsüz Kademe 1'in; ortADE farkı bu betiğin ölçümünden
        ortfark = {k: S(DF, "e1_ortADE")[k] - S(REF, "e1_ortADE")[k] for k in katlar}
        cols = {}
    cols |= {"ortADE_fark": ortfark, "ortADE_df_bu_betik": S(DF, "e1_ortADE"), "ortADE_ref_bu_betik": S(REF, "e1_ortADE")}
    for a in ("genislik", "derinlik"):
        cols[f"{a}_W1_df"], cols[f"{a}_W1_ref"] = S(DF, f"e1_{a}_W1"), S(REF, f"e1_{a}_W1")
        cols[f"{a}_W1_fark"] = {k: cols[f"{a}_W1_df"][k] - cols[f"{a}_W1_ref"][k] for k in katlar}
    sy = {"≤eşik kat sayısı": {"ortADE_fark": say(ortfark, ortfark, ortfark, lambda a, b: a <= 0.05)}}
    sy["≤eşik kat sayısı"] |= {f"{a}_W1_fark": say(cols[f"{a}_W1_fark"], cols[f"{a}_W1_fark"], katlar, lambda x, _: x <= 0.25)
                              for a in ("genislik", "derinlik")}
    tablo_yaz("E1", cols, katlar, sy)
    mf = float(np.mean(list(ortfark.values())))
    h("E1", "ortADE fark (r1_df − r1_ref, 7 kat ort., yerel; r1_E1.csv)", round(mf, 3), "≤ +0,05 m", f"{sy['≤eşik kat sayısı']['ortADE_fark']}/{len(ortfark)}", mf <= 0.05)
    for a in ("genislik", "derinlik"):
        f = float(np.mean(list(cols[f"{a}_W1_fark"].values())))
        h("E1", f"{a} W1 fark (r1_df − r1_ref, ort.)", round(f, 3), "≤ +0,25 m", f"{sy['≤eşik kat sayısı'][a + '_W1_fark']}/{n}", f <= 0.25)

    # E2
    ya, sa = S(DF, "e2_yalniz_hucum_ortADE"), S(DF, "e2_savunma_hucum_ortADE")
    rol, sab, tr_y, tr_s = S(ROL, "e2_yalniz_hucum_ortADE"), S(SABIT, "e2_yalniz_hucum_ortADE"), S(TR, "e2_yalniz_hucum_ortADE"), S(TR, "e2_savunma_hucum_ortADE")
    fark = {k: sa[k] - ya[k] for k in katlar}
    cols = {"df_yalniz_hucum": ya, "df_savunma_hucum": sa, "fark(sav+huc − yalniz)": fark, "rol_ort": rol, "sabit_hiz": sab,
            "tr_yalniz_hucum": tr_y, "tr_savunma_hucum": tr_s}
    n_fark, n_rol, n_rol_s = (say(fark, fark, katlar, lambda a, _: a >= 0.10), say(ya, rol, katlar, lambda a, b: a < b),
                              say(sa, rol, katlar, lambda a, b: a < b))
    tablo_yaz("E2", cols, katlar, {"≥5/7 sayısı": {"fark(sav+huc − yalniz)": n_fark, "df_yalniz_hucum": n_rol, "df_savunma_hucum": n_rol_s}})
    h("E2", "savunmayı kullanma: (sav+hücum) − (yalnız hücum) ortADE", round(float(np.mean(list(fark.values()))), 3), "≥ 0,10 m, ≥5/7 kat", f"{n_fark}/{n}", n_fark >= 5)
    h("E2", "df yalnız-hücum ortADE < hücum topa göre rol ort.", round(float(np.mean(list(ya.values()))), 3) , "< rol ort., ≥5/7 kat", f"{n_rol}/{n}", n_rol >= 5)
    print(f"  (bilgi) df sav+hücum < rol ort. {n_rol_s}/{n}; rol ort. {np.mean(list(rol.values())):.3f}, sabit hız {np.mean(list(sab.values())):.3f}, "
          f"Transformer yalnız-hücum {np.mean(list(tr_y.values())):.3f} / sav+hücum {np.mean(list(tr_s.values())):.3f}")

    # E3
    cols, esik_s = {}, {}
    for ad, kisa in ((DF, "df"), (TR, "tr"), (GERCEK, "gercek")):
        for a in ("ivme_asim", "hiz_asim", "carpisma", "saha_disi") + (() if ad == GERCEK else ("genislik_W1", "derinlik_W1")):
            cols[f"{kisa}_{a}"] = S(ad, f"e3_{a}")
    ort = lambda c: float(np.mean(list(cols[c].values())))
    ivme_n = sum(v <= 0.20 for v in cols["df_ivme_asim"].values())
    carp_n = say(cols["df_carpisma"], cols["gercek_carpisma"], katlar, lambda a, b: a <= 1.5 * b)
    saha_n = sum(v <= 0.005 for v in cols["df_saha_disi"].values())
    g_n, d_n = (say(cols[f"df_{a}_W1"], cols[f"tr_{a}_W1"], katlar, lambda x, y_: x < y_) for a in ("genislik", "derinlik"))
    tablo_yaz("E3", cols, katlar, {"kat eşik içinde / df<tr": {"df_ivme_asim": ivme_n, "df_carpisma": carp_n, "df_saha_disi": saha_n,
                                                            "df_genislik_W1": g_n, "df_derinlik_W1": d_n}})
    h("E3", "ivme aşımı (difüzyon, üretilen hücum)", round(ort("df_ivme_asim"), 4), "≤ 0,20", f"{ivme_n}/{n}", ort("df_ivme_asim") <= 0.20)
    h("E3", "çarpışma oranı / gerçek", round(ort("df_carpisma") / ort("gercek_carpisma"), 3), "≤ 1,5", f"{carp_n}/{n}", ort("df_carpisma") <= 1.5 * ort("gercek_carpisma"))
    h("E3", "saha dışı", round(ort("df_saha_disi"), 5), "≤ 0,005", f"{saha_n}/{n}", ort("df_saha_disi") <= 0.005)
    h("E3-AS1", "hücum genişlik W1: difüzyon < Transformer", round(ort("df_genislik_W1") - ort("tr_genislik_W1"), 3), "≥5/7 kat", f"{g_n}/{n}", g_n >= 5)
    h("E3-AS1", "hücum derinlik W1: difüzyon < Transformer", round(ort("df_derinlik_W1") - ort("tr_derinlik_W1"), 3), "≥5/7 kat", f"{d_n}/{n}", d_n >= 5)
    as1 = "destekleniyor" if g_n >= 5 and d_n >= 5 else "kısmi" if g_n >= 5 or d_n >= 5 else "desteklenmiyor"
    print(f"  AS1 karşılığı (ortak üretimde üretken daha gerçekçi): {as1}")

    # E4
    e4 = {}
    for ad in (DF, TR):
        dt, dk = S(ad, "e4_dT_med"), S(ad, "e4_dK_med")
        cols = {"n_pencere": S(ad, "e4_n"), "dT_medyan": dt, "dK_medyan": dk, "dT_ort": S(ad, "e4_dT_ort"), "dK_ort": S(ad, "e4_dK_ort")}
        tum_t = np.concatenate([np.load(e4_yol(k))[f"{ad}_test"] for k in katlar])
        tum_k = np.concatenate([np.load(e4_yol(k))[f"{ad}_kontrol"] for k in katlar])
        neg, ust = sum(v < 0 for v in dt.values()), say(dt, dk, katlar, lambda a, b: a < b)
        tablo_yaz(f"E4_{'df' if ad == DF else 'tr'}", cols, katlar,
                  {"tüm pencere medyanı": {"dT_medyan": float(np.median(tum_t)), "dK_medyan": float(np.median(tum_k))},
                   "kat sayısı (Δ<0 | Δ_test<Δ_kontrol)": {"dT_medyan": neg, "dK_medyan": ust}})
        med = float(np.median(tum_t))
        ok = med <= -0.5 and neg >= 5 and ust >= 5
        e4[ad] = (med, neg, ust)
        etiket = "E4" if ad == DF else "E4 (rapor)"
        h(etiket, f"{ad}: tüm pencere Δ_test medyanı (kontrol {np.median(tum_k):.3f})", round(med, 3), "≤ −0,5 m", f"{neg}/{n} (Δ<0), {ust}/{n} (test<kontrol)",
          ok)
        if ad == DF:
            kismi = "destekleniyor" if ok else "kısmi" if (med <= -0.5 or neg >= 5 or ust >= 5) else "desteklenmiyor"
            print(f"  E4 hükmü (difüzyon): {kismi}")
    yaz(hukum, csv_yol("hukum"))
    kademe = all(x["hukum"] == "geçti" for x in hukum if x["olcut"] in ("E1", "E2", "E3"))
    print(f"\nKADEME 1 (E1 + E2 + E3): {'ortak üretim çalışıyor' if kademe else 'ölçütlerden biri kaldı'}")
    sekil(rs, katlar)


def sekil(rs, katlar):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = lambda m, a: [sayi(rs, m, a)[k] for k in katlar]
    x = np.arange(len(katlar))
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    w = 0.2
    for i, (m, a, e) in enumerate([(DF, "e2_yalniz_hucum_ortADE", "Difüzyon yalnız hücum"), (DF, "e2_savunma_hucum_ortADE", "Difüzyon savunma+hücum"),
                                    (ROL, "e2_yalniz_hucum_ortADE", "Topa göre rol ort."), (SABIT, "e2_yalniz_hucum_ortADE", "Sabit hız")]):
        ax[0, 0].bar(x + (i - 1.5) * w, S(m, a), w, label=e)
    ax[0, 0].set(title="E2: hücum ortADE (m)", xticks=x, xticklabels=katlar)
    ax[0, 0].legend(fontsize=7)
    for i, (m, e) in enumerate([(DF, "Difüzyon"), (TR, "Transformer"), (GERCEK, "Gerçek")]):
        ax[0, 1].bar(x + (i - 1) * 0.27, [100 * v for v in S(m, "e3_ivme_asim")], 0.27, label=e)
    ax[0, 1].axhline(20, color="k", ls="--")
    ax[0, 1].set(title="E3: ivme aşımı (%, eşik 20)", xticks=x, xticklabels=katlar)
    ax[0, 1].legend(fontsize=7)
    for i, (m, e) in enumerate([(DF, "Difüzyon"), (TR, "Transformer"), (GERCEK, "Gerçek")]):
        ax[0, 2].bar(x + (i - 1) * 0.27, [100 * v for v in S(m, "e3_carpisma")], 0.27, label=e)
    ax[0, 2].set(title="E3: çarpışma oranı (%)", xticks=x, xticklabels=katlar)
    ax[0, 2].legend(fontsize=7)
    for i, a in enumerate(("genislik", "derinlik")):
        for j, (m, e) in enumerate([(DF, "Difüzyon"), (TR, "Transformer")]):
            ax[1, i].bar(x + (j - 0.5) * 0.4, S(m, f"e3_{a}_W1"), 0.4, label=e)
        ax[1, i].set(title=f"AS1 karşılığı: hücum {a} W1 (m)", xticks=x, xticklabels=katlar)
        ax[1, i].legend(fontsize=7)
    for j, (m, e) in enumerate([(DF, "Difüzyon"), (TR, "Transformer")]):
        ax[1, 2].bar(x + (j - 0.5) * 0.4 - 0.1, S(m, "e4_dT_med"), 0.2, label=f"{e} test")
        ax[1, 2].bar(x + (j - 0.5) * 0.4 + 0.1, S(m, "e4_dK_med"), 0.2, label=f"{e} kontrol", hatch="//")
    ax[1, 2].axhline(0, color="k", lw=0.5)
    ax[1, 2].set(title="E4: Δ medyan (m; negatif = boşluğa yaklaşma)", xticks=x, xticklabels=katlar)
    ax[1, 2].legend(fontsize=6)
    for a in ax.ravel():
        a.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    tr_kaydet(fig, KOK / "sonuclar" / f"{ONEK}_ozet.png", dpi=130)
    print("Şekil:", KOK / "sonuclar" / f"{ONEK}_ozet.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kat", default="hepsi", help="test maçı kimliği (virgülle çoklu) veya 'hepsi'")
    p.add_argument("--devam", action="store_true", help="CSV'de olan katları atla")
    p.add_argument("--ozet", action="store_true", help="yalnız özet (hesaplama yok)")
    p.add_argument("--dogrulama", action="store_true", help="Kademe 1b: doğrulama maçlarında aday seçimi (test yok)")
    p.add_argument("--izdusum", action="store_true", help="Kademe 1b: saha izdüşümü (difüzyon + Transformer); --onek tepki1b gerekir")
    p.add_argument("--S", type=int, default=None, help="Kademe 1b: DDIM adımı (yalnız difüzyon)")
    p.add_argument("--r1b", default=None, help="Kademe 1b Adım 2: ince ayarlı difüzyon etiketi (ayar/<etiket>/t0/A/<kat>.pt); "
                   "--dogrulama ile birlikte: aday seçimi (--kat ile tek kat = λ seçimi), tek başına: test için difüzyon modeli")
    p.add_argument("--onek", default="tepki", help="çıktı öneki (Kademe 1 dosyaları için 'tepki' dokunulmaz)")
    a = p.parse_args()
    global ONEK
    ONEK = "tepki1b" if a.dogrulama else a.onek
    AYAR.update(izdusum=a.izdusum, S=a.S)
    if a.r1b:
        MODELLER[DF] = (HayaletDifuzyon, f"ayar/{a.r1b}/t0/A/{{kat}}.pt")
        ONEK = "tepki1b"
    if (a.izdusum or a.S) and ONEK == "tepki":
        raise SystemExit("--izdusum/--S için --onek tepki1b verin (Kademe 1 çıktıları değişmez)")
    if a.ozet:
        return ozet()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    secili = a.kat.split(",")
    katlar = [k for k in mac_disari_katlar(MACLAR) if a.kat == "hepsi" or k["test"][0] in secili]
    bitmis = {r["kat"] for r in oku()} if a.devam else set()
    esik = esik_hucum()
    if a.dogrulama and a.r1b:
        return dogrulama_r1b(a.r1b, katlar, cihaz, esik, a.kat == "hepsi")
    if a.dogrulama:
        return dogrulama(cihaz, esik)
    print(f"Cihaz {cihaz} | {len(katlar)} kat | gerçek hücum p99,9: hız {esik[0]:.2f} m/s, ivme {esik[1]:.2f} m/s²", flush=True)
    for kat in katlar:
        if kat["test"][0] in bitmis:
            print(f"{kat['test'][0]}: zaten var, atlandı")
            continue
        kaydet_kat(kat_satirlari(kat, cihaz, esik))
    if a.kat == "hepsi":
        ozet()


if __name__ == "__main__":
    betik_calistir(main)
