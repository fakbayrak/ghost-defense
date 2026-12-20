"""Video girişi V5: etiketsiz yayın videosundan hayalet savunma (plan docs/plans/2026-12-16-video-girisi.md, V5).

Girdi: video + sn-gamestate (tracklab) çıktısı (Colab'de üretilir; yerelde koşmaz). Akış (eşikler ve gerekçe `ghostdef.data.video_giris`):
  1. ffmpeg `scdet` sahne kesmeleri; 2. kare başına geniş açı süzgeci (kalibrasyon + kamera konumu + saha içi oyuncu sayısı/oranı);
  3. kesme içinde kesintisiz ≥5 s parçalar (kısa/atılan aralıklar gerekçesiyle CSV'de); 4. parça başına V3 ön işlemesi (`gsr_on`:
  iz normalle/birleştir, sıçrama süzgeci, top yolu tracklab top tespitinden, sahip/yön videodan, şablon sırası) → 5 s pencereler (adım 1 s);
  5. hücum gözlenen oranı > 0,5 olan pencerelerde: kadraj dışı hücum model doldurma `kisa` (ortak r1b_df_l0.04, `video_model_doldur`) +
  hayalet (d3_v difüzyon K 20 ve Transformer, kurulum A); ardışık, aynı hücum takımlı hayaletli pencereler "bölüm" olur, hayalet
  Hann ağırlıklı birleştirilir (`hayalet_harita.hann_agirlik`); 6. her bölüm için sahne3d JSON + mini harita.
Kat: dört model de AYNI IDSSE katından (`--kat`; kat başı gürültü ±0,1–0,27 m, bkz. CLAUDE.md r1 E1); video hiçbir katın eğitiminde yok.
Kullanım: python scripts/video_hayalet.py --video data/raw/video/trt_euro24_final.mp4 --tahmin-zip data/raw/gsr/trt-*.zip --klip 950 --ad trt
Çıktı: outputs/sonuclar/video_hayalet_<ad>_{parcalar,ozet}.csv, outputs/sahne3d/video_<ad>_p<parça>_b<bölüm>.json, outputs/mini_harita/.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghostdef.data import gsr, gsr_on, video_giris as vg
from ghostdef.data.pencere import GECMIS, GELECEK
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from hayalet_harita import hann_agirlik
from mini_harita import ciz
from sahne3d_aktar import aktar
from sifir_atis import MOD, sablon_al
from video_degerlendir import aglar, kat_haritasi, uret_k, uygula
from video_model_doldur import KODLAR, K_ORNEK, ORTAK_YOL, S_ADIM, hucum_uret, video_yigini

KOK = Path(__file__).resolve().parents[1]
SONUC = KOK / "outputs" / "sonuclar"
L = GECMIS + GELECEK
GRUP_ESIK = 0.5          # hayalet yalnız hücum gözlenen oranı > 0,5 olan pencerelerde (karar 2026-12-17)
TOP_ARA_S = 1.0          # top boşluğu ara değer sınırı (gsr_on.ARA_MAKS ile aynı)
PARCA_PENCERE = 8        # model çağrısı pencere yığını (CPU belleği)


# ---------------------------------------------------------------- saf yardımcılar (testli)
def birlestir(tahmin: np.ndarray, rel, n: int) -> np.ndarray:
    """tahmin [W,L,...] (pencere w, bölüm başına göreli başlangıç rel[w]) → kare başına Hann ağırlıklı ortalama [n,...]
    (`hayalet_uret` ile aynı ağırlık, kenar pencerelerde sönümsüz uç)."""
    top, sayi = np.zeros((n, *tahmin.shape[2:])), np.zeros(n)
    for w, b in enumerate(rel):
        hw = hann_agirlik(w, len(rel))
        top[b:b + L] += tahmin[w] * hw.reshape(-1, *[1] * (tahmin.ndim - 2))
        sayi[b:b + L] += hw
    return top / sayi.reshape(-1, *[1] * (tahmin.ndim - 2))


def merkez_pencere(rel, n: int) -> np.ndarray:
    """Kare başına en büyük Hann ağırlıklı pencere (gözlenen konumlar için sert seçim: yuva ataması pencereler arası farklıysa bulanmaz)."""
    a = np.full((len(rel), n), -1.0)
    for w, b in enumerate(rel):
        a[w, b:b + L] = hann_agirlik(w, len(rel))
    return a.argmax(0)


# ---------------------------------------------------------------- bölüm → hayalet
def bolum_uret(idx, y_tum, of, modeller, cihaz, tohum):
    """idx: bölümün pencere (segment) indisleri. → hayaletler ve görüntü dizileri (hepsi bölüm karesi başına)."""
    ortak, dif, tr = modeller
    s0, W = idx[0], len(idx)
    rel = (of["t"][np.array(idx) * L] - of["t"][s0 * L]) * 10    # 10 Hz kare → pencere başlangıç farkı
    rel = np.rint(rel).astype(int)
    n = int(rel[-1]) + L
    y = {a: v[idx] for a, v in y_tum.items()}
    hk, uh, hay_d, hay_t = [], [], [], []
    for c in range(0, W, PARCA_PENCERE):
        yc = {a: v[c:c + PARCA_PENCERE] for a, v in y.items()}
        h, ur = hucum_uret(ortak, yc, K_ORNEK, tohum, cihaz)
        hk.append(h), uh.append(ur)
        hay_d.append(uret_k(dif, yc, h, cihaz).mean(1))
        hay_t.append(uret_k(tr, yc, h, cihaz).mean(1))
    hk, uh, hay_d, hay_t = (torch.cat(a).numpy() for a in (hk, uh, hay_d, hay_t))
    bil = (y["gorunur"][..., :11] & y["mask"][..., :11]).numpy()
    gen = uh[:, None, :] & ~bil & y["mask"][..., :11].numpy()          # [W,L,11] pencere başına üretilen yuva-kareler
    gen_kare = np.zeros((n, 11), bool)
    for w, b in enumerate(rel):
        gen_kare[b:b + L] |= gen[w]
    hucum_ort = birlestir(hk.mean(1), rel, n)
    # gözlenen/görüntü: merkez pencerenin yeniden sıralanmış pos/mask/doldurma'sı
    mw = merkez_pencere(rel, n)
    kare_idx = np.array(idx)[mw] * L + (np.arange(n) - rel[mw])        # bölüm karesi → npz satırı
    return dict(n=n, rel=rel, hayalet=birlestir(hay_d, rel, n), hayalet_tr=birlestir(hay_t, rel, n), hucum=hucum_ort,
                uretilen=gen_kare, kare_idx=kare_idx)


def sahne_d(of, u, dk, r, idx, eski, bos, ad, t0_s) -> dict:
    """Bölüm için `sahne3d_aktar.aktar`/`mini_harita.ciz` girdisi (tek segment, kat şablon sırasında)."""
    ki = r["kare_idx"]
    pos, mask = u["pos"][ki].astype(np.float32), u["mask"][ki]
    gor = dk[ki] == 0
    s0 = idx[0]
    so = of["seg_oyuncu"][s0][eski[s0 * L, :22]]
    so = np.where(bos[s0 * L, :22], -1, so)
    return dict(pos=pos, mask=mask, gorunur=gor & mask, top_z=np.zeros(r["n"], np.float32), rol=of["rol"][ki][:, :22],
                segment_id=np.zeros(r["n"], int), t=of["t"][ki] + t0_s, hz=10.0, period=np.ones(r["n"], np.int8),
                mac_id=np.array(ad), seg_oyuncu=so[None], oyuncu_id=np.append(of["oyuncu_id"], -1), rol_kodlari=of["rol_kodlari"])


# ---------------------------------------------------------------- ana
def parca_isle(a, b, tablo, top_tab, klip_ad, sb, top_ara):
    """[a,b) kare aralığı → (npz, top, liste, ham, istatistik) ya da (None, ..., neden)."""
    k = (tablo.kare >= a) & (tablo.kare < b)
    t = tablo[k].assign(kare=tablo.kare[k] - a)
    tp = top_tab[(top_tab.kare >= a) & (top_tab.kare < b)]
    tp = tp.assign(kare=tp.kare - a)
    t, _ = gsr_on.tablo_temizle(t)
    tp, _ = gsr_on.tablo_temizle(tp)
    t, n_birles = gsr_on.iz_birlestir(gsr_on.iz_normalle(t))
    t, n_atilan = gsr_on.sicrama_suz_hz(t, 12.0, 25.0)
    ham = gsr.ham_mac(pd.concat([t, tp], ignore_index=True), b - a, klip_ad)
    st = dict(iz_birlesen=n_birles, suzgec_atilan=n_atilan, top_tespit=len(tp))
    top = gsr_on.top_hazirla(ham, ara_maks=int(round(top_ara * gsr_on.HZ)))
    liste = vg.pencere_ele(gsr_on.pencere_listesi(ham, top), top, gsr_on.PENCERE)
    st.update(aday_pencere=liste["n_aday"], elenen_topsuz=liste["elenen_topsuz"], elenen_sahipsiz=liste["elenen_sahipsiz"],
              elenen_top_eksik=liste["elenen_top_eksik"], yon_yontemi=liste["yon_yontemi"],
              top_kapsam=float((~np.isnan(top["xy"][:, 0])).mean()), pencere=len(liste["baslar"]))
    if not liste["baslar"]:
        return None, top, liste, ham, st
    of, ist = gsr_on.pencere_uret(ham, top, liste, sb, klip_ad, "video")
    st["kirpilan_iz"] = ist["kirpilan_iz"]
    return of, top, liste, ham, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--tahmin-zip", required=True, help="glob olabilir")
    ap.add_argument("--klip", required=True)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--kat", default="J03WMX", help="tüm modeller için IDSSE katı (test maçı adı)")
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--top-bosluk-s", type=float, default=TOP_ARA_S, help="top boşluğu ara değer sınırı (s)")
    ap.add_argument("--hucum-esik", type=float, default=GRUP_ESIK, help="hayalet için hücum gözlenen oranı eşiği (karar: 0,5; altı gevşek koşu = demo)")
    ap.add_argument("--parcalar", type=int, nargs="*", help="yalnız bu parça numaralarını işle (duman testi)")
    ap.add_argument("--harita", type=int, default=2, help="mini harita üretilecek en uzun bölüm sayısı")
    a = ap.parse_args()
    t0 = time.time()
    zip_yol = Path(sorted(glob.glob(a.tahmin_zip))[0])
    nesne, kareler = gsr.tahmin_ham_zip(a.klip, zip_yol)
    n_kare = len(kareler)
    # 1-3
    kesmeler = vg.kesme_kareleri(a.video)
    neden = vg.genis_aci_neden(vg.kare_ozellikleri(nesne, kareler))
    par = vg.parcala(neden, kesmeler)
    print(f"{n_kare} kare, {len(kesmeler)} sahne kesmesi, geniş açı kare {(neden == '').mean():.1%}, parça {int((par.tur == 'parca').sum())}, "
          f"kısa {int((par.tur == 'kisa').sum())}, atılan {int((par.tur == 'atildi').sum())}", flush=True)
    tablo, _ = gsr.tahmin_tablosu(nesne, kareler)
    tablo = tablo[(neden[tablo.kare.to_numpy()] == "")]                  # yalnız geniş açı karelerin tespitleri
    top_tab, top_atilan = vg.top_suz(vg.top_tablosu(nesne, kareler, neden == ""))
    print(f"top: {len(top_tab)} geniş açı kare tespiti (hız süzgeci {top_atilan} attı)", flush=True)
    # modeller
    sb = gsr_on.sablon_bilgi()
    cihaz = a.cihaz
    ortak, ko = yukle(MOD / ORTAK_YOL.format(kat=a.kat), HayaletDifuzyon, cihaz)
    ortak.S, ortak.saha_izdusum = S_ADIM, True
    sab_o = Sablon(np.array(ko["sablon"]["hucum"]), np.array(ko["sablon"]["savunma"]))
    mod = {}
    for kisa, _, sinif, yol in aglar([0]):
        m, ka = yukle(MOD / yol.format(kat=a.kat), sinif, cihaz)
        assert np.allclose(sablon_al(ka).hucum, sab_o.hucum), (kisa, "şablon farklı")
        mod[kisa] = m.eval()
    modeller = (ortak, mod["Difüzyon"], mod["Transformer"])
    # parçalar
    par = par.assign(bas_s=(par.bas / gsr.FPS).round(2), sure_s=((par.bit - par.bas) / gsr.FPS).round(2))
    par["parca"] = np.where(par.tur == "parca", np.cumsum(par.tur == "parca"), 0)
    satir, ozet = [], []
    for _, p in par.iterrows():
        r = dict(parca=int(p.parca), bas_kare=int(p.bas), bit_kare=int(p.bit), bas_s=p.bas_s, sure_s=p.sure_s, tur=p.tur, neden=p.neden)
        satir.append(r)
        if p.tur != "parca" or (a.parcalar and p.parca not in a.parcalar):
            continue
        klip_ad = f"video_{a.ad}_p{int(p.parca):02d}"
        of, top, liste, ham, st = parca_isle(int(p.bas), int(p.bit), tablo, top_tab, klip_ad, sb, a.top_bosluk_s)
        r.update(st)
        if of is None:
            r["neden"] = "pencere_yok"
            continue
        eski, bos = kat_haritasi(of, sab_o)
        y_tum, _ = video_yigini(of, eski, bos, KODLAR["kisa"])
        u = uygula(of, eski, bos)
        dk = np.where(bos, -1, of["doldurma"][np.arange(len(eski))[:, None], eski])
        oran = (of["gorunur"][:, :11].reshape(len(liste["baslar"]), L, 11).mean((1, 2)))
        uygun = oran > a.hucum_esik
        bolumler = vg.boluklere_ayir(liste["baslar"], liste["hucum"], uygun, gsr_on.ADIM)
        r.update(hayaletli_pencere=int(uygun.sum()), hayaletsiz_pencere=int((~uygun).sum()), bolum=len(bolumler),
                 hucum_gozlenen_medyan=float(np.median(oran)))
        if not bolumler:
            r["neden"] = "hucum_gozlenen_orani_dusuk"
        for bi, idx in enumerate(bolumler, 1):
            res = bolum_uret(idx, y_tum, of, modeller, cihaz, a.tohum)
            t0_s = p.bas / gsr.FPS
            d = sahne_d(of, u, dk, res, idx, eski, bos, f"video_{a.ad}", t0_s)
            ad_json = f"video_{a.ad}_p{int(p.parca):02d}_b{bi}"
            js = aktar(d, 0, res["hayalet"], res["hucum"], res["uretilen"], kenar=5)
            js["hayalet_transformer"] = aktar(d, 0, res["hayalet_tr"], kenar=5)["hayalet"]
            js["video"] = dict(ad=a.ad, parca=int(p.parca), bolum=bi, bas_kare=int(p.bas + liste["baslar"][idx[0]] * 2.5),
                               kat=a.kat, hucum_takim=int(liste["hucum"][idx[0]]), pencere=len(idx))
            yol = KOK / "outputs" / "sahne3d" / f"{ad_json}.json"
            yol.parent.mkdir(parents=True, exist_ok=True)
            yol.write_text(json.dumps(js, separators=(",", ":")), encoding="utf-8")
            ozet.append(dict(bolum_id=ad_json, parca=int(p.parca), bolum=bi, sure_s=res["n"] / 10, pencere=len(idx), hucum_takim=liste["hucum"][idx[0]],
                             hucum_gozlenen_oran=float(oran[idx].mean()), top_kapsam=r["top_kapsam"], json=str(yol.relative_to(KOK)),
                             harita="", _n=res["n"], _d=d, _res=res))
            print(f"{ad_json}: {res['n'] / 10:.1f} s, {len(idx)} pencere, hücum gözlenen {oran[idx].mean():.2f} ({time.time() - t0:.0f} s)", flush=True)
    # mini haritalar: en uzun bölümler
    for o in sorted(ozet, key=lambda o: -o["_n"])[:a.harita]:
        res, d = o["_res"], o["_d"]
        h22 = np.concatenate([res["hucum"], res["hayalet"]], 1)
        ur22 = np.concatenate([res["uretilen"], np.ones((res["n"], 11), bool)], 1)
        y = ciz(d, 0, KOK / "outputs" / "mini_harita" / o["bolum_id"], hayalet=res["hayalet"], ortak=(h22, ur22))
        o["harita"] = str(Path(y[0]).relative_to(KOK))
    for o in ozet:
        for k in ("_n", "_d", "_res"):
            o.pop(k)
    SONUC.mkdir(parents=True, exist_ok=True)
    pc = pd.DataFrame(satir)
    pc.round(4).to_csv(SONUC / f"video_hayalet_{a.ad}_parcalar.csv", index=False)
    pd.DataFrame(ozet).round(4).to_csv(SONUC / f"video_hayalet_{a.ad}_ozet.csv", index=False)
    print(f"CSV: video_hayalet_{a.ad}_parcalar.csv ({len(pc)} aralık), _ozet.csv ({len(ozet)} bölüm); {time.time() - t0:.0f} s")


if __name__ == "__main__":
    betik_calistir(main)
