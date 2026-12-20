"""Video girişi V7.6: herhangi bir yerel MP4 videosunu V7 ön ucuyla uçtan uca `sahne3d` JSON + 2D mini harita MP4'e çevirir.

Dondurulan V7.4 parametreleri (2026-12-20):
  - `kalib_adim=5`, `suzgec=0.0`, `top_suz_etkin=True`, `yon_kilitle=True`, `min_temas_kare=3`, `min_sahip_pay=0.65`.
  - Katı V5 bölüm kuralı: `top_bosluk_s=1.0`, `hucum_gozlenen > 0.5`.
  - Ardışık pencereler Hann birleştirmesi öncesi `yuva_hizala` + `perm_uygula` (hem hücum hem savunma yuvalarına) uygulanır.

Aşama 2 (`ghostdef.servis.video_servis`) için web'den bağımsız saf Python yardımcı fonksiyonlarını dışa aktarır.
Kullanım:
  .venv/Scripts/python scripts/video_hayalet_v7.py --video data/raw/video/trt_tam_mac_kesit.mp4 --ad trt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghostdef import gercekcilik
from ghostdef.data import gsr, gsr_on, video_giris as vg, video_onuc as vo
from ghostdef.data.ortak_format import N_TAKIM, SAHA_X, SAHA_Y, TOP, yeniden_ornekle
from ghostdef.data.pencere import GECMIS, GELECEK
from ghostdef.data.sablon import Sablon
from ghostdef.data.yuva_hizala import yuva_hizala
from ghostdef.egitim import betik_calistir, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from gsr_goruntu_aktar import bolum_paketle
from mini_harita import ciz
from sahne3d_aktar import aktar
from sifir_atis import MOD, sablon_al
from video_degerlendir import aglar, kat_haritasi, uret_k, uygula
from video_hayalet import GRUP_ESIK
from video_model_doldur import KODLAR, K_ORNEK, ORTAK_YOL, S_ADIM, hucum_uret, video_yigini

KOK = Path(__file__).resolve().parents[1]
SONUC = KOK / "outputs" / "sonuclar"
ONUC_ONBELLEK = KOK / "data" / "processed" / "video_v7"
SAHNE_DIZIN = KOK / "outputs" / "sahne3d"
HARITA_DIZIN = KOK / "outputs" / "mini_harita"

L = GECMIS + GELECEK
PARCA_PENCERE = 8

# V7.4 / V7.6 dondurulan varsayılanlar
VARS_KALIB_ADIM = 5
VARS_SUZGEC = 0.0
VARS_SUZGEC_HZ = 25.0
VARS_TOP_BOSLUK_S = 1.0
VARS_HUCUM_ESIK = GRUP_ESIK
VARS_MIN_TEMAS_KARE = 3
VARS_MIN_SAHIP_PAY = 0.65
VARS_KAT = "J03WMX"
VARS_HARITA = 2
VARS_KENAR = 5
VARS_TOHUM = 0
VARS_TOP_VMAX_MPS = 40.0


# ---------------------------------------------------------------- Saf yardımcılar (testli)
def homografiden_egim_derece(H_img2pitch: np.ndarray | None, genislik: int, yukseklik: int) -> float:
    """`H_img2pitch` (görüntü px → ortak saha m) matrisinden kamera eğim açısını (derece, `[0, 90]`) çıkarır.

    Asal nokta `(genislik/2, yukseklik/2)` ve `fx == fy` varsayılır; hem `r1·r2 = 0` hem `||r1|| = ||r2||`
    denklemlerini değerlendirerek `pan ≈ 0` dahil tüm yönlerde sayısal kararlılık sağlar.
    """
    if H_img2pitch is None:
        return float("nan")
    H = np.asarray(H_img2pitch, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return float("nan")
    try:
        M = np.linalg.inv(H) @ vo._PNL_TO_ORTAK
    except np.linalg.LinAlgError:
        return float("nan")
    T = np.array([[1.0, 0.0, -genislik * 0.5], [0.0, 1.0, -yukseklik * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    Q = T @ M
    q1, q2 = Q[:, 0], Q[:, 1]
    olcek2 = max(float(q1[2] ** 2 + q2[2] ** 2), 1e-12)
    esik = 1e-12 * olcek2
    aday = []
    d_ort = float(q1[2] * q2[2])
    d_norm = float(q2[2] ** 2 - q1[2] ** 2)
    if abs(d_ort) > esik:
        aday.append((abs(d_ort), -float(q1[0] * q2[0] + q1[1] * q2[1]) / d_ort))
    if abs(d_norm) > esik:
        aday.append((abs(d_norm), float((q1[0] ** 2 + q1[1] ** 2) - (q2[0] ** 2 + q2[1] ** 2)) / d_norm))
    for _, f2 in sorted(aday, key=lambda x: -x[0]):
        if not (np.isfinite(f2) and f2 > 0.0):
            continue
        f = float(np.sqrt(f2))
        Ki = np.diag([1.0 / f, 1.0 / f, 1.0])
        r1, r2 = Ki @ q1, Ki @ q2
        n1, n2 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2))
        if n1 < 1e-12 or n2 < 1e-12:
            continue
        r3 = np.cross(r1 / n1, r2 / n2)
        n3 = float(np.linalg.norm(r3))
        if n3 < 1e-12:
            continue
        return float(np.rad2deg(np.arccos(np.clip(abs(r3[2] / n3), 0.0, 1.0))))
    return float("nan")


def kare_ozellikleri_onuc(sonuc: vo.OnucSonuc) -> pd.DataFrame:
    """`OnucSonuc` → `vg.genis_aci_neden` uyumlu `[n, n_ic, oran, kalibre, egim]` DataFrame."""
    w = int(sonuc.meta.get("genislik", 1920))
    h = int(sonuc.meta.get("yukseklik", 1080))
    p = sonuc.tablo[sonuc.tablo["rol"].isin(["oyuncu", "kaleci", "player", "goalkeeper"])]
    if not p.empty:
        x = p["x"].to_numpy(dtype=np.float64)
        y = p["y"].to_numpy(dtype=np.float64)
        ic = (
            np.isfinite(x) & np.isfinite(y)
            & (-vg.SAHA_PAY <= x) & (x <= SAHA_X + vg.SAHA_PAY)
            & (-vg.SAHA_PAY <= y) & (y <= SAHA_Y + vg.SAHA_PAY)
        )
        g = pd.DataFrame(dict(kare=p["kare"].to_numpy(dtype=int), ic=ic)).groupby("kare")["ic"].agg(["size", "sum"])
        o = pd.DataFrame(index=pd.RangeIndex(sonuc.n_kare)).join(g.rename(columns={"size": "n", "sum": "n_ic"})).fillna(0)
    else:
        o = pd.DataFrame({"n": 0.0, "n_ic": 0.0}, index=pd.RangeIndex(sonuc.n_kare))
    o["oran"] = np.where(o["n"] > 0, o["n_ic"] / o["n"].clip(lower=1), 0.0)
    kal = np.asarray(sonuc.kalib_ok, dtype=bool)
    o["kalibre"] = kal
    egim = np.full(sonuc.n_kare, np.nan, dtype=np.float64)
    for k in np.flatnonzero(kal):
        egim[k] = homografiden_egim_derece(sonuc.H_img2pitch[k], w, h)
    o["egim"] = egim
    return o


def _sonlu_sayi(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sahne3d_dogrula(j: dict) -> list[str]:
    """`web3d/main.js` içindeki `dogrula(j)` şema kurallarının birebir Python karşılığı. Boş liste = geçerli."""
    hatalar: list[str] = []
    if not isinstance(j, dict):
        return ["JSON bir nesne değil"]
    for a in ("xy", "t", "oyuncular", "top", "maske"):
        if not isinstance(j.get(a), list):
            hatalar.append(f"beklenen alan yok: {a}")
    if hatalar:
        return hatalar
    n = len(j["t"])
    if n < 2:
        hatalar.append("en az 2 kare gerekir")
    if not (_sonlu_sayi(j.get("hz")) and j["hz"] > 0):
        hatalar.append("hz sonlu ve pozitif bir sayı olmalı")
    oy = j["oyuncular"]
    if len(oy) != 22 or any(
        not isinstance(o, dict) or o.get("takim") not in ("hucum", "savunma") or not isinstance(o.get("rol"), str)
        for o in oy
    ):
        hatalar.append("oyuncular: 22 kayıt, takım hucum|savunma, rol metin")

    def _satir(ad: str, genislik: int, sonlu: bool) -> None:
        d = j.get(ad)
        if d is None:
            return
        if not isinstance(d, list) or len(d) != n:
            hatalar.append(f"{ad} uzunluğu ({len(d) if isinstance(d, list) else None}) t uzunluğuna ({n}) eşit değil")
            return
        for k, r in enumerate(d):
            if not isinstance(r, list) or len(r) < genislik:
                hatalar.append(f"{ad}[{k}] en az {genislik} değer içermeli")
                return
            if sonlu:
                for m in range(genislik):
                    if not _sonlu_sayi(r[m]):
                        hatalar.append(f"{ad}[{k}][{m}] sonlu bir sayı değil")
                        return

    _satir("xy", 44, True)
    _satir("top", 3, True)
    _satir("maske", 22, False)
    _satir("hayalet", 22, True)
    _satir("hayalet_hucum", 22, True)
    _satir("hayalet_hucum_uretilen", 11, False)
    if j.get("hayalet_hucum_uretilen") is not None and j.get("hayalet_hucum") is None:
        hatalar.append("hayalet_hucum_uretilen var, hayalet_hucum yok")
    return hatalar


def _dizi_dinamik(xy: np.ndarray, mask: np.ndarray, hz: float) -> dict:
    """`xy [n, N, 2]`, `mask [n, N]` bool için saha dışı, hız/ivme aşımı ve ani 180° ters yön özeti."""
    n, n_oy, _ = xy.shape
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return dict(saha_disi=0.0, hiz_p99=float("nan"), hiz_max=float("nan"), hiz_asim=0.0, ivme_asim=0.0, ters_yon_180=0)
    dis = (xy[..., 0] < 0.0) | (xy[..., 0] > SAHA_X) | (xy[..., 1] < 0.0) | (xy[..., 1] > SAHA_Y)
    saha_disi = float(dis[m].mean())
    dt = 1.0 / hz
    hiz_p99 = hiz_max = hiz_asim = ivme_asim = float("nan")
    ters_yon = 0
    if n >= 2:
        mv = m[1:] & m[:-1]
        dv = xy[1:] - xy[:-1]
        v_vec = dv / dt
        v = np.linalg.norm(v_vec, axis=-1)
        if mv.any():
            vv = v[mv]
            hiz_p99 = float(np.percentile(vv, 99))
            hiz_max = float(vv.max())
            hiz_asim = float((vv > gercekcilik.HIZ_ESIK).mean())
    if n >= 3:
        ma = m[2:] & m[1:-1] & m[:-2]
        a = np.linalg.norm(xy[2:] - 2.0 * xy[1:-1] + xy[:-2], axis=-1) / (dt ** 2)
        if ma.any():
            ivme_asim = float((a[ma] > gercekcilik.IVME_ESIK).mean())
            v0 = v_vec[:-1]
            v1 = v_vec[1:]
            n0 = np.linalg.norm(v0, axis=-1)
            n1 = np.linalg.norm(v1, axis=-1)
            hizli = ma & (n0 > 3.0) & (n1 > 3.0)
            if hizli.any():
                cos = (v0[hizli] * v1[hizli]).sum(-1) / (n0[hizli] * n1[hizli])
                ters_yon = int((cos < -0.866).sum())
    return dict(
        saha_disi=saha_disi, hiz_p99=hiz_p99, hiz_max=hiz_max,
        hiz_asim=hiz_asim, ivme_asim=ivme_asim, ters_yon_180=ters_yon,
    )


def sahne_kalite_olcutleri(js: dict) -> dict:
    """Üretilen `sahne3d` JSON için şema doğrulaması ve kinematik/geometrik kalite metrikleri."""
    hatalar = sahne3d_dogrula(js)
    n = len(js["t"])
    hz = float(js["hz"])
    xy = np.asarray(js["xy"], dtype=np.float64).reshape(n, 22, 2)
    mask = np.asarray(js["maske"], dtype=bool)
    top = np.asarray(js["top"], dtype=np.float64)[:, :2]
    top_ok = np.isfinite(top).all(axis=1)

    oy_din = _dizi_dinamik(xy, mask, hz)
    # Takım ağırlık merkezi x sırası ters dönmesi (ani 180° takım tersliği kontrolü)
    atak_m = mask[:, :11]
    sav_m = mask[:, 11:22]
    gec_takim = atak_m.any(1) & sav_m.any(1)
    if gec_takim.sum() >= 2:
        ax = np.array([xy[k, :11, 0][atak_m[k]].mean() for k in np.flatnonzero(gec_takim)])
        sx = np.array([xy[k, 11:22, 0][sav_m[k]].mean() for k in np.flatnonzero(gec_takim)])
        atak_fark = np.diff(ax)
        sav_fark = np.diff(sx)
        takim_sicrama = int(((np.abs(atak_fark) > 5.0) | (np.abs(sav_fark) > 5.0)).sum())
    else:
        takim_sicrama = 0

    top_dis = (top[:, 0] < 0.0) | (top[:, 0] > SAHA_X) | (top[:, 1] < 0.0) | (top[:, 1] > SAHA_Y)
    top_dis3 = (top[:, 0] < -3.0) | (top[:, 0] > SAHA_X + 3.0) | (top[:, 1] < -3.0) | (top[:, 1] > SAHA_Y + 3.0)
    top_v = np.linalg.norm(np.diff(top, axis=0), axis=-1) * hz if n >= 2 else np.empty(0)
    top_max_hiz = float(top_v.max()) if len(top_v) else 0.0
    top_hiz_40 = int((top_v > VARS_TOP_VMAX_MPS).sum()) if len(top_v) else 0

    out = dict(
        dogrula_ok=len(hatalar) == 0,
        dogrula_hata="; ".join(hatalar),
        n_kare=n,
        sure_s=float(n / hz),
        saha_disi_oyuncu=oy_din["saha_disi"],
        oyuncu_hiz_p99=oy_din["hiz_p99"],
        oyuncu_hiz_max=oy_din["hiz_max"],
        oyuncu_hiz_asim=oy_din["hiz_asim"],
        oyuncu_ivme_asim=oy_din["ivme_asim"],
        oyuncu_ters_yon_180=oy_din["ters_yon_180"],
        takim_merkez_sicrama_5m=takim_sicrama,
        saha_disi_top=float(top_dis[top_ok].mean()) if top_ok.any() else 0.0,
        saha_disi_top_pay3=float(top_dis3[top_ok].mean()) if top_ok.any() else 0.0,
        top_max_hiz_mps=top_max_hiz,
        top_hiz_40_asim=top_hiz_40,
    )
    if "hayalet" in js:
        hay = np.asarray(js["hayalet"], dtype=np.float64).reshape(n, 11, 2)
        h_din = _dizi_dinamik(hay, mask[:, 11:22], hz)
        sapma = np.linalg.norm(hay - xy[:, 11:22], axis=-1)[mask[:, 11:22]]
        out.update(
            hayalet_saha_disi=h_din["saha_disi"],
            hayalet_hiz_p99=h_din["hiz_p99"],
            hayalet_hiz_max=h_din["hiz_max"],
            hayalet_ivme_asim=h_din["ivme_asim"],
            hayalet_ters_yon_180=h_din["ters_yon_180"],
            hayalet_gercek_sapma_m=float(sapma.mean()) if len(sapma) else float("nan"),
        )
    if "hayalet_hucum" in js:
        hh = np.asarray(js["hayalet_hucum"], dtype=np.float64).reshape(n, 11, 2)
        hh_din = _dizi_dinamik(hh, mask[:, :11], hz)
        out.update(
            hayalet_hucum_saha_disi=hh_din["saha_disi"],
            hayalet_hucum_hiz_p99=hh_din["hiz_p99"],
            hayalet_hucum_ivme_asim=hh_din["ivme_asim"],
            hayalet_hucum_ters_yon_180=hh_din["ters_yon_180"],
        )
    return out


# ---------------------------------------------------------------- Modeller & ön uç
def modelleri_yukle(kat: str = VARS_KAT, cihaz: str = "cuda", transformer_dahil: bool = True):
    """Dondurulan `r1b_df_l0.04` (kısa hücum doldurma) + `d3_v` difüzyon (+ isteğe bağlı Transformer) yükler."""
    ortak, ko = yukle(MOD / ORTAK_YOL.format(kat=kat), HayaletDifuzyon, cihaz)
    ortak.S, ortak.saha_izdusum = S_ADIM, True
    ortak.eval()
    sab_o = Sablon(np.array(ko["sablon"]["hucum"]), np.array(ko["sablon"]["savunma"]))
    mod = {}
    for kisa, _, sinif, yol in aglar([0]):
        if kisa == "Transformer" and not transformer_dahil:
            continue
        m, ka = yukle(MOD / yol.format(kat=kat), sinif, cihaz)
        assert np.allclose(sablon_al(ka).hucum, sab_o.hucum), (kisa, "şablon farklı")
        mod[kisa] = m.eval()
    return (ortak, mod["Difüzyon"], mod.get("Transformer")), sab_o


def onuc_calistir_veya_yukle(
    video: Path,
    onbellek_yol: Path | None = None,
    *,
    kalib_adim: int = VARS_KALIB_ADIM,
    cihaz: str = "cuda",
    yeniden: bool = False,
    ilerleme_cb=None,
) -> vo.OnucSonuc:
    """Önbellek varsa yükler, yoksa `VideoOnUc`'u doğrudan MP4 üzerinde çalıştırıp önbelleğe kaydeder."""
    if onbellek_yol is not None and onbellek_yol.exists() and not yeniden:
        return vo.onuc_yukle(onbellek_yol)
    ayar = vo.OnucAyar(kalib_adim=kalib_adim, cihaz=cihaz, modelleri_tut=True)
    onuc = vo.VideoOnUc(ayar)
    try:
        sonuc = onuc.isle(video, klip_id=video.stem, ilerleme_cb=ilerleme_cb)
    finally:
        onuc.bosalt()
    if onbellek_yol is not None:
        vo.onuc_kaydet(onbellek_yol, sonuc)
    return sonuc


def _ham_mac_fpsli(tablo: pd.DataFrame, n_kare: int, klip_ad: str, fps: float):
    """`gsr.ham_mac` sarmalayıcısı: 25 fps dışındaki videoları da doğru zaman ekseninde 10 Hz'e örnekler."""
    if abs(fps - gsr.FPS) <= 1e-3:
        return gsr.ham_mac(tablo, n_kare, klip_ad, hz=gsr_on.HZ)
    ham = gsr.ham_mac(tablo, n_kare, klip_ad, hz=None)
    ham.fps = float(fps)
    ham.t = np.arange(n_kare, dtype=np.float64) / float(fps)
    return yeniden_ornekle(ham, gsr_on.HZ)


def parca_isle_v7(
    a: int,
    b: int,
    sonuc: vo.OnucSonuc,
    sb,
    *,
    klip_ad: str,
    top_ara_s: float = VARS_TOP_BOSLUK_S,
    suzgec: float = VARS_SUZGEC,
    suzgec_hz: float = VARS_SUZGEC_HZ,
    top_suz_etkin: bool = True,
    yon_kilitle: bool = True,
    min_temas_kare: int = VARS_MIN_TEMAS_KARE,
    min_sahip_pay: float = VARS_MIN_SAHIP_PAY,
) -> tuple[dict | None, dict, dict, object, dict]:
    """Tek kesintisiz geniş açı parçasını `[a, b)` V7 ön işlemesinden geçirir."""
    tablo = sonuc.tablo
    k = (tablo["kare"] >= a) & (tablo["kare"] < b)
    sub = tablo[k].assign(kare=tablo["kare"][k] - a)
    tp = sub[sub["rol"] == "top"].copy()
    oy = sub[sub["rol"] != "top"].copy()
    # V7.3: top_suz için ham top satırları (saha_pay=3.0) korunur; oyuncular tablo_temizle'den geçer
    oy, oy_saha_disi = gsr_on.tablo_temizle(oy)
    oy = gsr_on.iz_normalle(oy)
    oy, n_birles = gsr_on.iz_birlestir(oy, fps=sonuc.fps)
    n_atilan = 0
    if suzgec > 0.0:
        if abs(sonuc.fps - gsr.FPS) <= 1e-3:
            oy, n_atilan = gsr_on.sicrama_suz_hz(oy, suzgec, suzgec_hz)
        else:
            oy, n_atilan = gsr_on.sicrama_suz(oy, suzgec, fps=sonuc.fps)

    ham = _ham_mac_fpsli(pd.concat([oy, tp], ignore_index=True), b - a, klip_ad, sonuc.fps)
    top_ara_maks = int(round(top_ara_s * gsr_on.HZ))
    if min_sahip_pay > 0.0:
        # `video_giris.parca_pencere_hazirla` ile birebir aynı 3 adım + `min_sahip_pay`
        top = gsr_on.top_hazirla(ham, ara_maks=top_ara_maks, top_suz_etkin=top_suz_etkin)
        liste_ham = gsr_on.pencere_listesi(
            ham,
            top,
            yon_kilitle=yon_kilitle,
            min_temas_kare=min_temas_kare,
            sadece_gozlenen_top=top_suz_etkin,
            min_sahip_pay=min_sahip_pay,
        )
        liste = vg.pencere_ele(liste_ham, top, gsr_on.PENCERE)
    else:
        top, liste = vg.parca_pencere_hazirla(
            ham,
            top_ara_maks=top_ara_maks,
            pencere=gsr_on.PENCERE,
            top_suz_etkin=top_suz_etkin,
            yon_kilitle=yon_kilitle,
            min_temas_kare=min_temas_kare,
        )

    suz_rapor = top.get("top_suz_rapor", {})
    top_ham_oran = float(np.isfinite(ham.top[:, 0]).mean()) if len(ham.top) else 0.0
    top_suz_oran = float((top["kod"] == 0).mean()) if len(top["kod"]) else 0.0
    top_dold_oran = float(np.isfinite(top["xy"][:, 0]).mean()) if len(top["xy"]) else 0.0
    st = dict(
        oyuncu_saha_disi_atilan=int(oy_saha_disi),
        iz_birlesen=int(n_birles),
        suzgec_atilan=int(n_atilan),
        top_tespit=int(len(tp)),
        top_ham_kapsam=top_ham_oran,
        top_suz_kapsam=top_suz_oran,
        top_kapsam=top_dold_oran,
        top_suz_atilan=int(suz_rapor.get("toplam_atilan", 0)),
        top_suz_saha=int(suz_rapor.get("saha_disi_atilan", 0)),
        top_suz_hiz=int(suz_rapor.get("hiz_atilan", 0)),
        top_suz_yalitik=int(suz_rapor.get("yalitik_atilan", 0)),
        aday_pencere=int(liste["n_aday"]),
        elenen_topsuz=int(liste["elenen_topsuz"]),
        elenen_sahipsiz=int(liste["elenen_sahipsiz"]),
        elenen_kararsiz_sahip=int(liste.get("elenen_kararsiz_sahip", 0)),
        duzeltilen_kararsiz_sahip=int(liste.get("duzeltilen_kararsiz_sahip", 0)),
        elenen_top_eksik=int(liste["elenen_top_eksik"]),
        takim0_sol=bool(liste["takim0_sol"]),
        yon_yontemi=str(liste["yon_yontemi"]),
        yon_guven=float(liste.get("yon_guven", np.nan)),
        pencere=len(liste["baslar"]),
    )
    if not liste["baslar"]:
        return None, top, liste, ham, st
    of, ist = gsr_on.pencere_uret(ham, top, liste, sb, klip_ad, "v7")
    st["kirpilan_iz"] = int(ist["kirpilan_iz"])
    st["hucum_gozlenen"] = float(ist["hucum_gozlenen"])
    st["savunma_gozlenen"] = float(ist["savunma_gozlenen"])
    return of, top, liste, ham, st


def bolum_uret_v7(
    idx: list[int],
    y_tum: dict,
    of: dict,
    u: dict,
    modeller,
    cihaz: str,
    tohum: int,
    eski: np.ndarray,
    bos: np.ndarray,
    ad_mac: str,
    t0_s: float,
) -> tuple[dict, dict]:
    """Bölümün pencerelerinde `r1b kisa` hücum doldurma + hayalet üretimi + Macar örtüşme hizalaması + Hann birleştirme."""
    ortak, dif, tr = modeller
    W = len(idx)
    y = {a: v[idx] for a, v in y_tum.items()}
    hk, uh, hay_d, hay_t = [], [], [], []
    for c in range(0, W, PARCA_PENCERE):
        yc = {a: v[c:c + PARCA_PENCERE] for a, v in y.items()}
        h, ur = hucum_uret(ortak, yc, K_ORNEK, tohum, cihaz)
        hk.append(h)
        uh.append(ur)
        hay_d.append(uret_k(dif, yc, h, cihaz).mean(1))
        if tr is not None:
            hay_t.append(uret_k(tr, yc, h, cihaz).mean(1))
    hk_t = torch.cat(hk).numpy()
    uh_t = torch.cat(uh).numpy()
    hay_d_w = torch.cat(hay_d).numpy()
    hay_t_w = torch.cat(hay_t).numpy() if tr is not None else hay_d_w

    bil = (y["gorunur"][..., :N_TAKIM] & y["mask"][..., :N_TAKIM]).numpy()
    gen_w = uh_t[:, None, :] & ~bil & y["mask"][..., :N_TAKIM].numpy()

    pa = yuva_hizala(np.stack([u["pos"][s * L:(s + 1) * L, :N_TAKIM] for s in idx]), adim=gsr_on.ADIM)
    pd_ = yuva_hizala(np.stack([u["pos"][s * L:(s + 1) * L, N_TAKIM:TOP] for s in idx]), adim=gsr_on.ADIM)

    d_s, res = bolum_paketle(of, u, idx, pa, pd_, hay_d_w, hay_t_w, ad_mac, hk_t.mean(1), gen_w)
    # `bolum_paketle` seg_oyuncu'yu kat şablonuna (`eski`/`bos`) çevirmediğinden burada düzelt.
    s0 = idx[0]
    so_kat = of["seg_oyuncu"][s0][eski[s0 * L, :2 * N_TAKIM]]
    so_kat = np.where(bos[s0 * L, :2 * N_TAKIM], -1, so_kat)
    d_s["seg_oyuncu"] = np.concatenate([so_kat[:N_TAKIM][pa[0]], so_kat[N_TAKIM:TOP][pd_[0]]])[None]
    d_s["t"] = d_s["t"] + t0_s
    if tr is None:
        res["hayalet_tr"] = None

    kimlik = np.arange(N_TAKIM)
    res["yuva_takas_hucum"] = int(sum(not np.array_equal(p, kimlik) for p in pa))
    res["yuva_takas_savunma"] = int(sum(not np.array_equal(p, kimlik) for p in pd_))
    return d_s, res


# ---------------------------------------------------------------- Uçtan uca akış
def video_isle_v7(
    video: Path,
    ad: str,
    *,
    onbellek_yol: Path | None = None,
    sahne_dizin: Path = SAHNE_DIZIN,
    harita_dizin: Path = HARITA_DIZIN,
    ozet_csv: Path | None = None,
    kat: str = VARS_KAT,
    cihaz: str = "cuda",
    tohum: int = VARS_TOHUM,
    kalib_adim: int = VARS_KALIB_ADIM,
    suzgec: float = VARS_SUZGEC,
    suzgec_hz: float = VARS_SUZGEC_HZ,
    top_bosluk_s: float = VARS_TOP_BOSLUK_S,
    hucum_esik: float = VARS_HUCUM_ESIK,
    min_temas_kare: int = VARS_MIN_TEMAS_KARE,
    min_sahip_pay: float = VARS_MIN_SAHIP_PAY,
    top_suz_etkin: bool = True,
    yon_kilitle: bool = True,
    harita: int = VARS_HARITA,
    kenar: int = VARS_KENAR,
    transformer_dahil: bool = True,
    yeniden: bool = False,
    ilerleme_cb=None,
) -> dict:
    """Herhangi bir yerel MP4 videosunu V7 ön ucu + `r1b kisa` + `d3_v` ile `sahne3d` JSON (+ mini harita) çıktısına çevirir."""
    t0 = time.time()
    video = Path(video)
    if onbellek_yol is None:
        onbellek_yol = ONUC_ONBELLEK / f"{video.stem}_onuc.npz"
    if ozet_csv is None:
        ozet_csv = SONUC / f"video_v7_{ad}_ozet.csv"

    onbellek_kullanildi = onbellek_yol.exists() and not yeniden
    sonuc = onuc_calistir_veya_yukle(
        video, onbellek_yol, kalib_adim=kalib_adim, cihaz=cihaz, yeniden=yeniden, ilerleme_cb=ilerleme_cb
    )
    kesmeler = vg.kesme_kareleri(video, fps=sonuc.fps)
    oz = kare_ozellikleri_onuc(sonuc)
    neden = vg.genis_aci_neden(oz)
    par = vg.parcala(neden, kesmeler, min_kare=int(round(5.0 * sonuc.fps)))
    par = par.assign(bas_s=(par.bas / sonuc.fps).round(2), sure_s=((par.bit - par.bas) / sonuc.fps).round(2))
    par["parca"] = np.where(par.tur == "parca", np.cumsum(par.tur == "parca"), 0)

    genis_oran = float((neden == "").mean()) if len(neden) else 0.0
    print(
        f"{video.name}: {sonuc.n_kare} kare ({sonuc.fps:.2f} fps, {sonuc.n_kare / sonuc.fps:.1f} s), "
        f"{len(kesmeler)} kesme, kalib_ok {sonuc.kalib_ok.mean():.1%}, geniş açı {genis_oran:.1%}, "
        f"parça {int((par.tur == 'parca').sum())}, kısa {int((par.tur == 'kisa').sum())}, "
        f"atılan {int((par.tur == 'atildi').sum())}, önbellek={onbellek_kullanildi}",
        flush=True,
    )

    mod_cihaz = cihaz if (cihaz != "cuda" or torch.cuda.is_available()) else "cpu"
    modeller, sab_o = modelleri_yukle(kat=kat, cihaz=mod_cihaz, transformer_dahil=transformer_dahil)
    sb = gsr_on.sablon_bilgi()

    parca_rapor, ozet, sahneler = [], [], []
    for _, p in par.iterrows():
        r = dict(
            parca=int(p.parca), bas_kare=int(p.bas), bit_kare=int(p.bit),
            bas_s=float(p.bas_s), sure_s=float(p.sure_s), tur=str(p.tur), neden=str(p.neden),
        )
        parca_rapor.append(r)
        if p.tur != "parca":
            continue
        klip_ad = f"video_v7_{ad}_p{int(p.parca):02d}"
        of, top, liste, ham, st = parca_isle_v7(
            int(p.bas), int(p.bit), sonuc, sb,
            klip_ad=klip_ad, top_ara_s=top_bosluk_s, suzgec=suzgec, suzgec_hz=suzgec_hz,
            top_suz_etkin=top_suz_etkin, yon_kilitle=yon_kilitle,
            min_temas_kare=min_temas_kare, min_sahip_pay=min_sahip_pay,
        )
        r.update(st)
        print(
            f"  [parça {int(p.parca):02d}] {p.bas_s:.1f}-{p.bas_s + p.sure_s:.1f} s: "
            f"top ham={st['top_ham_kapsam']:.1%} süz={st['top_suz_kapsam']:.1%} dold={st['top_kapsam']:.1%} "
            f"(atılan={st['top_suz_atilan']}), pencere={st['pencere']}/{st['aday_pencere']} "
            f"(topsuz={st['elenen_topsuz']}, sahipsiz={st['elenen_sahipsiz']}, "
            f"kararsız_at={st['elenen_kararsiz_sahip']}, kararsız_duz={st['duzeltilen_kararsiz_sahip']}, "
            f"top_eksik={st['elenen_top_eksik']}), yön={st['yon_yontemi']} "
            f"(takim0_sol={st['takim0_sol']}, güven={st['yon_guven']:.2f})",
            flush=True,
        )
        if of is None:
            r["neden"] = "pencere_yok"
            continue

        eski, bos = kat_haritasi(of, sab_o)
        r["kat_bos_yuva"] = int(bos.sum())
        y_tum, _ = video_yigini(of, eski, bos, KODLAR["kisa"])
        u = uygula(of, eski, bos)
        oran = of["gorunur"][:, :N_TAKIM].reshape(len(liste["baslar"]), L, N_TAKIM).mean((1, 2))
        uygun = oran > hucum_esik
        bolumler = vg.boluklere_ayir(liste["baslar"], liste["hucum"], uygun, gsr_on.ADIM)
        r.update(
            hayaletli_pencere=int(uygun.sum()),
            hayaletsiz_pencere=int((~uygun).sum()),
            bolum=len(bolumler),
            hucum_gozlenen_medyan=float(np.median(oran)),
        )
        if not bolumler:
            r["neden"] = "hucum_gozlenen_orani_dusuk"
            continue

        for bi, idx in enumerate(bolumler, 1):
            t0_s = float(p.bas / sonuc.fps)
            ad_json = f"video_v7_{ad}_p{int(p.parca):02d}_b{bi}"
            d_s, res = bolum_uret_v7(
                idx, y_tum, of, u, modeller, mod_cihaz, tohum, eski, bos, f"video_v7_{ad}", t0_s
            )
            js = aktar(d_s, 0, res["hayalet"], res["hucum"], res["uretilen"], kenar=kenar)
            if res["hayalet_tr"] is not None:
                js["hayalet_transformer"] = aktar(d_s, 0, res["hayalet_tr"], kenar=kenar)["hayalet"]
            js["video"] = dict(
                ad=ad, kaynak=video.name, on_uc="v7_pnlcalib_yolo_botsort_siglip",
                parca=int(p.parca), bolum=bi,
                bas_kare=int(round(p.bas + liste["baslar"][idx[0]] * (sonuc.fps / gsr_on.HZ))),
                kat=kat, hucum_takim=int(liste["hucum"][idx[0]]),
                takim0_sol=bool(liste["takim0_sol"]), yon_yontemi=str(liste["yon_yontemi"]),
                pencere=len(idx), kalib_adim=kalib_adim, suzgec=suzgec,
                min_temas_kare=min_temas_kare, min_sahip_pay=min_sahip_pay,
            )
            kal = sahne_kalite_olcutleri(js)
            sahne_dizin.mkdir(parents=True, exist_ok=True)
            yol_js = sahne_dizin / f"{ad_json}.json"
            yol_js.write_text(json.dumps(js, separators=(",", ":")), encoding="utf-8")
            sahneler.append(yol_js)

            o = dict(
                bolum_id=ad_json, parca=int(p.parca), bolum=bi,
                bas_s=round(float(d_s["t"][kenar] if kenar < len(d_s["t"]) else d_s["t"][0]), 2),
                pencere=len(idx),
                hucum_takim=int(liste["hucum"][idx[0]]),
                takim0_sol=bool(liste["takim0_sol"]),
                yon_yontemi=str(liste["yon_yontemi"]),
                yon_guven=round(float(st["yon_guven"]), 4),
                hucum_gozlenen_oran=round(float(oran[idx].mean()), 4),
                top_ham_kapsam=round(float(st["top_ham_kapsam"]), 4),
                top_suz_kapsam=round(float(st["top_suz_kapsam"]), 4),
                top_kapsam=round(float(st["top_kapsam"]), 4),
                yuva_takas_hucum=res["yuva_takas_hucum"],
                yuva_takas_savunma=res["yuva_takas_savunma"],
                json=str(yol_js.relative_to(KOK)) if yol_js.is_relative_to(KOK) else str(yol_js),
                harita="",
                **kal,
                _n=res["n"], _d=d_s, _res=res,
            )
            ozet.append(o)
            print(
                f"  -> {ad_json}: {kal['sure_s']:.1f} s ({len(idx)} pencere), "
                f"hücum_göz={oran[idx].mean():.2f}, doğrulama={'OK' if kal['dogrula_ok'] else 'HATA'}, "
                f"saha_dışı_oy={kal['saha_disi_oyuncu']:.3f}, top_max={kal['top_max_hiz_mps']:.1f} m/s, "
                f"ivme_aşım oy={kal['oyuncu_ivme_asim']:.3f} hay={kal['hayalet_ivme_asim']:.3f}, "
                f"takas=({res['yuva_takas_hucum']}/{res['yuva_takas_savunma']})",
                flush=True,
            )

    # Mini haritalar: en uzun / en yüksek kaliteli `harita` bölüm
    haritalar = []
    sirali_h = sorted(ozet, key=lambda x: (-x["_n"], -x["hucum_gozlenen_oran"]))[:max(0, int(harita))]
    for o in sirali_h:
        res, d_s = o["_res"], o["_d"]
        sl = slice(kenar, res["n"] - kenar) if kenar and 2 * kenar < res["n"] else slice(None)
        d_ciz = dict(
            d_s, pos=d_s["pos"][sl], mask=d_s["mask"][sl], gorunur=d_s["gorunur"][sl],
            top_z=d_s["top_z"][sl], rol=d_s["rol"][sl], segment_id=d_s["segment_id"][sl],
            t=d_s["t"][sl], period=d_s["period"][sl],
        )
        h22 = np.concatenate([res["hucum"][sl], res["hayalet"][sl]], axis=1)
        ur22 = np.concatenate([res["uretilen"][sl], np.ones((len(h22), N_TAKIM), bool)], axis=1)
        yazilan = ciz(d_ciz, 0, harita_dizin / o["bolum_id"], hayalet=res["hayalet"][sl], ortak=(h22, ur22))
        mp4 = next((Path(y) for y in yazilan if Path(y).suffix == ".mp4"), Path(yazilan[0]))
        o["harita"] = str(mp4.relative_to(KOK)) if mp4.is_relative_to(KOK) else str(mp4)
        haritalar.extend(Path(y) for y in yazilan)
        print(f"  [harita] {o['bolum_id']} -> {', '.join(Path(y).name for y in yazilan)}", flush=True)

    for o in ozet:
        for k_ in ("_n", "_d", "_res"):
            o.pop(k_, None)

    ozet_csv.parent.mkdir(parents=True, exist_ok=True)
    df_ozet = pd.DataFrame(ozet)
    if not df_ozet.empty:
        df_ozet.round(4).to_csv(ozet_csv, index=False)
    else:
        ozet_csv.write_text("", encoding="utf-8")
    print(f"Özet CSV: {ozet_csv} ({len(ozet)} bölüm); toplam {time.time() - t0:.1f} s", flush=True)

    return dict(
        video=video,
        onbellek=onbellek_yol,
        onuc_sure_ozet=sonuc.sure_ozet,
        kalib_ozet=sonuc.meta.get("kalib_ozet", {}),
        kalib_ok_oran=float(sonuc.kalib_ok.mean()) if sonuc.n_kare else 0.0,
        genis_aci_oran=genis_oran,
        n_kesme=len(kesmeler),
        parcalar=parca_rapor,
        ozet=ozet,
        sahneler=sahneler,
        haritalar=haritalar,
    )


def main():
    ap = argparse.ArgumentParser(description="Video girişi V7.6: yerel MP4 -> sahne3d JSON + 2D mini harita")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--ad", required=True, help="Çıktı öneki (ör. trt -> video_v7_trt_*.json)")
    ap.add_argument("--onbellek", type=Path, default=None, help="OnucSonuc .npz önbellek yolu")
    ap.add_argument("--yeniden", action="store_true", help="Mevcut önbelleği yoksayıp ön ucu yeniden çalıştır")
    ap.add_argument("--kat", default=VARS_KAT, help="Tüm modeller için IDSSE katı")
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tohum", type=int, default=VARS_TOHUM)
    ap.add_argument("--kalib-adim", type=int, default=VARS_KALIB_ADIM)
    ap.add_argument("--suzgec", type=float, default=VARS_SUZGEC)
    ap.add_argument("--top-bosluk-s", type=float, default=VARS_TOP_BOSLUK_S)
    ap.add_argument("--hucum-esik", type=float, default=VARS_HUCUM_ESIK)
    ap.add_argument("--min-temas-kare", type=int, default=VARS_MIN_TEMAS_KARE)
    ap.add_argument("--min-sahip-pay", type=float, default=VARS_MIN_SAHIP_PAY)
    ap.add_argument("--harita", type=int, default=VARS_HARITA, help="Mini harita üretilecek en uzun bölüm sayısı")
    ap.add_argument("--kenar", type=int, default=VARS_KENAR)
    ap.add_argument("--transformer-yok", action="store_true", help="Transformer hayalet çıktısını atla")
    ap.add_argument("--ozet-csv", type=Path, default=None)
    a = ap.parse_args()

    video_isle_v7(
        a.video,
        a.ad,
        onbellek_yol=a.onbellek,
        ozet_csv=a.ozet_csv,
        kat=a.kat,
        cihaz=a.cihaz,
        tohum=a.tohum,
        kalib_adim=a.kalib_adim,
        suzgec=a.suzgec,
        top_bosluk_s=a.top_bosluk_s,
        hucum_esik=a.hucum_esik,
        min_temas_kare=a.min_temas_kare,
        min_sahip_pay=a.min_sahip_pay,
        harita=a.harita,
        kenar=a.kenar,
        transformer_dahil=not a.transformer_yok,
        yeniden=a.yeniden,
    )


if __name__ == "__main__":
    betik_calistir(main)
