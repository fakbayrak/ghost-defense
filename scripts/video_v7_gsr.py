"""Video girişi V7: GSR dev/test uçtan uca ön uç, işleme ve V4-uyumlu değerlendirme.

Aşamalar (`--asama`):
  - `onuc`: Yerel RTX 5070 `VideoOnUc` (çift YOLO + BoT-SORT + PnLCalib + SigLIP) ile 25 Hz ham çıktıları
    `data/processed/gsr/v7_onuc/<klip>.npz` olarak kaydeder. Tek `VideoOnUc` örneği (`modelleri_tut=True`)
    tüm klipler boyunca yeniden kullanılır; `--devam` mevcut `.npz` dosyalarını atlar.
  - `isle`: `v7_onuc` çıktısını V3/V7 ön işleme hattından geçirip iki ayrı klasöre yazar:
      * `data/processed/gsr/v7_video/<klip>.npz`: etiket topu + V7 oyuncuları (V4 ile elma-elma kıyas)
      * `data/processed/gsr/v7_video_tam/<klip>.npz`: V7 topu + V7.3 `top_suz` + `hucum_yonu_parca` yön kilidi
    ve klip başı konum/takip/kalibrasyon/top/yön/sahip metriklerini `video_v7_<bolme>_konum.csv` dosyasına yazar.
    (Mevcut `data/processed/gsr/{etiket,video}/` dosyalarına ASLA dokunmaz.)
  - `degerlendir`: `video_degerlendir.py` ve `video_model_doldur.py` protokolünü birebir yeniden kullanarak
    7 kat × 3 tohum, kurulum A, Difüzyon `d3_v` (`K=20`) + Transformer ve `r1b_df_l0.04` `kisa` model doldurma
    ile `etiket`, `v7_sablon`, `v7_model_kisa` ve ortak pencerelerde `v7_tam_kisa` sonuçlarını
    `outputs/sonuclar/video_v7_<bolme>.csv` dosyasına yazar.
  - `hepsi`: sırasıyla `onuc` → `isle` → `degerlendir`.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghostdef import gercekcilik
from ghostdef.data import gsr, gsr_on, video_giris as vg, video_onuc as vo
from ghostdef.data.ortak_format import N_TAKIM, TOP, kontrol
from ghostdef.data.pencere import GECMIS
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, yukle
from ghostdef.metrikler import ade, fde, ort_ade
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from sifir_atis import MOD, sablon_al
from video_degerlendir import (
    DEV,
    GSR,
    L,
    SONUC,
    aglar,
    grup_maskeleri,
    hayalet_farki,
    kat_haritasi,
    ozet,
    satirlar,
    uret,
    uret_k,
    uygula,
    yigin,
)
from video_model_doldur import K_ORNEK, KODLAR, ORTAK_YOL, S_ADIM, hucum_uret, video_yigini

KOK = Path(__file__).resolve().parents[1]
HAM_GSR_KARELER = gsr.KOK / "kareler"
VARS_ONUC = GSR / "v7_onuc"
VARS_VIDEO = GSR / "v7_video"
VARS_TAM = GSR / "v7_video_tam"
VARS_ETIKET_ZIP = gsr.KOK / "valid_etiket.zip"
VARS_GSR_ZIP = gsr.KOK / "valid.zip"

# V7.4 dev (021, 022, 023) ablasyonu ile dondurulan varsayılanlar (2026-12-20)
VARS_KALIB_ADIM = 5    # k10'da 021 p90 +0,121 m, 022 kalib_ok %97,3 ve esl -2,2 puan
VARS_SUZGEC = 0.0      # 12 m/s @25Hz esl -2,0 puan / -276 satir; medyan kazanci yalniz 0,005 m
VARS_SUZGEC_HZ = 25.0
VARS_MIN_TEMAS_KARE = 3

KISA_KODLAR = KODLAR["kisa"]  # (0, 1, 2)


# ---------------------------------------------------------------- Klip listesi & kaynak
def klip_listesi_sec(bolme: str, etiket_zip: Path, secili: list[str] | None = None) -> list[str]:
    """`dev` = 021/022/023; `test` = V4 test setindeki 54 klip (`video/` − DEV; yoksa `etiket_zip` − DEV − 096)."""
    if secili:
        return [str(k).zfill(3) if str(k).isdigit() else str(k) for k in secili]
    if bolme == "dev":
        return sorted(DEV)
    v4_dir = GSR / "video"
    if v4_dir.exists():
        aday = sorted(p.stem for p in v4_dir.glob("*.npz") if p.stem not in DEV)
        if aday:
            return aday
    with zipfile.ZipFile(etiket_zip) as ze:
        tum = sorted(
            p.split("/")[0].replace("SNGS-", "")
            for p in ze.namelist()
            if p.endswith("Labels-GameState.json") and p.startswith("SNGS-")
        )
    return [k for k in tum if k not in DEV and k != "096"]


@contextmanager
def gsr_kare_kaynagi(klip: str, gsr_zip: Path):
    """Önce yerel `data/raw/gsr/kareler/SNGS-<klip>/img1`, yoksa `valid.zip` içinden geçici dizine çıkarır."""
    yerel = HAM_GSR_KARELER / f"SNGS-{klip}" / "img1"
    if yerel.is_dir():
        yield yerel
        return
    if not gsr_zip.exists():
        raise FileNotFoundError(
            f"SNGS-{klip} kareleri bulunamadı: {yerel} yok ve {gsr_zip} mevcut değil."
        )
    gecici = Path(tempfile.mkdtemp(prefix=f"gsr_v7_{klip}_"))
    try:
        hedef_onek = f"SNGS-{klip}/img1/"
        with zipfile.ZipFile(gsr_zip) as zf:
            uyeler = [
                n for n in zf.namelist()
                if (n.startswith(hedef_onek) or f"/{hedef_onek}" in n)
                and not n.endswith("/")
            ]
            if not uyeler:
                raise FileNotFoundError(f"{gsr_zip} içinde SNGS-{klip}/img1/ bulunamadı.")
            for uye in uyeler:
                ad = Path(uye).name
                with zf.open(uye) as src, open(gecici / ad, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        yield gecici
    finally:
        shutil.rmtree(gecici, ignore_errors=True)


# ---------------------------------------------------------------- Yardımcı metrikler
def takim_esle_etikete(etiket: pd.DataFrame, tahmin: pd.DataFrame, esik: float = 5.0) -> tuple[pd.DataFrame, bool]:
    """V7 `0/1` takım kimliğini etiketin `0/1` sözleşmesine hizalar → (hizalı_tahmin, ters_mi).

    Hem düz `(0→0, 1→1)` hem ters `(0→1, 1→0)` eşlemesini saha oyuncuları + kaleci üzerinde ölçer;
    daha fazla eşleşme veren yönü seçer. Top ve `takim == -1` satırlarına dokunmaz.
    """
    oy_t = tahmin[tahmin.rol != "top"]
    if oy_t.empty:
        return tahmin.copy(), False
    _, n_duz, _ = gsr.konum_hatasi(etiket, oy_t, esik=esik)
    ters = oy_t.copy()
    m = ters["takim"].isin([0, 1])
    ters.loc[m, "takim"] = 1 - ters.loc[m, "takim"]
    _, n_ters, _ = gsr.konum_hatasi(etiket, ters, esik=esik)
    if n_ters > n_duz:
        out = tahmin.copy()
        mt = (out["rol"] != "top") & out["takim"].isin([0, 1])
        out.loc[mt, "takim"] = 1 - out.loc[mt, "takim"]
        return out, True
    return tahmin.copy(), False


def top_hatasi_olc(et_tablo: pd.DataFrame, tah_tablo: pd.DataFrame) -> dict:
    """25 Hz etiket topu ile V7 topu arasındaki kapsama ve mesafe hatasını (m) ölçer."""
    et_top = et_tablo[et_tablo.rol == "top"].drop_duplicates("kare")[["kare", "x", "y"]]
    th_top = tah_tablo[tah_tablo.rol == "top"].drop_duplicates("kare")[["kare", "x", "y"]]
    n_et = len(et_top)
    n_th = len(th_top)
    bir = et_top.merge(th_top, on="kare", suffixes=("_e", "_t"))
    if len(bir) > 0:
        d = np.hypot(bir.x_t.to_numpy() - bir.x_e.to_numpy(), bir.y_t.to_numpy() - bir.y_e.to_numpy())
        med, p90 = float(np.median(d)), float(np.percentile(d, 90))
    else:
        med, p90 = float("nan"), float("nan")
    return dict(
        top_etiket_kare_25hz=int(n_et),
        top_tahmin_kare_25hz=int(n_th),
        top_ortak_kare_25hz=int(len(bir)),
        top_kapsama_25hz=float(len(bir) / max(n_et, 1)),
        top_medyan_m_25hz=med,
        top_p90_m_25hz=p90,
    )


def top_dizi_hatasi(et_xy: np.ndarray, tah_xy: np.ndarray) -> dict:
    """Aynı frekanslı (ör. 10 Hz) `[T, 2]` etiket ve tahmin top dizilerinin kapsama ve hata özeti."""
    ok_e = np.isfinite(et_xy[:, 0]) & np.isfinite(et_xy[:, 1])
    ok_t = np.isfinite(tah_xy[:, 0]) & np.isfinite(tah_xy[:, 1])
    ortak = ok_e & ok_t
    if ortak.any():
        d = np.linalg.norm(tah_xy[ortak] - et_xy[ortak], axis=1)
        med, p90 = float(np.median(d)), float(np.percentile(d, 90))
    else:
        med, p90 = float("nan"), float("nan")
    return dict(
        kapsama=float(ortak.sum() / max(int(ok_e.sum()), 1)),
        ham_kapsama=float(ok_t.sum() / max(len(tah_xy), 1)),
        ortak_kare=int(ortak.sum()),
        medyan_m=med,
        p90_m=p90,
    )


def _takim_eslesme_orani(et_oy: pd.DataFrame, tah_oy: pd.DataFrame, esik: float = 5.0) -> float:
    """Takımdan bağımsız eşleşen çiftlerin kaçında takım etiketi tutuyor (ters/düz hizalamadan sonra)."""
    if et_oy.empty or tah_oy.empty:
        return float("nan")
    tg = {k: g for k, g in tah_oy.groupby("kare")}
    dogru, toplam = 0, 0
    for k, ge in et_oy.groupby("kare"):
        gt = tg.get(k)
        if gt is None or gt.empty:
            continue
        from scipy.optimize import linear_sum_assignment

        m = np.linalg.norm(ge[["x", "y"]].to_numpy()[:, None] - gt[["x", "y"]].to_numpy()[None], axis=-1)
        i, j = linear_sum_assignment(m)
        ok = m[i, j] <= esik
        if ok.any():
            et_tk = ge["takim"].to_numpy()[i[ok]]
            th_tk = gt["takim"].to_numpy()[j[ok]]
            gec = (et_tk >= 0) & (th_tk >= 0)
            dogru += int((et_tk[gec] == th_tk[gec]).sum())
            toplam += int(gec.sum())
    return float(dogru / toplam) if toplam else float("nan")


# ---------------------------------------------------------------- Aşama 1: Ön uç
def asama_onuc(
    klipler: list[str],
    onuc_dizin: Path,
    gsr_zip: Path,
    *,
    kalib_adim: int = VARS_KALIB_ADIM,
    devam: bool = False,
) -> None:
    onuc_dizin.mkdir(parents=True, exist_ok=True)
    ayar = vo.OnucAyar(kalib_adim=kalib_adim, modelleri_tut=True)
    onuc = vo.VideoOnUc(ayar)
    try:
        for i, klip in enumerate(klipler, 1):
            cikti = onuc_dizin / f"{klip}.npz"
            if devam and cikti.exists():
                print(f"[onuc {i}/{len(klipler)}] {klip}: mevcut, atlandı ({cikti.name})", flush=True)
                continue
            with gsr_kare_kaynagi(klip, gsr_zip) as kaynak:
                sonuc = onuc.isle(kaynak, klip_id=klip)
                vo.onuc_kaydet(cikti, sonuc)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sz = sonuc.sure_ozet
            print(
                f"[onuc {i}/{len(klipler)}] {klip}: {sz['toplam_s']:.1f} s "
                f"({sz['efektif_fps']:.2f} fps, tespit={sz['tespit_s']:.1f}s, "
                f"takip={sz['takip_s']:.1f}s, kalib={sz['kalibrasyon_s']:.1f}s, "
                f"siglip={sz['siglip_s']:.1f}s, kalib_ok={int(sonuc.kalib_ok.sum())}/{sonuc.n_kare}, "
                f"VRAM={sz['tepe_vram_mb']:.0f} MB)",
                flush=True,
            )
    finally:
        onuc.bosalt()


# ---------------------------------------------------------------- Aşama 2: İşleme & Konum CSV
def _pencere_bas_kareleri(d: dict) -> np.ndarray:
    """Her segmentin 10 Hz başlangıç kare indisini döndürür (`round(t[0] * 10)`)."""
    sids = np.unique(d["segment_id"])
    t_all = d["t"]
    out = np.empty(len(sids), dtype=int)
    for i, s in enumerate(sids):
        k0 = int(np.flatnonzero(d["segment_id"] == s)[0])
        out[i] = int(round(float(t_all[k0]) * gsr_on.HZ))
    return out


def asama_isle(
    klipler: list[str],
    bolme: str,
    onuc_dizin: Path,
    video_dizin: Path,
    tam_dizin: Path,
    etiket_zip: Path,
    konum_csv: Path,
    *,
    suzgec: float = VARS_SUZGEC,
    suzgec_hz: float = VARS_SUZGEC_HZ,
    min_temas_kare: int = VARS_MIN_TEMAS_KARE,
    top_suz_etkin: bool = True,
    yon_kilitle: bool = True,
) -> pd.DataFrame:
    video_dizin.mkdir(parents=True, exist_ok=True)
    tam_dizin.mkdir(parents=True, exist_ok=True)
    sb = gsr_on.sablon_bilgi()
    satir_listesi: list[dict] = []

    with zipfile.ZipFile(etiket_zip) as ze:
        for klip in klipler:
            onuc_yol = onuc_dizin / f"{klip}.npz"
            if not onuc_yol.exists():
                raise FileNotFoundError(f"Ön uç çıktısı yok: {onuc_yol} (önce --asama onuc çalıştır)")
            sonuc = vo.onuc_yukle(onuc_yol)
            et_ham, n_et = gsr.etiket_tablosu(ze.read(f"SNGS-{klip}/Labels-GameState.json"))
            assert n_et == sonuc.n_kare, f"{klip}: kare sayısı {n_et} ≠ {sonuc.n_kare}"

            # Top hatası (ham 25 Hz, tablo_temizle öncesi)
            top25_ham = top_hatasi_olc(et_ham, sonuc.tablo)

            # Temizleme + takım hizalama (yalnız ölçüm ve etiket-topu kolu için)
            et_t, _ = gsr_on.tablo_temizle(et_ham)
            tah_t, dusen_t = gsr_on.tablo_temizle(sonuc.tablo)
            tah_hizali, ters_mi = takim_esle_etikete(et_t, tah_t)
            tah_oy_ham = gsr_on.iz_normalle(tah_hizali[tah_hizali.rol != "top"])
            tah_oy_b, n_birles = gsr_on.iz_birlestir(tah_oy_ham)
            n_atilan = 0
            if suzgec > 0:
                tah_oy_b, n_atilan = gsr_on.sicrama_suz_hz(tah_oy_b, suzgec, suzgec_hz)

            # Konum & kimlik ölçütleri (V4 gsr_konum_hatasi ve gsr_on.kimlik_olcut ile aynı tanım)
            h_once, n_es_once, n_et_nesne = gsr.konum_hatasi(et_ham, tah_oy_ham)
            h_sonra, n_es_sonra, _ = gsr.konum_hatasi(et_ham, tah_oy_b)
            ko_once = gsr_on.kimlik_olcut(et_t, tah_oy_ham)
            ko_sonra = gsr_on.kimlik_olcut(et_t, tah_oy_b)
            takim_uyum = _takim_eslesme_orani(et_t[et_t.rol != "top"], tah_oy_ham)

            # --- Kol 1: etiket topu + V7 oyuncuları (V4 ile birebir elma-elma kıyas) ---
            top_satir_et = et_t[et_t.rol == "top"]
            ham_e = gsr.ham_mac(et_t, n_et, f"gsr_{klip}_etiket")
            ham_v_et = gsr.ham_mac(pd.concat([tah_oy_b, top_satir_et], ignore_index=True), n_et, f"gsr_{klip}_v7")
            top_e = gsr_on.top_hazirla(ham_e)
            liste_e = gsr_on.pencere_listesi(ham_e, top_e)
            of_v, ist_v = gsr_on.pencere_uret(ham_v_et, top_e, liste_e, sb, klip, "v7")
            kt_v = kontrol(of_v)
            np.savez_compressed(video_dizin / f"{klip}.npz", **of_v)

            # --- Kol 2: tamamen V7 (V7 topu + V7.3 top_suz + yön kilidi + min_temas_kare) ---
            # Ham V7 takım kimliği kullanılır (etiket sızıntısı sıfır!)
            tah_tam_oy = gsr_on.iz_normalle(tah_t[tah_t.rol != "top"])
            tah_tam_oy, _ = gsr_on.iz_birlestir(tah_tam_oy)
            if suzgec > 0:
                tah_tam_oy, _ = gsr_on.sicrama_suz_hz(tah_tam_oy, suzgec, suzgec_hz)
            # top_suz için ham V7 top satırlarını (saha_pay=3.0'da top_suz zaten süzüyor) koru
            top_satir_v7 = sonuc.tablo[sonuc.tablo.rol == "top"]
            ham_v_tam = gsr.ham_mac(pd.concat([tah_tam_oy, top_satir_v7], ignore_index=True), n_et, f"gsr_{klip}_v7_tam")
            # 25 Hz top_suz ölçümü (bilgilendirici)
            top_25_dizi = np.full((n_et, 2), np.nan, dtype=np.float64)
            tp25 = top_satir_v7.drop_duplicates("kare")
            if not tp25.empty:
                top_25_dizi[tp25.kare.to_numpy(dtype=int)] = tp25[["x", "y"]].to_numpy(dtype=float)
            top_25_temiz, top25_suz_rapor = gsr_on.top_suz(top_25_dizi, fps=sonuc.fps)
            et_25_dizi = np.full((n_et, 2), np.nan, dtype=np.float64)
            ep25 = et_ham[et_ham.rol == "top"].drop_duplicates("kare")
            if not ep25.empty:
                et_25_dizi[ep25.kare.to_numpy(dtype=int)] = ep25[["x", "y"]].to_numpy(dtype=float)
            top25_suz_hata = top_dizi_hatasi(et_25_dizi, top_25_temiz)

            # 10 Hz V7.3 tam akış
            top_tam, liste_tam = vg.parca_pencere_hazirla(
                ham_v_tam,
                top_ara_maks=gsr_on.ARA_MAKS,
                pencere=gsr_on.PENCERE,
                top_suz_etkin=top_suz_etkin,
                yon_kilitle=yon_kilitle,
                min_temas_kare=min_temas_kare,
            )
            top10_suz_rapor = top_tam.get("top_suz_rapor", {})
            top10_ham_hata = top_dizi_hatasi(ham_e.top[:, :2], ham_v_tam.top[:, :2])
            top10_suz_hata = top_dizi_hatasi(ham_e.top[:, :2], np.where((top_tam["kod"] == 0)[:, None], top_tam["xy"], np.nan))
            top10_dold_hata = top_dizi_hatasi(ham_e.top[:, :2], top_tam["xy"])

            # Yön doğruluğu (takim_ters hesaba katılarak fiziksel yön aynı mı?)
            et_sol, et_yon_yontem = gsr_on.hucum_yonu(ham_e)
            v7_sol_bek = (not et_sol) if ters_mi else et_sol
            yon_dogru = bool(liste_tam["takim0_sol"] == v7_sol_bek)

            # Sahip uyumu % (ortak pencere başlangıçlarında)
            et_hucum_map = dict(zip(liste_e["baslar"], liste_e["hucum"]))
            ortak_bas = [b for b in liste_tam["baslar"] if b in et_hucum_map]
            sahip_dogru = 0
            for b, hv in zip(liste_tam["baslar"], liste_tam["hucum"]):
                if b in et_hucum_map:
                    hv_hiz = (1 - hv) if ters_mi else hv
                    if hv_hiz == et_hucum_map[b]:
                        sahip_dogru += 1
            sahip_uyum = float(sahip_dogru / len(ortak_bas)) if ortak_bas else float("nan")

            if liste_tam["baslar"]:
                of_tam, ist_tam = gsr_on.pencere_uret(ham_v_tam, top_tam, liste_tam, sb, klip, "v7_tam")
                np.savez_compressed(tam_dizin / f"{klip}.npz", **of_tam)
                tam_hucum_goz = ist_tam["hucum_gozlenen"]
            else:
                tam_yol = tam_dizin / f"{klip}.npz"
                if tam_yol.exists():
                    tam_yol.unlink()
                tam_hucum_goz = float("nan")

            sz = sonuc.sure_ozet
            kal_oz = sonuc.meta.get("kalib_ozet", {})
            sat = dict(
                klip=klip,
                bolum=bolme,
                sure_s=float(sz.get("toplam_s", np.nan)),
                tespit_s=float(sz.get("tespit_s", np.nan)),
                takip_s=float(sz.get("takip_s", np.nan)),
                kalibrasyon_s=float(sz.get("kalibrasyon_s", np.nan)),
                siglip_s=float(sz.get("siglip_s", np.nan)),
                efektif_fps=float(sz.get("efektif_fps", np.nan)),
                tepe_vram_mb=float(sz.get("tepe_vram_mb", np.nan)),
                kalib_adim=int(sonuc.meta.get("ayar", {}).get("kalib_adim", -1)),
                kalib_ok_oran=float(sonuc.kalib_ok.mean()),
                kalib_aykiri=int(kal_oz.get("aykiri_atilan", 0)),
                saha_disi_atilan=int(dusen_t),
                takim_ters=bool(ters_mi),
                takim_uyum=takim_uyum,
                etiket_nesne=int(n_et_nesne),
                eslesme_once=float(n_es_once / max(n_et_nesne, 1)),
                medyan_m_once=float(np.median(h_once)) if len(h_once) else float("nan"),
                p90_m_once=float(np.percentile(h_once, 90)) if len(h_once) else float("nan"),
                eslesme_sonra=float(n_es_sonra / max(n_et_nesne, 1)),
                medyan_m_sonra=float(np.median(h_sonra)) if len(h_sonra) else float("nan"),
                p90_m_sonra=float(np.percentile(h_sonra, 90)) if len(h_sonra) else float("nan"),
                suzgec_vmax=float(suzgec),
                suzgec_hz=float(suzgec_hz),
                suzgec_atilan=int(n_atilan),
                ham_iz=int(ko_once["iz"]),
                birlesik_iz=int(ko_sonra["iz"]),
                n_birlesen=int(n_birles),
                idf1_once=float(ko_once["idf1"]),
                idf1_sonra=float(ko_sonra["idf1"]),
                saflik_once=float(ko_once["saflik"]),
                saflik_sonra=float(ko_sonra["saflik"]),
                v7_hucum_gozlenen=float(ist_v["hucum_gozlenen"]),
                v7_hucum_ara=float(ist_v["hucum_ara"]),
                v7_hucum_ekstra=float(ist_v["hucum_ekstra"]),
                v7_hucum_sablon=float(ist_v["hucum_sablon"]),
                v7_hiz_asim=float(kt_v["oyuncu_hiz_asim_orani"]),
                v7_saha_disi=float(kt_v["saha_disi_orani"]),
                # Top 25 Hz
                top_kapsama_25hz=top25_ham["top_kapsama_25hz"],
                top_medyan_m_25hz=top25_ham["top_medyan_m_25hz"],
                top_p90_m_25hz=top25_ham["top_p90_m_25hz"],
                top_suz_atilan_25hz=int(top25_suz_rapor.get("toplam_atilan", 0)),
                top_suz_saha_25hz=int(top25_suz_rapor.get("saha_disi_atilan", 0)),
                top_suz_hiz_25hz=int(top25_suz_rapor.get("hiz_atilan", 0)),
                top_suz_yalitik_25hz=int(top25_suz_rapor.get("yalitik_atilan", 0)),
                top_suz_kapsama_25hz=top25_suz_hata["kapsama"],
                top_suz_medyan_m_25hz=top25_suz_hata["medyan_m"],
                top_suz_p90_m_25hz=top25_suz_hata["p90_m"],
                # Top 10 Hz
                top_kapsama_10hz_ham=top10_ham_hata["kapsama"],
                top_medyan_m_10hz_ham=top10_ham_hata["medyan_m"],
                top_p90_m_10hz_ham=top10_ham_hata["p90_m"],
                top_suz_atilan_10hz=int(top10_suz_rapor.get("toplam_atilan", 0)),
                top_suz_saha_10hz=int(top10_suz_rapor.get("saha_disi_atilan", 0)),
                top_suz_hiz_10hz=int(top10_suz_rapor.get("hiz_atilan", 0)),
                top_suz_yalitik_10hz=int(top10_suz_rapor.get("yalitik_atilan", 0)),
                top_kapsama_10hz_suz=top10_suz_hata["kapsama"],
                top_medyan_m_10hz_suz=top10_suz_hata["medyan_m"],
                top_p90_m_10hz_suz=top10_suz_hata["p90_m"],
                top_kapsama_10hz_dold=top10_dold_hata["kapsama"],
                # Pencere / yön / sahip
                pencere_etiket=int(len(liste_e["baslar"])),
                pencere_tam=int(len(liste_tam["baslar"])),
                pencere_ortak=int(len(ortak_bas)),
                tam_elenen_topsuz=int(liste_tam["elenen_topsuz"]),
                tam_elenen_sahipsiz=int(liste_tam["elenen_sahipsiz"]),
                tam_elenen_top_eksik=int(liste_tam["elenen_top_eksik"]),
                tam_hucum_gozlenen=float(tam_hucum_goz),
                yon_yontem_et=et_yon_yontem,
                yon_yontem_v7=liste_tam["yon_yontemi"],
                yon_guven=float(liste_tam.get("yon_guven", np.nan)),
                yon_dogru=bool(yon_dogru),
                sahip_uyum=float(sahip_uyum),
            )
            satir_listesi.append(sat)
            print(
                f"[isle] {klip}: esl={sat['eslesme_once']*100:.1f}%->{sat['eslesme_sonra']*100:.1f}%, "
                f"med={sat['medyan_m_once']:.3f}m (p90={sat['p90_m_once']:.3f}m), "
                f"iz={sat['ham_iz']}->{sat['birlesik_iz']} IDF1={sat['idf1_once']:.3f}->{sat['idf1_sonra']:.3f}, "
                f"top25={sat['top_kapsama_25hz']*100:.1f}% (med={sat['top_medyan_m_25hz']:.2f}m), "
                f"yon={sat['yon_dogru']} sahip={sat['sahip_uyum']*100:.1f}%, "
                f"pencere={sat['pencere_tam']}/{sat['pencere_etiket']}",
                flush=True,
            )

    df = pd.DataFrame(satir_listesi)
    if not df.empty:
        num_sut = [c for c in df.columns if c not in ("klip", "bolum", "yon_yontem_et", "yon_yontem_v7", "takim_ters", "yon_dogru")]
        ort_sat = dict(klip="ORT", bolum=bolme, yon_yontem_et="", yon_yontem_v7="", takim_ters=False, yon_dogru=bool(df["yon_dogru"].all()))
        med_sat = dict(klip="MED", bolum=bolme, yon_yontem_et="", yon_yontem_v7="", takim_ters=False, yon_dogru=bool(df["yon_dogru"].all()))
        for c in num_sut:
            ort_sat[c] = float(df[c].mean())
            med_sat[c] = float(df[c].median())
        df_cikti = pd.concat([df, pd.DataFrame([ort_sat, med_sat])], ignore_index=True)
        konum_csv.parent.mkdir(parents=True, exist_ok=True)
        df_cikti.round(4).to_csv(konum_csv, index=False)
        print(f"Konum CSV: {konum_csv}", flush=True)
        return df_cikti
    return df


# ---------------------------------------------------------------- Aşama 3: Değerlendirme
def _npz_yukle(yol: Path) -> dict:
    z = np.load(yol, allow_pickle=True)
    return {a: z[a] for a in ("pos", "mask", "gorunur", "rol", "segment_id", "doldurma", "t") if a in z.files}


def _tam_satirlar(
    klip: str,
    bolme: str,
    et_npz: dict,
    tam_npz: dict,
    gen_tam: torch.Tensor,
    ad: str,
    model,
    tohum: int,
    kat: str,
    sab: Sablon,
    cihaz: str,
) -> list[dict]:
    """`v7_tam_kisa` kolunu kendi pencereleri üzerinde koşar; ortak pencerelerde `etiket` ile ΔortADE ölçer."""
    et_bas = _pencere_bas_kareleri(et_npz)
    tm_bas = _pencere_bas_kareleri(tam_npz)
    et_idx_map = {int(b): i for i, b in enumerate(et_bas)}
    ortak_tm_i = [i for i, b in enumerate(tm_bas) if int(b) in et_idx_map]
    ortak_et_i = [et_idx_map[int(tm_bas[i])] for i in ortak_tm_i]

    eski_t, bos_t = kat_haritasi(tam_npz, sab)
    y_tam = yigin(uygula(tam_npz, eski_t, bos_t))
    gruplar_t, _ = grup_maskeleri(y_tam)
    H = GECMIS
    t_tam = uret_k(model, y_tam, gen_tam, cihaz)[:, :, H:]

    # Gerçekçilik tüm tam pencereler üzerinde ölçülür
    gr_o = gercekcilik.olc(t_tam, y_tam["mask"][:, H:, N_TAKIM:TOP])

    if not ortak_tm_i:
        return []

    # Ortak pencerelerde etiket hayaletini hesapla (aynı tohum / kat / model)
    eski_e, bos_e = kat_haritasi(et_npz, sab)
    y_et = yigin(uygula(et_npz, eski_e, bos_e))
    t_et = uret(model, y_et, cihaz)[:, :, H:]

    idx_tm = torch.tensor(ortak_tm_i, dtype=torch.long)
    idx_et = torch.tensor(ortak_et_i, dtype=torch.long)
    tk_ort = t_tam[idx_tm]
    te_ort = t_et[idx_et]
    hedef_ort = y_et["hedef"][idx_et, H:]
    m_ade = y_et["mask"][idx_et, H:, N_TAKIM:TOP] & y_et["gorunur"][idx_et, H:, N_TAKIM:TOP]
    m_fark = y_et["mask"][idx_et, H:, N_TAKIM:TOP] & y_tam["mask"][idx_tm, H:, N_TAKIM:TOP]

    out = []
    for g in ("tum", "gozlenen", "doldurulan"):
        gm = gruplar_t[g][idx_tm]
        if not gm.any():
            continue
        ma = m_ade[gm]
        tk_g = tk_ort[gm]
        te_g = te_ort[gm]
        h_g = hedef_ort[gm]
        et_a = float(ade(te_g, h_g, ma)) if ma.any() else np.nan
        et_oa = float(ort_ade(te_g, h_g, ma)) if ma.any() else np.nan
        et_f = float(fde(te_g, h_g, ma)) if ma.any() else np.nan
        tm_a = float(ade(tk_g, h_g, ma)) if ma.any() else np.nan
        tm_oa = float(ort_ade(tk_g, h_g, ma)) if ma.any() else np.nan
        tm_f = float(fde(tk_g, h_g, ma)) if ma.any() else np.nan
        f_ort, f_esl = hayalet_farki(te_g, tk_g, m_fark[gm])
        r = dict(
            klip=klip,
            bolum=bolme,
            model=ad,
            tohum=tohum,
            kat=kat,
            kol="v7_tam_kisa",
            grup=g,
            n_pencere=int(gm.sum()),
            n_nokta=int(ma.sum()),
            ade=tm_a,
            ort_ade=tm_oa,
            fde=tm_f,
            d_ade=tm_a - et_a,
            d_ort_ade=tm_oa - et_oa,
            d_fde=tm_f - et_f,
            fark_ort=f_ort,
            fark_esl=f_esl,
        )
        if g == "tum":
            r.update(ivme_asim=gr_o["ivme_asim"], hiz_asim=gr_o["hiz_asim"], saha_disi=gr_o["saha_disi"])
        out.append(r)
    return out


def _tam_ozet(df_tam: pd.DataFrame) -> pd.DataFrame:
    if df_tam.empty:
        return pd.DataFrame()
    ac = ["bolum", "model", "tohum", "kat", "grup"]
    sut = [
        "ade", "ort_ade", "fde", "d_ade", "d_ort_ade", "d_fde",
        "fark_ort", "fark_esl", "ivme_asim", "hiz_asim", "saha_disi",
        "n_pencere", "n_nokta",
    ]
    kat = df_tam.groupby([*ac, "kol"])[sut].mean().reset_index()
    kat = kat.groupby(["bolum", "model", "kat", "grup", "kol"])[sut].mean().reset_index()
    g = kat.groupby(["bolum", "model", "grup", "kol"])
    o = g[sut].mean()
    for a in sut[:-2]:
        o[f"{a}_std"] = g[a].std()
    o["n_klip"] = df_tam.groupby(["bolum", "model", "grup", "kol"]).klip.nunique()
    return o.reset_index()


def asama_degerlendir(
    klipler: list[str],
    bolme: str,
    video_dizin: Path,
    tam_dizin: Path,
    tohumlar: list[int],
    ozet_csv: Path,
) -> pd.DataFrame:
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    kollar = {}
    tam_npzler = {}
    for k in klipler:
        et_yol = GSR / "etiket" / f"{k}.npz"
        v7_yol = video_dizin / f"{k}.npz"
        if not et_yol.exists() or not v7_yol.exists():
            raise FileNotFoundError(f"{k}: etiket veya V7 npz yok ({et_yol}, {v7_yol})")
        et = _npz_yukle(et_yol)
        v7 = _npz_yukle(v7_yol)
        assert np.array_equal(v7["segment_id"], et["segment_id"]), f"{k}: pencere kümesi farklı"
        kollar[k] = {"etiket": et, "video": v7}
        tam_yol = tam_dizin / f"{k}.npz"
        if tam_yol.exists():
            tam_npzler[k] = _npz_yukle(tam_yol)

    modeller = {(kisa, t): (sinif, yol) for kisa, t, sinif, yol in aglar(tohumlar)}
    katlar = sorted(p.stem for p in (MOD / "ayar/d3_v/t0/A").glob("*.pt"))
    t0 = time.time()
    rows, rows_tam = [], []
    for t in tohumlar:
        for kat in katlar:
            yo = MOD / ORTAK_YOL.format(kat=kat)
            if not yo.exists():
                print(f"YOK: {yo} — atlandı", flush=True)
                continue
            ortak, ko = yukle(yo, HayaletDifuzyon, cihaz)
            assert ortak.ortak, yo
            ortak.S, ortak.saha_izdusum = S_ADIM, True
            sab_o = Sablon(np.array(ko["sablon"]["hucum"]), np.array(ko["sablon"]["savunma"]))

            # Etiket-topu ve tam-top kolları için ortak model hücum üretimi (V4 `video_model_doldur.py` ile aynı)
            gen_kisa, gen_tam = {}, {}
            for klip, kl in kollar.items():
                eski, bos = kat_haritasi(kl["etiket"], sab_o)
                vid_kisa, _ = video_yigini(kl["video"], eski, bos, KISA_KODLAR)
                gen_kisa[klip] = hucum_uret(ortak, vid_kisa, K_ORNEK, t, cihaz)
                if klip in tam_npzler:
                    eski_t, bos_t = kat_haritasi(tam_npzler[klip], sab_o)
                    vid_t_kisa, _ = video_yigini(tam_npzler[klip], eski_t, bos_t, KISA_KODLAR)
                    gen_tam[klip] = hucum_uret(ortak, vid_t_kisa, K_ORNEK, t, cihaz)
            del ortak
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for kisa in dict.fromkeys(k for k, _ in modeller):
                sinif, yolsab = modeller[kisa, t]
                dosya = MOD / yolsab.format(kat=kat)
                model, ka = yukle(dosya, sinif, cihaz)
                sab = sablon_al(ka)
                assert np.allclose(sab.hucum, sab_o.hucum) and np.allclose(sab.savunma, sab_o.savunma), (kat, "şablon farklı")
                for klip, kl in kollar.items():
                    ek = {"video_model_kisa": gen_kisa[klip][0]}
                    for r in satirlar(klip, kl, kisa, model, t, kat, sab, cihaz, ek_hucum=ek):
                        r["bolum"] = bolme
                        r["kol"] = {"video": "v7_sablon", "video_model_kisa": "v7_model_kisa"}.get(r["kol"], r["kol"])
                        rows.append(r)
                    if klip in tam_npzler:
                        rows_tam += _tam_satirlar(
                            klip, bolme, kl["etiket"], tam_npzler[klip], gen_tam[klip][0], kisa, model, t, kat, sab, cihaz
                        )
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[degerlendir] t{t} {kat}: tamam ({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    df_tam = pd.DataFrame(rows_tam)
    # Ham satırları gitignore altındaki data/processed/gsr/ içinde sakla
    ham_dizin = GSR / "v7_satirlar"
    ham_dizin.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(ham_dizin / f"{bolme}_etiket_topu.csv", index=False)
    if not df_tam.empty:
        df_tam.round(5).to_csv(ham_dizin / f"{bolme}_tam_top.csv", index=False)

    o = ozet(df)
    if not df_tam.empty:
        o = pd.concat([o, _tam_ozet(df_tam)], ignore_index=True)
        o = o.sort_values(["bolum", "model", "grup", "kol"]).reset_index(drop=True)

    ozet_csv.parent.mkdir(parents=True, exist_ok=True)
    o.round(4).to_csv(ozet_csv, index=False)
    print(f"Özet CSV: {ozet_csv}", flush=True)

    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(f"\n## {bolme} — tüm pencereler (kat ort. ± kat std)")
        print(
            o[o.grup == "tum"][
                ["model", "kol", "n_pencere", "ort_ade", "d_ort_ade", "d_ort_ade_std", "fark_ort", "ivme_asim", "hiz_asim", "saha_disi", "n_klip"]
            ].round(3).to_string(index=False)
        )
        for gr in ("gozlenen", "doldurulan"):
            sub = o[(o.grup == gr) & (o.kol != "etiket")]
            if not sub.empty:
                print(f"\n## {bolme} — {gr} pencereler")
                print(
                    sub[["model", "kol", "n_pencere", "ort_ade", "d_ort_ade", "d_ort_ade_std", "fark_ort"]].round(3).to_string(index=False)
                )
    return o


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description="Video girişi V7: GSR dev/test ön uç, işleme ve V4-uyumlu değerlendirme")
    p.add_argument("--bolme", choices=["dev", "test"], default="dev")
    p.add_argument("--asama", choices=["onuc", "isle", "degerlendir", "hepsi"], default="hepsi")
    p.add_argument("--klipler", nargs="*", help="isteğe bağlı klip alt kümesi (ör. 021 022)")
    p.add_argument("--tohum", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--kalib-adim", type=int, default=VARS_KALIB_ADIM)
    p.add_argument("--suzgec", type=float, default=VARS_SUZGEC, help="V3.6 sıçrama süzgeci m/s (0 = kapalı)")
    p.add_argument("--suzgec-hz", type=float, default=VARS_SUZGEC_HZ, choices=[10.0, 25.0])
    p.add_argument("--min-temas-kare", type=int, default=VARS_MIN_TEMAS_KARE)
    p.add_argument("--devam", action="store_true", help="Mevcut v7_onuc/<klip>.npz dosyalarını atla")
    p.add_argument("--onuc-dizin", type=Path, default=VARS_ONUC)
    p.add_argument("--video-dizin", type=Path, default=VARS_VIDEO)
    p.add_argument("--tam-dizin", type=Path, default=VARS_TAM)
    p.add_argument("--etiket-zip", type=Path, default=VARS_ETIKET_ZIP)
    p.add_argument("--gsr-zip", type=Path, default=VARS_GSR_ZIP)
    p.add_argument("--konum-csv", type=Path, default=None)
    p.add_argument("--ozet-csv", type=Path, default=None)
    a = p.parse_args()

    klipler = klip_listesi_sec(a.bolme, a.etiket_zip, a.klipler)
    konum_csv = a.konum_csv or (SONUC / f"video_v7_{a.bolme}_konum.csv")
    ozet_csv = a.ozet_csv or (SONUC / f"video_v7_{a.bolme}.csv")
    print(f"Bölme={a.bolme} ({len(klipler)} klip), aşama={a.asama}, kalib_adim={a.kalib_adim}, suzgec={a.suzgec}", flush=True)

    if a.asama in ("onuc", "hepsi"):
        asama_onuc(klipler, a.onuc_dizin, a.gsr_zip, kalib_adim=a.kalib_adim, devam=a.devam)
    if a.asama in ("isle", "hepsi"):
        asama_isle(
            klipler, a.bolme, a.onuc_dizin, a.video_dizin, a.tam_dizin, a.etiket_zip, konum_csv,
            suzgec=a.suzgec, suzgec_hz=a.suzgec_hz, min_temas_kare=a.min_temas_kare,
        )
    if a.asama in ("degerlendir", "hepsi"):
        asama_degerlendir(klipler, a.bolme, a.video_dizin, a.tam_dizin, a.tohum, ozet_csv)


if __name__ == "__main__":
    betik_calistir(main)
