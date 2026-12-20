"""Yerel RTX 5070 futbol görüntü ön ucu (Video Girişi V7.2).

Akış:
1. Girdi okuma: video dosyası (`cv2.VideoCapture`) veya sıralı kare dizini (`img1/*.jpg`).
2. Çift YOLO dedektörü (oyuncu/kaleci/hakem + özel top modeli, GPU fp16 batch) + birleşik top aday seçici.
3. BoT-SORT (`boxmot` 26.0.0, ReID ağırlıksız GMC'li hareket modu) ile oyuncu+kaleci takibi.
4. PnLCalib (`SV_kp` + `SV_lines`, anahtar kare + aykırı kapısı + zamansal ara değerleme/yumuşatma) ile 3B kamera→`H_img2pitch`.
5. SigLIP gövde gömmesi + L2-kosinüs KMeans (2 takım) + kaleci ataması + sol/sağ (`0`/`1`) kanonikleştirme.
6. Ortak saha koordinatına (`[0, 105] × [0, 68]`, sol-alt orijin, `y` yukarı) izdüşüm → `gsr.ham_mac` ile birebir uyumlu `HamMac`.

Koordinat doğrulaması (`SNGS-021`, `valid_etiket.zip`):
PnLCalib dünya `(X, Y)` koordinatı `gsr.metreye` ile birebir aynıdır:
`x_ortak = X + 52.5`, `y_ortak = 34.0 - Y` (alternatif `34 + Y`: 20,7 m hata vs `34 - Y`: 0,38 m hata).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans

from . import gsr
from .ortak_format import SAHA_X, SAHA_Y, HamMac

KOK = Path(__file__).resolve().parents[3]
VARSAYILAN_MODEL_DIZIN = KOK / "data" / "modeller" / "video_v7"
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# player YOLO sınıfları: {0: ball, 1: goalkeeper, 2: player, 3: referee}
CLS_TOP = 0
CLS_KALECI = 1
CLS_OYUNCU = 2
CLS_HAKEM = 3

# PnLCalib dünya (orijin orta, y aşağı) -> ortak format (orijin sol-alt, y yukarı)
_PNL_TO_ORTAK = np.array(
    [[1.0, 0.0, SAHA_X / 2.0], [0.0, -1.0, SAHA_Y / 2.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

IlerlemeCb = Callable[[str, float, str], None]


@dataclass
class OnucAyar:
    """Yerel V7 ön uç yapılandırması."""

    model_dizin: Path = VARSAYILAN_MODEL_DIZIN
    cihaz: str = "cuda"
    imgsz: int = 1280
    oyuncu_batch: int = 8
    top_batch: int = 16
    oyuncu_conf: float = 0.25
    top_conf: float = 0.15
    top_nms_iou: float = 0.50
    top_nokta_modu: str = "alt_orta"  # "alt_orta" (p90 daha düşük, GSR bottom_middle uyumlu) | "merkez"
    top_vmax_mps: float = 45.0
    top_max_px_hiz: float = 140.0
    top_max_bosluk_kare: int = 15
    top_yuksek_conf: float = 0.55
    top_saha_pay: float = 25.0
    # Takip (BoT-SORT)
    takip_yuksek_esik: float = 0.45
    takip_dusuk_esik: float = 0.10
    takip_yeni_esik: float = 0.50
    takip_det_esik: float = 0.25
    takip_max_age: int = 30
    takip_max_lost: int = 40
    takip_cmc: bool = True
    takip_cmc_yontem: str = "sof"
    # Kalibrasyon (PnLCalib)
    kalib_adim: int = 5
    kalib_batch: int = 2  # RTX 5070 8 GB güvenli tavan (batch>=4 WDDM paging yapıyor)
    kalib_fp16: bool = False  # fp32 vs fp16 farkı 0,19-0,32 m çıktığından fp32 varsayılan
    kp_esik: float = 0.3434
    line_esik: float = 0.50
    pnl_refine: bool = True
    kalib_maks_rep_err: float = 15.0
    kalib_maks_kosul: float = 1e7
    kalib_tilt_aralik: tuple[float, float] = (20.0, 110.0)
    kalib_odak_aralik: tuple[float, float] = (200.0, 30000.0)
    kalib_param_modu: str = "param"  # "param" | "homografi"
    kalib_enterpolasyon: str = "pchip"  # "pchip" | "dogrusal"
    kalib_yumusatma_pencere: int = 7  # Savitzky-Golay tek sayı; <=1 kapalı
    kalib_sicrama_pos_m: float = 15.0
    kalib_sicrama_pan_deg: float = 12.0
    kalib_sicrama_tilt_deg: float = 8.0
    kalib_sicrama_roll_deg: float = 8.0
    kalib_sicrama_odak_oran: float = 1.8
    # Takım kümelemesi (SigLIP)
    iz_basina_kirpim: int = 8
    siglip_batch: int = 32
    siglip_fp16: bool = True
    # Genel
    baslangic_kare: int = 0
    bitis_kare: int | None = None
    fps_varsayilan: float = gsr.FPS
    modelleri_tut: bool = False


@dataclass
class OnucSonuc:
    """25 Hz (veya girdi fps'inde) ham ön uç çıktısı."""

    klip_id: str
    fps: float
    n_kare: int
    tablo: pd.DataFrame  # [kare, track_id, takim, rol, x, y] ortak format metre
    kalib_ok: np.ndarray  # [n_kare] bool
    reproj_skor: np.ndarray  # [n_kare] float32
    H_img2pitch: np.ndarray  # [n_kare, 3, 3] float64
    sure_ozet: dict
    meta: dict


def _ilerleme(cb: IlerlemeCb | None, asama: str, yuzde: float, mesaj: str) -> None:
    if cb is not None:
        cb(asama, float(np.clip(yuzde, 0.0, 1.0)), mesaj)


def _vram_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024 * 1024))


def _cuda_temizle(cihaz: str) -> None:
    import gc
    import torch

    gc.collect()
    if cihaz.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cihaz_coz(istenen: str) -> str:
    import torch

    if istenen.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return istenen


def _goruntu_oku(yol: Path) -> np.ndarray | None:
    """Windows Unicode (`Öğrenme` vb.) yollarda güvenli BGR görüntü okuma."""
    try:
        buf = np.fromfile(str(yol), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- 1. Kare kaynağı
class KareKaynagi:
    """Video dosyası veya sıralı görüntü dizini için ortak kare okuyucu."""

    def __init__(
        self,
        kaynak: str | Path,
        baslangic_kare: int = 0,
        bitis_kare: int | None = None,
        fps_varsayilan: float = gsr.FPS,
    ):
        self.yol = Path(kaynak)
        if not self.yol.exists():
            raise FileNotFoundError(f"Girdi bulunamadı: {self.yol}")
        if baslangic_kare < 0:
            raise ValueError(f"baslangic_kare >= 0 olmalı: {baslangic_kare}")

        self.dizin_mi = self.yol.is_dir()
        if self.dizin_mi:
            self._dosyalar = sorted(
                p for p in self.yol.iterdir()
                if p.is_file() and p.suffix.lower() in GORUNTU_UZANTILARI
            )
            if not self._dosyalar:
                raise ValueError(f"Dizinde görüntü bulunamadı: {self.yol}")
            ornek = _goruntu_oku(self._dosyalar[0])
            if ornek is None:
                raise ValueError(f"İlk görüntü okunamadı: {self._dosyalar[0]}")
            self.yukseklik, self.genislik = int(ornek.shape[0]), int(ornek.shape[1])
            self.toplam_kare = len(self._dosyalar)
            self.fps = float(fps_varsayilan)
        else:
            cap = cv2.VideoCapture(str(self.yol))
            if not cap.isOpened():
                raise ValueError(f"Video açılamadı: {self.yol}")
            self.genislik = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.yukseklik = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_oku = float(cap.get(cv2.CAP_PROP_FPS))
            self.fps = fps_oku if fps_oku > 1e-3 else float(fps_varsayilan)
            cap.release()
            self._dosyalar = []

        self.baslangic_kare = int(baslangic_kare)
        bitis = self.toplam_kare if bitis_kare is None else min(int(bitis_kare), self.toplam_kare)
        if bitis <= self.baslangic_kare:
            raise ValueError(
                f"Geçersiz kare aralığı: [{self.baslangic_kare}, {bitis}) / toplam={self.toplam_kare}"
            )
        self.bitis_kare = bitis
        self.n_kare = bitis - self.baslangic_kare

    def kareleri_oku(self) -> Iterator[tuple[int, np.ndarray]]:
        """`(goreli_indis, BGR_kare)` üreteci."""
        if self.dizin_mi:
            for g, p in enumerate(self._dosyalar[self.baslangic_kare:self.bitis_kare]):
                fr = _goruntu_oku(p)
                if fr is None:
                    raise IOError(f"Kare okunamadı: {p}")
                yield g, fr
        else:
            cap = cv2.VideoCapture(str(self.yol))
            if not cap.isOpened():
                raise ValueError(f"Video açılamadı: {self.yol}")
            try:
                if self.baslangic_kare > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, self.baslangic_kare)
                for g in range(self.n_kare):
                    ok, fr = cap.read()
                    if not ok:
                        break
                    yield g, fr
            finally:
                cap.release()

    def secili_kareleri_oku(self, indisler: list[int] | np.ndarray) -> dict[int, np.ndarray]:
        """Yalnız istenen göreli kare indislerini (sıralı tek geçişte) belleğe okur."""
        hedef = sorted(set(int(i) for i in indisler if 0 <= int(i) < self.n_kare))
        if not hedef:
            return {}
        cikti: dict[int, np.ndarray] = {}
        if self.dizin_mi:
            for g in hedef:
                p = self._dosyalar[self.baslangic_kare + g]
                fr = _goruntu_oku(p)
                if fr is None:
                    raise IOError(f"Kare okunamadı: {p}")
                cikti[g] = fr
            return cikti

        hedef_kume = set(hedef)
        son = hedef[-1]
        for g, fr in self.kareleri_oku():
            if g in hedef_kume:
                cikti[g] = fr
            if g >= son:
                break
        return cikti


# ---------------------------------------------------------------- 2. Geometri & PnLCalib
def _kosul_normalize(H: np.ndarray, genislik: int, yukseklik: int) -> float:
    if not np.all(np.isfinite(H)):
        return float("inf")
    S = np.diag([float(max(genislik, 1)), float(max(yukseklik, 1)), 1.0])
    try:
        return float(np.linalg.cond(H @ S))
    except np.linalg.LinAlgError:
        return float("inf")


def kamera_param_to_H(cam_params: dict) -> np.ndarray | None:
    """PnLCalib `cam_params` → görüntü (piksel) → ortak saha (metre, sol-alt, y yukarı) `H (3,3)`."""
    try:
        fx = float(cam_params["x_focal_length"])
        fy = float(cam_params["y_focal_length"])
        pp = np.asarray(cam_params["principal_point"], dtype=np.float64)
        pos = np.asarray(cam_params["position_meters"], dtype=np.float64)
        R = np.asarray(cam_params["rotation_matrix"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(fx) and np.isfinite(fy) and fx > 1e-6 and fy > 1e-6):
        return None
    if not (np.all(np.isfinite(pp)) and np.all(np.isfinite(pos)) and np.all(np.isfinite(R))):
        return None

    K = np.array([[fx, 0.0, pp[0]], [0.0, fy, pp[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    It = np.eye(4, dtype=np.float64)[:3]
    It[:, 3] = -pos
    P = K @ (R @ It)
    H_p2i = P[:, [0, 1, 3]]
    if abs(np.linalg.det(H_p2i)) < 1e-12:
        return None
    try:
        H_i2pnl = np.linalg.inv(H_p2i)
    except np.linalg.LinAlgError:
        return None
    H = _PNL_TO_ORTAK @ H_i2pnl
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H if np.all(np.isfinite(H)) else None


def nokta_izdusum(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Görüntü noktaları `[N, 2]` → `H (3, 3)` ile saha `(x, y)` metre `[N, 2]`."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if len(p) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if H is None or not np.all(np.isfinite(H)):
        return np.full((len(p), 2), np.nan, dtype=np.float64)
    hom = np.hstack([p, np.ones((len(p), 1), dtype=np.float64)])
    q = (H @ hom.T).T
    w = q[:, 2]
    ok = np.isfinite(w) & (np.abs(w) > 1e-9)
    out = np.full((len(p), 2), np.nan, dtype=np.float64)
    out[ok] = q[ok, :2] / w[ok, None]
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out


def _aradeger_1d(t_valid: np.ndarray, y_valid: np.ndarray, t_all: np.ndarray, yontem: str) -> np.ndarray:
    if len(t_valid) == 1:
        return np.full(len(t_all), float(y_valid[0]), dtype=np.float64)
    if yontem == "pchip" and len(t_valid) >= 3:
        return PchipInterpolator(t_valid, y_valid, extrapolate=True)(t_all)
    # Doğrusal ara değer; uçlarda sabit tut (dış-değerleme taşmasını önler)
    return np.interp(t_all, t_valid, y_valid)


def _sg_yumusat(seri: np.ndarray, pencere: int, poly: int = 2) -> np.ndarray:
    if pencere <= 2 or len(seri) < 5:
        return seri
    w = min(int(pencere), len(seri))
    if w % 2 == 0:
        w -= 1
    if w <= poly or w < 3:
        return seri
    return savgol_filter(seri, window_length=w, polyorder=min(poly, w - 1))


def anahtar_kare_indisleri(n_kare: int, adim: int) -> list[int]:
    """İlk ve son kare dahil `adim` aralıklı anahtar kare indisleri."""
    if n_kare <= 0:
        return []
    a = max(1, int(adim))
    idx = list(range(0, n_kare, a))
    if idx[-1] != n_kare - 1:
        idx.append(n_kare - 1)
    return idx


def kalibrasyon_zamansal_tamamla(
    n_kare: int,
    anahtar_sonuclar: dict[int, dict | None],
    genislik: int,
    yukseklik: int,
    *,
    kalib_adim: int = 5,
    maks_rep_err: float = 15.0,
    maks_kosul: float = 1e7,
    tilt_aralik: tuple[float, float] = (20.0, 110.0),
    odak_aralik: tuple[float, float] = (200.0, 30000.0),
    param_modu: str = "param",
    enterpolasyon: str = "pchip",
    yumusatma_pencere: int = 7,
    sicrama_pos_m: float = 15.0,
    sicrama_pan_deg: float = 12.0,
    sicrama_tilt_deg: float = 8.0,
    sicrama_roll_deg: float = 8.0,
    sicrama_odak_oran: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Anahtar-kare PnL sonuçlarını aykırı kapısından geçirip tüm karelere ara değerler.

    Dönüş: `(H_img2pitch [T,3,3], kalib_ok [T], reproj_skor [T], ozet dict)`
    """
    from .pnlcalib.utils_calib import pan_tilt_roll_to_orientation

    if n_kare <= 0:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.float32),
            {"anahtar_toplam": 0, "anahtar_ham_ok": 0, "anahtar_temiz": 0, "aykiri_atilan": 0},
        )

    sirali = sorted(anahtar_sonuclar.items(), key=lambda x: x[0])
    adaylar = []
    for k, res in sirali:
        if res is None or "cam_params" not in res:
            continue
        cp = res["cam_params"]
        rep = float(res.get("rep_err", np.nan))
        if not np.isfinite(rep) or rep > maks_rep_err:
            continue
        fx = float(cp.get("x_focal_length", np.nan))
        fy = float(cp.get("y_focal_length", fx))
        tilt = float(cp.get("tilt_degrees", np.nan))
        pan = float(cp.get("pan_degrees", np.nan))
        roll = float(cp.get("roll_degrees", np.nan))
        pos = np.asarray(cp.get("position_meters", [np.nan] * 3), dtype=np.float64)
        pp = np.asarray(cp.get("principal_point", [genislik / 2.0, yukseklik / 2.0]), dtype=np.float64)
        if not (np.isfinite(fx) and np.isfinite(fy) and np.isfinite(pan) and np.isfinite(tilt) and np.isfinite(roll)):
            continue
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(pp))):
            continue
        if not (odak_aralik[0] <= fx <= odak_aralik[1]):
            continue
        if not (tilt_aralik[0] <= tilt <= tilt_aralik[1]):
            continue
        H = kamera_param_to_H(cp)
        if H is None or _kosul_normalize(H, genislik, yukseklik) > maks_kosul:
            continue
        adaylar.append(
            dict(
                kare=int(k), rep=rep, fx=fx, fy=fy, pp=pp,
                pan=pan, tilt=tilt, roll=roll, pos=pos, H=H,
            )
        )

    ham_ok = len(adaylar)
    temiz = adaylar
    aykiri_say = 0
    if len(adaylar) >= 3:
        pan_u = np.rad2deg(np.unwrap(np.deg2rad([a["pan"] for a in adaylar])))
        tilt_a = np.array([a["tilt"] for a in adaylar], dtype=np.float64)
        roll_a = np.array([a["roll"] for a in adaylar], dtype=np.float64)
        logf_a = np.log(np.array([a["fx"] for a in adaylar], dtype=np.float64))
        pos_a = np.stack([a["pos"] for a in adaylar])
        m = len(adaylar)
        iyi = np.ones(m, dtype=bool)
        yaricap = 3
        for i in range(m):
            komsu = [j for j in range(max(0, i - yaricap), min(m, i + yaricap + 1)) if j != i]
            if len(komsu) < 2:
                continue
            d_pos = float(np.linalg.norm(pos_a[i] - np.median(pos_a[komsu], axis=0)))
            d_pan = abs(pan_u[i] - float(np.median(pan_u[komsu])))
            d_tilt = abs(tilt_a[i] - float(np.median(tilt_a[komsu])))
            d_roll = abs(roll_a[i] - float(np.median(roll_a[komsu])))
            d_logf = abs(logf_a[i] - float(np.median(logf_a[komsu])))
            if (
                d_pos > sicrama_pos_m
                or d_pan > sicrama_pan_deg
                or d_tilt > sicrama_tilt_deg
                or d_roll > sicrama_roll_deg
                or d_logf > np.log(max(sicrama_odak_oran, 1.01))
            ):
                iyi[i] = False
        if iyi.any():
            temiz = [a for a, ok in zip(adaylar, iyi) if ok]
            aykiri_say = int((~iyi).sum())

    H_tum = np.full((n_kare, 3, 3), np.nan, dtype=np.float64)
    kalib_ok = np.zeros(n_kare, dtype=bool)
    reproj_tum = np.full(n_kare, np.nan, dtype=np.float32)

    ozet = {
        "anahtar_toplam": len(sirali),
        "anahtar_ham_ok": ham_ok,
        "anahtar_temiz": len(temiz),
        "aykiri_atilan": aykiri_say,
    }
    if not temiz:
        return H_tum, kalib_ok, reproj_tum, ozet

    t_v = np.array([a["kare"] for a in temiz], dtype=np.float64)
    t_all = np.arange(n_kare, dtype=np.float64)
    # Çok uzak dış-değerleme yapma
    dis_pay = max(1, 2 * int(kalib_adim))
    aralik_icinde = (t_all >= t_v[0] - dis_pay) & (t_all <= t_v[-1] + dis_pay)
    # pchip'in kenar dışı salınımını önlemek için t_all'ı geçerli uçlara kıstır
    t_sorgu = np.clip(t_all, t_v[0], t_v[-1])

    rep_all = _aradeger_1d(t_v, np.array([a["rep"] for a in temiz], dtype=np.float64), t_sorgu, "dogrusal")
    reproj_tum[aralik_icinde] = rep_all[aralik_icinde].astype(np.float32)

    if param_modu == "homografi":
        Hs = np.stack([a["H"] / a["H"][2, 2] for a in temiz])
        H_rec = np.zeros((n_kare, 3, 3), dtype=np.float64)
        for r in range(3):
            for c in range(3):
                if r == 2 and c == 2:
                    H_rec[:, r, c] = 1.0
                else:
                    s = _aradeger_1d(t_v, Hs[:, r, c], t_sorgu, enterpolasyon)
                    H_rec[:, r, c] = _sg_yumusat(s, yumusatma_pencere)
        for k in np.flatnonzero(aralik_icinde):
            if _kosul_normalize(H_rec[k], genislik, yukseklik) <= maks_kosul:
                H_tum[k] = H_rec[k]
                kalib_ok[k] = True
    else:
        pan_rad = np.unwrap(np.deg2rad([a["pan"] for a in temiz]))
        tilt_rad = np.deg2rad([a["tilt"] for a in temiz])
        roll_rad = np.deg2rad([a["roll"] for a in temiz])
        fx_s = _sg_yumusat(_aradeger_1d(t_v, np.array([a["fx"] for a in temiz]), t_sorgu, enterpolasyon), yumusatma_pencere)
        fy_s = _sg_yumusat(_aradeger_1d(t_v, np.array([a["fy"] for a in temiz]), t_sorgu, enterpolasyon), yumusatma_pencere)
        pan_s = _sg_yumusat(_aradeger_1d(t_v, pan_rad, t_sorgu, enterpolasyon), yumusatma_pencere)
        tilt_s = _sg_yumusat(_aradeger_1d(t_v, tilt_rad, t_sorgu, enterpolasyon), yumusatma_pencere)
        roll_s = _sg_yumusat(_aradeger_1d(t_v, roll_rad, t_sorgu, enterpolasyon), yumusatma_pencere)
        pos_v = np.stack([a["pos"] for a in temiz])
        pos_s = np.stack(
            [_sg_yumusat(_aradeger_1d(t_v, pos_v[:, d], t_sorgu, enterpolasyon), yumusatma_pencere) for d in range(3)],
            axis=1,
        )
        pp_med = np.median(np.stack([a["pp"] for a in temiz]), axis=0)
        for k in np.flatnonzero(aralik_icinde):
            # orientation = R.T olduğundan yeniden kurarken transpoze alınır
            R = pan_tilt_roll_to_orientation(float(pan_s[k]), float(tilt_s[k]), float(roll_s[k])).T
            cp_k = {
                "x_focal_length": float(fx_s[k]),
                "y_focal_length": float(fy_s[k]),
                "principal_point": [float(pp_med[0]), float(pp_med[1])],
                "position_meters": pos_s[k].tolist(),
                "rotation_matrix": R.tolist(),
            }
            Hk = kamera_param_to_H(cp_k)
            if Hk is not None and _kosul_normalize(Hk, genislik, yukseklik) <= maks_kosul:
                H_tum[k] = Hk
                kalib_ok[k] = True

    return H_tum, kalib_ok, reproj_tum, ozet


class PnLKalibrator:
    """`SV_kp` + `SV_lines` tabanlı RTX 5070 saha kalibratörü.

    RTX 5070 (8 GB VRAM) için iki model sırayla ve `batch<=2` ile çalıştırılır;
    böylece Windows WDDM shared-memory paging tetiklenmez.
    """

    def __init__(self, ayar: OnucAyar, cihaz: str | None = None):
        self.ayar = ayar
        self.cihaz = _cihaz_coz(cihaz or ayar.cihaz)
        self.model_kp_yol = Path(ayar.model_dizin) / "SV_kp"
        self.model_ln_yol = Path(ayar.model_dizin) / "SV_lines"
        self._model_kp = None
        self._model_ln = None

    def _model_yukle(self, tur: str):
        import torch
        import yaml
        from .pnlcalib import get_cls_net, get_cls_net_l

        pnl_dir = Path(__file__).parent / "pnlcalib"
        if tur == "kp":
            if self._model_kp is None:
                cfg = yaml.safe_load((pnl_dir / "hrnetv2_w48.yaml").read_text(encoding="utf-8"))
                m = get_cls_net(cfg)
                sd = torch.load(self.model_kp_yol, map_location="cpu", weights_only=True)
                m.load_state_dict(sd)
                m.eval()
                self._model_kp = m
            return self._model_kp.to(self.cihaz)

        if self._model_ln is None:
            cfg_l = yaml.safe_load((pnl_dir / "hrnetv2_w48_l.yaml").read_text(encoding="utf-8"))
            m_l = get_cls_net_l(cfg_l)
            sd_l = torch.load(self.model_ln_yol, map_location="cpu", weights_only=True)
            m_l.load_state_dict(sd_l)
            m_l.eval()
            self._model_ln = m_l
        return self._model_ln.to(self.cihaz)

    def _model_bosalt(self, tur: str) -> None:
        if tur == "kp" and self._model_kp is not None:
            if self.ayar.modelleri_tut:
                self._model_kp.to("cpu")
            else:
                del self._model_kp
                self._model_kp = None
        elif tur == "ln" and self._model_ln is not None:
            if self.ayar.modelleri_tut:
                self._model_ln.to("cpu")
            else:
                del self._model_ln
                self._model_ln = None
        _cuda_temizle(self.cihaz)

    def bosalt(self) -> None:
        self._model_kp = None
        self._model_ln = None
        _cuda_temizle(self.cihaz)

    def _isiharitasi_nokta_cikar(
        self,
        tur: str,
        kareler: list[np.ndarray],
        indisler: list[int],
        ilerleme_cb: IlerlemeCb | None = None,
        yuzde_bas: float = 0.0,
        yuzde_bit: float = 1.0,
    ) -> dict[int, dict]:
        import torch
        from .pnlcalib import (
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        # RTX 5070 8 GB güvenli tavan: batch_size >= 4 WDDM paging yapıyor
        bs = max(1, min(int(self.ayar.kalib_batch), 2))
        fp16 = bool(self.ayar.kalib_fp16 and self.cihaz.startswith("cuda"))
        esik = self.ayar.kp_esik if tur == "kp" else self.ayar.line_esik
        model = self._model_yukle(tur)
        sonuclar: dict[int, dict] = {}
        toplam = len(kareler)
        try:
            for s in range(0, toplam, bs):
                parca = kareler[s:s + bs]
                arr = np.stack(
                    [cv2.cvtColor(cv2.resize(fr, (960, 540)), cv2.COLOR_BGR2RGB) for fr in parca]
                )
                ten = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(self.cihaz).float() / 255.0
                with torch.no_grad():
                    if fp16:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            hm = model(ten)
                        hm = hm.float()
                    else:
                        hm = model(ten)
                if tur == "kp":
                    coords = get_keypoints_from_heatmap_batch_maxpool(hm[:, :-1, :, :])
                else:
                    coords = get_keypoints_from_heatmap_batch_maxpool_l(hm[:, :-1, :, :])
                dicts = coords_to_dict(coords, threshold=esik)
                for j, d in enumerate(dicts):
                    sonuclar[indisler[s + j]] = d
                if ilerleme_cb is not None and toplam > 0:
                    oran = (s + len(parca)) / toplam
                    _ilerleme(
                        ilerleme_cb,
                        "kalibrasyon",
                        yuzde_bas + oran * (yuzde_bit - yuzde_bas),
                        f"PnLCalib {tur} ({s + len(parca)}/{toplam})",
                    )
        finally:
            self._model_bosalt(tur)
        return sonuclar

    def kalibre_et(
        self,
        kaynak: KareKaynagi,
        ilerleme_cb: IlerlemeCb | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Anahtar karelerde PnL kalibrasyonu çalıştırıp tüm karelere ara değerler."""
        from .pnlcalib import FramebyFrameCalib, complete_keypoints

        indisler = anahtar_kare_indisleri(kaynak.n_kare, self.ayar.kalib_adim)
        kare_sozluk = kaynak.secili_kareleri_oku(indisler)
        sirali_indis = [i for i in indisler if i in kare_sozluk]
        kareler = [kare_sozluk[i] for i in sirali_indis]

        kp_dict_tum = self._isiharitasi_nokta_cikar("kp", kareler, sirali_indis, ilerleme_cb, 0.0, 0.45)
        ln_dict_tum = self._isiharitasi_nokta_cikar("ln", kareler, sirali_indis, ilerleme_cb, 0.45, 0.90)

        anahtar_sonuclar: dict[int, dict | None] = {}
        for k in sirali_indis:
            kpd, lnd = complete_keypoints(kp_dict_tum[k], ln_dict_tum[k], w=960, h=540, normalize=True)
            cam = FramebyFrameCalib(iwidth=kaynak.genislik, iheight=kaynak.yukseklik, denormalize=True)
            cam.update(kpd, lnd)
            try:
                anahtar_sonuclar[k] = cam.heuristic_voting(refine_lines=self.ayar.pnl_refine)
            except Exception:
                anahtar_sonuclar[k] = None

        H_tum, kalib_ok, reproj, ozet = kalibrasyon_zamansal_tamamla(
            kaynak.n_kare,
            anahtar_sonuclar,
            kaynak.genislik,
            kaynak.yukseklik,
            kalib_adim=self.ayar.kalib_adim,
            maks_rep_err=self.ayar.kalib_maks_rep_err,
            maks_kosul=self.ayar.kalib_maks_kosul,
            tilt_aralik=self.ayar.kalib_tilt_aralik,
            odak_aralik=self.ayar.kalib_odak_aralik,
            param_modu=self.ayar.kalib_param_modu,
            enterpolasyon=self.ayar.kalib_enterpolasyon,
            yumusatma_pencere=self.ayar.kalib_yumusatma_pencere,
            sicrama_pos_m=self.ayar.kalib_sicrama_pos_m,
            sicrama_pan_deg=self.ayar.kalib_sicrama_pan_deg,
            sicrama_tilt_deg=self.ayar.kalib_sicrama_tilt_deg,
            sicrama_roll_deg=self.ayar.kalib_sicrama_roll_deg,
            sicrama_odak_oran=self.ayar.kalib_sicrama_odak_oran,
        )
        _ilerleme(ilerleme_cb, "kalibrasyon", 1.0, f"Kalibrasyon tamam: {int(kalib_ok.sum())}/{kaynak.n_kare} kare")
        return H_tum, kalib_ok, reproj, ozet


# ---------------------------------------------------------------- 3. Çift YOLO + Top Seçici
def _iou_matris(kutu_a: np.ndarray, kutu_b: np.ndarray) -> np.ndarray:
    xa1 = np.maximum(kutu_a[:, None, 0], kutu_b[None, :, 0])
    ya1 = np.maximum(kutu_a[:, None, 1], kutu_b[None, :, 1])
    xa2 = np.minimum(kutu_a[:, None, 2], kutu_b[None, :, 2])
    ya2 = np.minimum(kutu_a[:, None, 3], kutu_b[None, :, 3])
    kes = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    aa = np.maximum(0.0, kutu_a[:, 2] - kutu_a[:, 0]) * np.maximum(0.0, kutu_a[:, 3] - kutu_a[:, 1])
    ab = np.maximum(0.0, kutu_b[:, 2] - kutu_b[:, 0]) * np.maximum(0.0, kutu_b[:, 3] - kutu_b[:, 1])
    birlesim = aa[:, None] + ab[None, :] - kes
    return np.where(birlesim > 1e-9, kes / birlesim, 0.0)


def top_adaylari_birlestir(
    aday_a: np.ndarray | None,
    aday_b: np.ndarray | None,
    conf_esik: float = 0.15,
    nms_iou: float = 0.50,
) -> np.ndarray:
    """İki dedektörün `[K, 5]` (`x1,y1,x2,y2,conf`) top kutularını eşikleyip IoU NMS ile birleştirir."""
    parcalar = []
    for arr in (aday_a, aday_b):
        if arr is not None and len(arr) > 0:
            a = np.asarray(arr, dtype=np.float32)
            a = a[a[:, 4] >= conf_esik]
            if len(a) > 0:
                parcalar.append(a)
    if not parcalar:
        return np.empty((0, 5), dtype=np.float32)
    tum = np.vstack(parcalar)
    sira = np.argsort(-tum[:, 4])
    tum = tum[sira]
    tutulan: list[int] = []
    for i in range(len(tum)):
        if not tutulan:
            tutulan.append(i)
            continue
        iou = _iou_matris(tum[i:i + 1, :4], tum[tutulan, :4])[0]
        if (iou <= nms_iou).all():
            tutulan.append(i)
    return tum[tutulan]


def _top_piksel(bbox: np.ndarray, mod: str) -> np.ndarray:
    xc = (bbox[0] + bbox[2]) * 0.5
    yc = bbox[3] if mod == "alt_orta" else (bbox[1] + bbox[3]) * 0.5
    return np.array([xc, yc], dtype=np.float64)


def top_kinematik_sec(
    aday_listesi: list[np.ndarray],
    H_dizisi: np.ndarray | None,
    fps: float = gsr.FPS,
    *,
    top_nokta_modu: str = "alt_orta",
    vmax_mps: float = 45.0,
    max_px_hiz: float = 140.0,
    max_bosluk_kare: int = 15,
    yuksek_conf: float = 0.55,
    saha_pay: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Kare başına birleşik top adaylarından kinematik olarak en tutarlı tek topu seçer.

    Dönüş: `(secili_px [T, 2] NaN=yok, secili_saha [T, 2] NaN=yok)`
    """
    T = len(aday_listesi)
    sec_px = np.full((T, 2), np.nan, dtype=np.float32)
    sec_xy = np.full((T, 2), np.nan, dtype=np.float32)

    son_kare: int | None = None
    son_px: np.ndarray | None = None
    son_xy: np.ndarray | None = None

    for k, aday in enumerate(aday_listesi):
        if aday is None or len(aday) == 0:
            continue
        pts_px = np.stack([_top_piksel(b, top_nokta_modu) for b in aday])
        confs = aday[:, 4].astype(np.float64)
        H = H_dizisi[k] if H_dizisi is not None else None
        pts_xy = nokta_izdusum(H, pts_px) if H is not None else np.full_like(pts_px, np.nan)

        # Saha dışına aşırı taşan adayları çıkar (yalnız kalibrasyon geçerliyse)
        saha_ici = np.ones(len(aday), dtype=bool)
        if H is not None and np.all(np.isfinite(H)):
            sonlu = np.isfinite(pts_xy).all(axis=1)
            ic = (
                (pts_xy[:, 0] >= -saha_pay)
                & (pts_xy[:, 0] <= SAHA_X + saha_pay)
                & (pts_xy[:, 1] >= -saha_pay)
                & (pts_xy[:, 1] <= SAHA_Y + saha_pay)
            )
            saha_ici = sonlu & ic
            if not saha_ici.any():
                continue

        sec_idx: int | None = None
        if son_kare is not None and (k - son_kare) <= max_bosluk_kare:
            dt_kare = k - son_kare
            dt_s = dt_kare / max(fps, 1e-6)
            if son_xy is not None and np.isfinite(son_xy).all() and np.isfinite(pts_xy[saha_ici]).any():
                en_iyi_skor = -np.inf
                for i in np.flatnonzero(saha_ici):
                    if not np.isfinite(pts_xy[i]).all():
                        continue
                    v_mps = float(np.linalg.norm(pts_xy[i] - son_xy) / dt_s)
                    if v_mps <= vmax_mps:
                        skor = float(confs[i] - 0.015 * v_mps)
                        if skor > en_iyi_skor:
                            en_iyi_skor = skor
                            sec_idx = int(i)
                if sec_idx is None:
                    # Kinematik uyumlu yok: yalnız çok yüksek güvenli yeniden yakalamaya izin ver
                    uyg = np.flatnonzero(saha_ici & (confs >= yuksek_conf))
                    if len(uyg) > 0:
                        sec_idx = int(uyg[np.argmax(confs[uyg])])
            elif son_px is not None:
                en_iyi_skor = -np.inf
                for i in np.flatnonzero(saha_ici):
                    px_hiz = float(np.linalg.norm(pts_px[i] - son_px) / dt_kare)
                    if px_hiz <= max_px_hiz:
                        skor = float(confs[i] - 0.002 * px_hiz)
                        if skor > en_iyi_skor:
                            en_iyi_skor = skor
                            sec_idx = int(i)
                if sec_idx is None:
                    uyg = np.flatnonzero(saha_ici & (confs >= yuksek_conf))
                    if len(uyg) > 0:
                        sec_idx = int(uyg[np.argmax(confs[uyg])])
        else:
            uyg = np.flatnonzero(saha_ici)
            if len(uyg) > 0:
                sec_idx = int(uyg[np.argmax(confs[uyg])])

        if sec_idx is None:
            continue
        sec_px[k] = pts_px[sec_idx].astype(np.float32)
        if np.isfinite(pts_xy[sec_idx]).all():
            sec_xy[k] = pts_xy[sec_idx].astype(np.float32)
            son_xy = pts_xy[sec_idx].copy()
        else:
            son_xy = None
        son_px = pts_px[sec_idx].copy()
        son_kare = k

    return sec_px, sec_xy


# ---------------------------------------------------------------- 4. Takım Kümeleme (SigLIP)
def govde_kirp(frame_bgr: np.ndarray, bbox: np.ndarray | tuple[float, float, float, float]) -> np.ndarray | None:
    """Oyuncu kutusundan forma gövdesini kırpar (üst %15-55 yükseklik, orta %20-80 genişlik, RGB)."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 12:
        return None
    cx1 = max(0, int(round(x1 + 0.20 * bw)))
    cx2 = min(w_img, int(round(x1 + 0.80 * bw)))
    cy1 = max(0, int(round(y1 + 0.15 * bh)))
    cy2 = min(h_img, int(round(y1 + 0.55 * bh)))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    return cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)


def takim_kumele(
    gommeler: np.ndarray,
    iz_idleri: np.ndarray,
    random_state: int = 0,
    iz_agirlik: dict[int, float] | None = None,
) -> dict[int, int]:
    """L2-normalleştirilmiş gömmeleri iz başına ortalayıp KMeans(2) ile 0/1 takım etiketi atar.

    `iz_agirlik` (`{track_id: kare_sayısı}`) verilirse KMeans `sample_weight` ile ağırlıklandırılır;
    böylece kısa/bulanık/örtüşen izler (`SNGS-022`: ağırlıksız %51,6 → ağırlıklı %93,2) küme merkezini çalamaz.
    """
    g = np.asarray(gommeler, dtype=np.float32)
    ids = np.asarray(iz_idleri, dtype=int)
    if len(g) == 0:
        return {}
    benzersiz = np.unique(ids)
    if len(benzersiz) < 2 or len(g) < 2:
        return {int(t): 0 for t in benzersiz}

    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
    iz_emb = np.stack([gn[ids == t].mean(axis=0) for t in benzersiz])
    iz_emb = iz_emb / np.maximum(np.linalg.norm(iz_emb, axis=1, keepdims=True), 1e-8)
    km = KMeans(n_clusters=2, n_init=20, random_state=random_state)
    if iz_agirlik is not None:
        w = np.array([max(float(iz_agirlik.get(int(t), 1.0)), 1e-6) for t in benzersiz], dtype=np.float64)
        etiket = km.fit(iz_emb, sample_weight=w).labels_
    else:
        etiket = km.fit_predict(iz_emb)
    return {int(t): int(c) for t, c in zip(benzersiz, etiket)}


def kaleci_ve_yon_kanoniklestir(tablo: pd.DataFrame) -> pd.DataFrame:
    """Takım 0 = sol yarıdaki takım, takım 1 = sağ yarıdaki takım; kaleciyi medyan `x`'e göre ata.

    `tablo` sütunları: `[kare, track_id, takim, rol, x, y]` (ortak format metre).
    """
    if tablo.empty:
        return tablo.copy()
    t = tablo.copy()

    # 1. Saha oyuncularında sol yarı -> 0, sağ yarı -> 1 kanonikleştirmesi
    oy = t[(t["rol"] == "oyuncu") & (t["takim"].isin([0, 1])) & np.isfinite(t["x"])]
    if not oy.empty:
        med = oy.groupby("takim")["x"].median()
        if 0 in med.index and 1 in med.index and float(med[0]) > float(med[1]):
            esleme = {0: 1, 1: 0}
            t.loc[t["takim"].isin([0, 1]), "takim"] = t.loc[t["takim"].isin([0, 1]), "takim"].map(esleme)

    # 2. Kaleci izlerini medyan saha x'ine göre (< 52.5 -> 0, >= 52.5 -> 1) ata
    kl = t[t["rol"] == "kaleci"]
    if not kl.empty:
        for tid, grp in kl.groupby("track_id"):
            gx = grp["x"].to_numpy(dtype=np.float64)
            gx = gx[np.isfinite(gx)]
            if len(gx) == 0:
                tk = -1
            else:
                tk = 0 if float(np.median(gx)) < (SAHA_X / 2.0) else 1
            t.loc[(t["rol"] == "kaleci") & (t["track_id"] == tid), "takim"] = tk

    t["takim"] = t["takim"].astype(int)
    return t


# ---------------------------------------------------------------- 5. Ana Ön Uç Sınıfı
class VideoOnUc:
    """Yerel RTX 5070 futbol ön ucu (çift YOLO + BoT-SORT + PnLCalib + SigLIP)."""

    def __init__(self, ayar: OnucAyar | None = None):
        self.ayar = ayar or OnucAyar()
        self.cihaz = _cihaz_coz(self.ayar.cihaz)
        self._oyuncu_model = None
        self._top_model = None
        self._siglip_model = None
        self._siglip_proc = None
        self._kalibrator = PnLKalibrator(self.ayar, cihaz=self.cihaz)

    def bosalt(self) -> None:
        self._oyuncu_model = None
        self._top_model = None
        self._siglip_model = None
        self._siglip_proc = None
        self._kalibrator.bosalt()
        _cuda_temizle(self.cihaz)

    def _yolo_tespit_et(
        self,
        kaynak: KareKaynagi,
        ilerleme_cb: IlerlemeCb | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Çift YOLO ile tüm kareleri tarar → `(oyuncu_kaleci_dets, top_oyuncu_dets, top_ozel_dets)`."""
        from ultralytics import YOLO

        model_dizin = Path(self.ayar.model_dizin)

        # 5a. Oyuncu/kaleci/hakem/top modeli
        if self._oyuncu_model is None:
            self._oyuncu_model = YOLO(str(model_dizin / "yolo-football-player-detection.pt"))
        oyuncu_dets: list[np.ndarray] = [np.empty((0, 6), dtype=np.float32) for _ in range(kaynak.n_kare)]
        top_a: list[np.ndarray] = [np.empty((0, 5), dtype=np.float32) for _ in range(kaynak.n_kare)]

        def _oyuncu_batch_isle(indis_b: list[int], kare_b: list[np.ndarray]) -> None:
            sonuc = self._oyuncu_model.predict(
                kare_b,
                imgsz=self.ayar.imgsz,
                conf=min(self.ayar.oyuncu_conf, self.ayar.top_conf),
                device=self.cihaz,
                verbose=False,
            )
            for idx, r in zip(indis_b, sonuc):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                conf = r.boxes.conf.cpu().numpy().astype(np.float32)
                cls = r.boxes.cls.cpu().numpy().astype(np.float32)
                # Takip için yalnız oyuncu + kaleci (hakem ve top hariç)
                om = np.isin(cls.astype(int), [CLS_OYUNCU, CLS_KALECI]) & (conf >= self.ayar.oyuncu_conf)
                if om.any():
                    oyuncu_dets[idx] = np.column_stack([xyxy[om], conf[om], cls[om]])
                tm = (cls.astype(int) == CLS_TOP) & (conf >= self.ayar.top_conf)
                if tm.any():
                    top_a[idx] = np.column_stack([xyxy[tm], conf[tm]])

        indis_buf: list[int] = []
        kare_buf: list[np.ndarray] = []
        bs_o = max(1, int(self.ayar.oyuncu_batch))
        for g, fr in kaynak.kareleri_oku():
            indis_buf.append(g)
            kare_buf.append(fr)
            if len(kare_buf) >= bs_o:
                _oyuncu_batch_isle(indis_buf, kare_buf)
                _ilerleme(
                    ilerleme_cb,
                    "tespit",
                    0.55 * (g + 1) / kaynak.n_kare,
                    f"Oyuncu tespiti ({g + 1}/{kaynak.n_kare})",
                )
                indis_buf.clear()
                kare_buf.clear()
        if kare_buf:
            _oyuncu_batch_isle(indis_buf, kare_buf)
        if not self.ayar.modelleri_tut:
            self._oyuncu_model = None
        _cuda_temizle(self.cihaz)

        # 5b. Özel top modeli
        if self._top_model is None:
            self._top_model = YOLO(str(model_dizin / "yolo-football-ball-detection.pt"))
        top_b: list[np.ndarray] = [np.empty((0, 5), dtype=np.float32) for _ in range(kaynak.n_kare)]

        def _top_batch_isle(indis_b: list[int], kare_b: list[np.ndarray]) -> None:
            sonuc = self._top_model.predict(
                kare_b,
                imgsz=self.ayar.imgsz,
                conf=self.ayar.top_conf,
                device=self.cihaz,
                verbose=False,
            )
            for idx, r in zip(indis_b, sonuc):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                conf = r.boxes.conf.cpu().numpy().astype(np.float32)
                top_b[idx] = np.column_stack([xyxy, conf])

        indis_buf.clear()
        kare_buf.clear()
        bs_t = max(1, int(self.ayar.top_batch))
        for g, fr in kaynak.kareleri_oku():
            indis_buf.append(g)
            kare_buf.append(fr)
            if len(kare_buf) >= bs_t:
                _top_batch_isle(indis_buf, kare_buf)
                _ilerleme(
                    ilerleme_cb,
                    "tespit",
                    0.55 + 0.45 * (g + 1) / kaynak.n_kare,
                    f"Top tespiti ({g + 1}/{kaynak.n_kare})",
                )
                indis_buf.clear()
                kare_buf.clear()
        if kare_buf:
            _top_batch_isle(indis_buf, kare_buf)
        if not self.ayar.modelleri_tut:
            self._top_model = None
        _cuda_temizle(self.cihaz)

        _ilerleme(ilerleme_cb, "tespit", 1.0, f"Tespit tamam ({kaynak.n_kare} kare)")
        return oyuncu_dets, top_a, top_b

    def _takip_et_ve_kirpim_sec(
        self,
        kaynak: KareKaynagi,
        oyuncu_dets: list[np.ndarray],
        ilerleme_cb: IlerlemeCb | None = None,
    ) -> tuple[list[dict], dict[int, str], list[tuple[int, np.ndarray]]]:
        """BoT-SORT ile oyuncu+kaleci izlerini çıkarır ve her saha oyuncusu izinden kırpım seçer."""
        import heapq
        from boxmot import BotSort, BotSortConfig

        cfg = BotSortConfig(
            use_embeddings=False,
            use_cmc=bool(self.ayar.takip_cmc),
            cmc_method=self.ayar.takip_cmc_yontem,
            min_hits=1,
            max_age=self.ayar.takip_max_age,
            max_lost_frames=self.ayar.takip_max_lost,
            track_high_thresh=self.ayar.takip_yuksek_esik,
            track_low_thresh=self.ayar.takip_dusuk_esik,
            new_track_thresh=self.ayar.takip_yeni_esik,
            det_thresh=self.ayar.takip_det_esik,
        )
        tracker = BotSort(config=cfg)

        gozlemler: list[dict] = []
        sinif_sayim: dict[int, dict[int, int]] = {}
        # Her iz için en yüksek (conf * sqrt(alan)) puanlı <= N kırpım: min-heap (skor, sayac, rgb_kirpim)
        kirpim_heap: dict[int, list[tuple[float, int, np.ndarray]]] = {}
        sayac = 0
        n_max = max(1, int(self.ayar.iz_basina_kirpim))

        for g, fr in kaynak.kareleri_oku():
            dets = oyuncu_dets[g]
            if len(dets) == 0:
                dets = np.empty((0, 6), dtype=np.float32)
            out = tracker.update(dets, fr)
            if out is not None and len(out) > 0:
                for row in out:
                    x1, y1, x2, y2, tid_f, conf_f, cls_f = row[:7]
                    tid = int(tid_f)
                    cls_i = int(round(float(cls_f)))
                    if cls_i not in (CLS_OYUNCU, CLS_KALECI):
                        continue
                    gozlemler.append(
                        dict(
                            kare=g,
                            track_id=tid,
                            cls=cls_i,
                            conf=float(conf_f),
                            x1=float(x1),
                            y1=float(y1),
                            x2=float(x2),
                            y2=float(y2),
                        )
                    )
                    cs = sinif_sayim.setdefault(tid, {})
                    cs[cls_i] = cs.get(cls_i, 0) + 1

                    if cls_i == CLS_OYUNCU:
                        alan = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
                        skor = float(conf_f) * float(np.sqrt(max(alan, 1.0)))
                        h = kirpim_heap.setdefault(tid, [])
                        if len(h) < n_max or skor > h[0][0]:
                            crop = govde_kirp(fr, (x1, y1, x2, y2))
                            if crop is not None:
                                sayac += 1
                                if len(h) < n_max:
                                    heapq.heappush(h, (skor, sayac, crop))
                                else:
                                    heapq.heapreplace(h, (skor, sayac, crop))

            if (g + 1) % 50 == 0 or g + 1 == kaynak.n_kare:
                _ilerleme(ilerleme_cb, "takip", (g + 1) / kaynak.n_kare, f"Takip ({g + 1}/{kaynak.n_kare})")

        # İz çoğunluk sınıfı
        iz_rol: dict[int, str] = {}
        for tid, cs in sinif_sayim.items():
            n_k = cs.get(CLS_KALECI, 0)
            n_o = cs.get(CLS_OYUNCU, 0)
            iz_rol[tid] = "kaleci" if n_k > n_o else "oyuncu"

        # Yalnız çoğunluğu saha oyuncusu olan izlerin kırpımlarını tut
        kirpimlar: list[tuple[int, np.ndarray]] = []
        for tid, h in kirpim_heap.items():
            if iz_rol.get(tid) != "oyuncu":
                continue
            for _, _, crop in h:
                kirpimlar.append((tid, crop))

        _ilerleme(ilerleme_cb, "takip", 1.0, f"Takip tamam: {len(iz_rol)} iz, {len(kirpimlar)} kırpım")
        return gozlemler, iz_rol, kirpimlar

    def _siglip_takim_ata(
        self,
        kirpimlar: list[tuple[int, np.ndarray]],
        ilerleme_cb: IlerlemeCb | None = None,
        iz_agirlik: dict[int, float] | None = None,
    ) -> dict[int, int]:
        """SigLIP vision encoder ile kırpım gömmelerini çıkarıp KMeans(2) takım etiketi üretir."""
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, SiglipVisionModel

        if not kirpimlar:
            return {}

        siglip_dizin = Path(self.ayar.model_dizin) / "siglip"
        dtype = torch.float16 if (self.ayar.siglip_fp16 and self.cihaz.startswith("cuda")) else torch.float32
        if self._siglip_proc is None:
            self._siglip_proc = AutoImageProcessor.from_pretrained(str(siglip_dizin), local_files_only=True)
        if self._siglip_model is None:
            self._siglip_model = SiglipVisionModel.from_pretrained(
                str(siglip_dizin), local_files_only=True, dtype=dtype
            ).to(self.cihaz)
            self._siglip_model.eval()
        else:
            self._siglip_model.to(self.cihaz)

        bs = max(1, int(self.ayar.siglip_batch))
        gomme_parcalari: list[np.ndarray] = []
        iz_idleri = np.array([tid for tid, _ in kirpimlar], dtype=int)
        toplam = len(kirpimlar)
        try:
            for s in range(0, toplam, bs):
                pils = [Image.fromarray(c) for _, c in kirpimlar[s:s + bs]]
                inp = self._siglip_proc(images=pils, return_tensors="pt")
                pv = inp["pixel_values"].to(self.cihaz, dtype=dtype)
                with torch.no_grad():
                    out = self._siglip_model(pixel_values=pv)
                    emb = out.pooler_output if out.pooler_output is not None else out.last_hidden_state.mean(dim=1)
                gomme_parcalari.append(emb.float().cpu().numpy())
                _ilerleme(
                    ilerleme_cb,
                    "takim",
                    (s + len(pils)) / toplam,
                    f"SigLIP takım kümeleme ({s + len(pils)}/{toplam})",
                )
        finally:
            if self.ayar.modelleri_tut and self._siglip_model is not None:
                self._siglip_model.to("cpu")
            else:
                self._siglip_model = None
                self._siglip_proc = None
            _cuda_temizle(self.cihaz)

        gommeler = np.vstack(gomme_parcalari)
        takim_map = takim_kumele(gommeler, iz_idleri, iz_agirlik=iz_agirlik)
        _ilerleme(ilerleme_cb, "takim", 1.0, f"Takım kümeleme tamam: {len(takim_map)} iz")
        return takim_map

    def isle(
        self,
        kaynak: str | Path,
        klip_id: str | None = None,
        ilerleme_cb: IlerlemeCb | None = None,
    ) -> OnucSonuc:
        """Video veya kare dizinini uçtan uca işler ve `OnucSonuc` döner."""
        import torch

        if self.cihaz.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        kk = KareKaynagi(
            kaynak,
            baslangic_kare=self.ayar.baslangic_kare,
            bitis_kare=self.ayar.bitis_kare,
            fps_varsayilan=self.ayar.fps_varsayilan,
        )
        kid = klip_id or (kk.yol.parent.name if kk.dizin_mi and kk.yol.name == "img1" else kk.yol.stem)
        t_bas = time.perf_counter()
        sureler: dict[str, float] = {}

        # 1. Çift YOLO tespiti
        t0 = time.perf_counter()
        oyuncu_dets, top_a, top_b = self._yolo_tespit_et(kk, ilerleme_cb)
        sureler["tespit_s"] = round(time.perf_counter() - t0, 3)

        # 2. Takip + kırpım toplama
        t0 = time.perf_counter()
        gozlemler, iz_rol, kirpimlar = self._takip_et_ve_kirpim_sec(kk, oyuncu_dets, ilerleme_cb)
        sureler["takip_s"] = round(time.perf_counter() - t0, 3)

        # 3. PnLCalib kalibrasyonu
        t0 = time.perf_counter()
        H_tum, kalib_ok, reproj, kalib_ozet = self._kalibrator.kalibre_et(kk, ilerleme_cb)
        sureler["kalibrasyon_s"] = round(time.perf_counter() - t0, 3)

        # 4. SigLIP takım kümelemesi (iz uzunluğu ağırlıklı)
        t0 = time.perf_counter()
        iz_agirlik: dict[int, float] = {}
        for o in gozlemler:
            tid = o["track_id"]
            iz_agirlik[tid] = iz_agirlik.get(tid, 0.0) + 1.0
        takim_map = self._siglip_takim_ata(kirpimlar, ilerleme_cb, iz_agirlik=iz_agirlik)
        sureler["siglip_s"] = round(time.perf_counter() - t0, 3)

        # 5. Birleşik top seçimi + saha izdüşümü + kanonikleştirme
        t0 = time.perf_counter()
        top_adaylari = [
            top_adaylari_birlestir(
                top_a[k], top_b[k], conf_esik=self.ayar.top_conf, nms_iou=self.ayar.top_nms_iou
            )
            for k in range(kk.n_kare)
        ]
        _, top_xy = top_kinematik_sec(
            top_adaylari,
            H_tum,
            fps=kk.fps,
            top_nokta_modu=self.ayar.top_nokta_modu,
            vmax_mps=self.ayar.top_vmax_mps,
            max_px_hiz=self.ayar.top_max_px_hiz,
            max_bosluk_kare=self.ayar.top_max_bosluk_kare,
            yuksek_conf=self.ayar.top_yuksek_conf,
            saha_pay=self.ayar.top_saha_pay,
        )

        satirlar = []
        if gozlemler:
            # Kareye göre gruplayıp tek matris çarpımıyla izdüşür
            kare_map: dict[int, list[dict]] = {}
            for o in gozlemler:
                kare_map.setdefault(o["kare"], []).append(o)
            for k, liste in kare_map.items():
                if not kalib_ok[k]:
                    continue
                alt_orta = np.array(
                    [[(o["x1"] + o["x2"]) * 0.5, o["y2"]] for o in liste], dtype=np.float64
                )
                saha_xy = nokta_izdusum(H_tum[k], alt_orta)
                for o, (sx, sy) in zip(liste, saha_xy):
                    if not (np.isfinite(sx) and np.isfinite(sy)):
                        continue
                    tid = o["track_id"]
                    rl = iz_rol.get(tid, "oyuncu")
                    tk = takim_map.get(tid, -1) if rl == "oyuncu" else -1
                    satirlar.append((k, tid, tk, rl, float(sx), float(sy)))

        for k in range(kk.n_kare):
            if np.isfinite(top_xy[k]).all():
                satirlar.append((k, -1, -1, "top", float(top_xy[k, 0]), float(top_xy[k, 1])))

        if satirlar:
            tablo = pd.DataFrame(satirlar, columns=["kare", "track_id", "takim", "rol", "x", "y"])
            tablo = kaleci_ve_yon_kanoniklestir(tablo)
            tablo = tablo.sort_values(["kare", "rol", "track_id"]).reset_index(drop=True)
        else:
            tablo = pd.DataFrame(columns=["kare", "track_id", "takim", "rol", "x", "y"])

        sureler["izdusum_s"] = round(time.perf_counter() - t0, 3)
        sureler["toplam_s"] = round(time.perf_counter() - t_bas, 3)
        sureler["efektif_fps"] = round(kk.n_kare / max(sureler["toplam_s"], 1e-6), 2)
        sureler["tepe_vram_mb"] = round(_vram_mb(), 1)

        meta = {
            "kaynak": str(kk.yol),
            "genislik": kk.genislik,
            "yukseklik": kk.yukseklik,
            "baslangic_kare": kk.baslangic_kare,
            "bitis_kare": kk.bitis_kare,
            "kalib_ozet": kalib_ozet,
            "ayar": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self.ayar).items()},
        }
        _ilerleme(ilerleme_cb, "bitti", 1.0, f"Tamamlandı ({sureler['toplam_s']:.1f} s, {sureler['efektif_fps']:.1f} fps)")
        return OnucSonuc(
            klip_id=kid,
            fps=kk.fps,
            n_kare=kk.n_kare,
            tablo=tablo,
            kalib_ok=kalib_ok,
            reproj_skor=reproj,
            H_img2pitch=H_tum,
            sure_ozet=sureler,
            meta=meta,
        )


# ---------------------------------------------------------------- 6. Çıktı Dönüşümü ve Kayıt
def ham_mac_cevir(sonuc: OnucSonuc, hz: float | None = 10.0) -> HamMac:
    """`OnucSonuc` → `gsr.ham_mac` ile BİREBİR aynı yapıda `HamMac`."""
    ham = gsr.ham_mac(sonuc.tablo, sonuc.n_kare, sonuc.klip_id, hz=None)
    if abs(sonuc.fps - gsr.FPS) > 1e-3:
        ham.fps = float(sonuc.fps)
        ham.t = np.arange(sonuc.n_kare, dtype=np.float64) / float(sonuc.fps)
    if hz is None:
        return ham
    from .ortak_format import yeniden_ornekle

    return yeniden_ornekle(ham, hz)


def onuc_kaydet(yol: str | Path, sonuc: OnucSonuc) -> Path:
    """25 Hz ham ön uç çıktısını kompakt `.npz` dosyasına kaydeder."""
    hedef = Path(yol)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    oy = sonuc.tablo[sonuc.tablo["rol"] != "top"]
    tp = sonuc.tablo[sonuc.tablo["rol"] == "top"]
    oy_rol_kod = (oy["rol"] == "kaleci").to_numpy(dtype=np.int8)
    np.savez_compressed(
        hedef,
        klip_id=np.array(sonuc.klip_id),
        fps=np.array(sonuc.fps, dtype=np.float64),
        n_kare=np.array(sonuc.n_kare, dtype=np.int32),
        oy_kare=oy["kare"].to_numpy(dtype=np.int32),
        oy_id=oy["track_id"].to_numpy(dtype=np.int32),
        oy_takim=oy["takim"].to_numpy(dtype=np.int8),
        oy_rol_kaleci=oy_rol_kod,
        oy_xy=oy[["x", "y"]].to_numpy(dtype=np.float32),
        top_kare=tp["kare"].to_numpy(dtype=np.int32),
        top_xy=tp[["x", "y"]].to_numpy(dtype=np.float32),
        kalib_ok=sonuc.kalib_ok.astype(bool),
        reproj_skor=sonuc.reproj_skor.astype(np.float32),
        H_img2pitch=sonuc.H_img2pitch.astype(np.float64),
        sure_ozet_json=np.array(json.dumps(sonuc.sure_ozet, ensure_ascii=False)),
        meta_json=np.array(json.dumps(sonuc.meta, ensure_ascii=False)),
    )
    return hedef


def onuc_yukle(yol: str | Path) -> OnucSonuc:
    """`onuc_kaydet` ile kaydedilmiş `.npz` dosyasından `OnucSonuc` geri yükler."""
    z = np.load(yol, allow_pickle=False)
    oy_df = pd.DataFrame(
        dict(
            kare=z["oy_kare"].astype(int),
            track_id=z["oy_id"].astype(int),
            takim=z["oy_takim"].astype(int),
            rol=np.where(z["oy_rol_kaleci"].astype(bool), "kaleci", "oyuncu"),
            x=z["oy_xy"][:, 0].astype(float) if len(z["oy_xy"]) else np.empty(0, dtype=float),
            y=z["oy_xy"][:, 1].astype(float) if len(z["oy_xy"]) else np.empty(0, dtype=float),
        )
    )
    tp_len = len(z["top_kare"])
    tp_df = pd.DataFrame(
        dict(
            kare=z["top_kare"].astype(int),
            track_id=np.full(tp_len, -1, dtype=int),
            takim=np.full(tp_len, -1, dtype=int),
            rol=np.full(tp_len, "top", dtype=object),
            x=z["top_xy"][:, 0].astype(float) if tp_len else np.empty(0, dtype=float),
            y=z["top_xy"][:, 1].astype(float) if tp_len else np.empty(0, dtype=float),
        )
    )
    tablo = pd.concat([oy_df, tp_df], ignore_index=True)
    if not tablo.empty:
        tablo = tablo.sort_values(["kare", "rol", "track_id"]).reset_index(drop=True)
    return OnucSonuc(
        klip_id=str(z["klip_id"].item()),
        fps=float(z["fps"].item()),
        n_kare=int(z["n_kare"].item()),
        tablo=tablo,
        kalib_ok=z["kalib_ok"].astype(bool),
        reproj_skor=z["reproj_skor"].astype(np.float32),
        H_img2pitch=z["H_img2pitch"].astype(np.float64),
        sure_ozet=json.loads(str(z["sure_ozet_json"].item())),
        meta=json.loads(str(z["meta_json"].item())),
    )


def video_isle(
    kaynak: str | Path,
    ayar: OnucAyar | None = None,
    klip_id: str | None = None,
    ilerleme_cb: IlerlemeCb | None = None,
) -> OnucSonuc:
    """Tek çağrıyla video veya kare dizinini işle."""
    return VideoOnUc(ayar).isle(kaynak, klip_id=klip_id, ilerleme_cb=ilerleme_cb)
