"""Web'den bağımsız saf Python video işleme servisi (W1).

Bu modül hiçbir web kütüphanesini (`fastapi`, `starlette`, `uvicorn` vb.) import etmez;
yerel FastAPI sunucusuna ve ileride Streamlit'e doğrudan taşınabilir.
Ağır GPU bağımlılıkları (`torch`, `video_hayalet_v7`, `VideoOnUc`) yalnız iş çalıştırılırken
tembel (lazy) yüklenir.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

KOK = Path(__file__).resolve().parents[3]
SCRIPTS_DIZIN = KOK / "scripts"
SAHNE_DIZIN = KOK / "outputs" / "sahne3d"

IZINLI_UZANTILAR: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm"})
VARS_KAT = "J03WMX"
MIN_SURE_S = 5.0

_IS_ID_DESEN = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
_KONTROL_KAR_DESEN = re.compile(r"[\x00-\x1f\x7f]")

# Aşama ilerleme aralıkları [baslangic, bitis] (monotonic 0.0..1.0)
ASAMA_ARALIKLARI: dict[str, tuple[float, float]] = {
    "dogrulama": (0.00, 0.05),
    "sahne": (0.05, 0.10),
    "tespit": (0.10, 0.35),
    "takip": (0.35, 0.42),
    "kalibrasyon": (0.42, 0.72),
    "takim": (0.72, 0.78),
    "on_isleme": (0.78, 0.84),
    "doldurma": (0.84, 0.90),
    "hayalet": (0.90, 0.98),
    "paketleme": (0.98, 1.00),
}


class ServisHatasi(Exception):
    """Video servisi temel hata sınıfı."""


class VideoDogrulamaHatasi(ServisHatasi):
    """Girdi videosu veya ayarları doğrulama kurallarına uymadığında fırlatılır."""


class ServisMesgulHatasi(ServisHatasi):
    """GPU kilidi başka bir iş tarafından tutulurken fırlatılır."""

    def __init__(self, mesaj: str = "Şu an başka bir video işleniyor.", aktif_is_id: str | None = None):
        super().__init__(mesaj)
        self.aktif_is_id = aktif_is_id


@dataclass
class ServisAyar:
    """Video işleme servisi yapılandırması (V7.4 dondurulan varsayılanlarla uyumlu)."""

    kalib_adim: int = 5
    suzgec: float = 0.0
    top_bosluk_s: float = 1.0
    hucum_gozlenen_esik: float = 0.5
    min_temas_kare: int = 3
    min_sahip_pay: float = 0.65
    baslangic_s: float | None = None
    bitis_s: float | None = None
    maks_boyut_mb: int = 200
    maks_sure_s: float = 120.0
    kat: str = VARS_KAT
    tohum: int = 0
    kenar: int = 5
    cihaz: str = "cuda"
    transformer_dahil: bool = True


@dataclass
class IlerlemeOlayi:
    """Aşama ve `[0.0, 1.0]` ilerleme bilgisi taşıyan olay kaydı."""

    asama: str
    yuzde: float
    mesaj: str
    detay: dict[str, Any] | None = None

    def sozluge(self) -> dict[str, Any]:
        return {
            "asama": self.asama,
            "yuzde": round(float(self.yuzde), 4),
            "mesaj": self.mesaj,
            "detay": self.detay,
        }


@dataclass
class BolumOzeti:
    """Üretilen tek bir `sahne3d` bölümünün özet bilgisi."""

    ad: str
    dosya: str
    veri_url: str
    izleyici_url: str
    sure_s: float
    pencere_sayisi: int
    hucum_gozlenen: float
    hucum_takim: int
    baslangic_s: float
    bitis_s: float

    def sozluge(self) -> dict[str, Any]:
        return {
            "ad": self.ad,
            "dosya": self.dosya,
            "veri_url": self.veri_url,
            "izleyici_url": self.izleyici_url,
            "sure_s": round(float(self.sure_s), 2),
            "pencere_sayisi": int(self.pencere_sayisi),
            "hucum_gozlenen": round(float(self.hucum_gozlenen), 4),
            "hucum_takim": int(self.hucum_takim),
            "baslangic_s": round(float(self.baslangic_s), 2),
            "bitis_s": round(float(self.bitis_s), 2),
        }


@dataclass
class IsSonucu:
    """Tamamlanan bir video işleme işinin uçtan uca sonucu."""

    is_id: str
    video_adi: str
    video_sure_s: float
    islem_s: float
    kalib_ok_oran: float
    top_kapsama: float
    bolumler: list[BolumOzeti] = field(default_factory=list)
    atlanan_parcalar: list[dict[str, Any]] = field(default_factory=list)

    def sozluge(self) -> dict[str, Any]:
        return {
            "is_id": self.is_id,
            "video_adi": self.video_adi,
            "video_sure_s": round(float(self.video_sure_s), 2),
            "islem_s": round(float(self.islem_s), 2),
            "kalib_ok_oran": round(float(self.kalib_ok_oran), 4),
            "top_kapsama": round(float(self.top_kapsama), 4),
            "bolumler": [b.sozluge() for b in self.bolumler],
            "atlanan_parcalar": self.atlanan_parcalar,
        }


IlerlemeCb = Callable[[IlerlemeOlayi], None]
IsCalistirici = Callable[
    [str, Path, str, ServisAyar, dict[str, Any], float, Callable[[str, float, str, dict[str, Any] | None], None]],
    tuple[list[BolumOzeti], list[dict[str, Any]], float, float],
]


def _sonlu_mu(deger: Any) -> bool:
    return isinstance(deger, (int, float)) and not isinstance(deger, bool) and math.isfinite(float(deger))


def _fps_coz(metin: Any) -> float:
    if metin is None:
        return 0.0
    s = str(metin).strip()
    if not s or s.upper() == "N/A":
        return 0.0
    if "/" in s:
        parca = s.split("/", 1)
        try:
            pay = float(parca[0])
            payda = float(parca[1])
        except ValueError:
            return 0.0
        if payda == 0.0:
            return 0.0
        val = pay / payda
    else:
        try:
            val = float(s)
        except ValueError:
            return 0.0
    return val if math.isfinite(val) and val > 0.0 else 0.0


def _sure_coz(deger: Any) -> float:
    if deger is None:
        return 0.0
    s = str(deger).strip()
    if not s or s.upper() == "N/A":
        return 0.0
    try:
        val = float(s)
    except ValueError:
        return 0.0
    return val if math.isfinite(val) and val > 0.0 else 0.0


def guvenli_dosya_adi(ad: str) -> str:
    """Kullanıcı kaynaklı dosya adından dizin bileşenlerini ve kontrol karakterlerini temizler."""
    temiz = _KONTROL_KAR_DESEN.sub("", str(ad or "")).replace("\\", "/")
    temel = Path(temiz).name.strip()
    if not temel or temel in {".", ".."}:
        return "video.mp4"
    return temel[:160]


def _is_id_dogrula(is_id: str | None) -> str:
    if is_id is None:
        return uuid.uuid4().hex[:10]
    aday = str(is_id).strip()
    if not _IS_ID_DESEN.fullmatch(aday):
        raise VideoDogrulamaHatasi(f"Geçersiz iş kimliği: {is_id!r}")
    return aday


def _scripts_ekle() -> None:
    yol = str(SCRIPTS_DIZIN)
    if yol not in sys.path:
        sys.path.insert(0, yol)


def _guvenli_cikti_yolu(cikti_dizini: Path, dosya_adi: str) -> Path:
    """Çıktı dosyasının `cikti_dizini` dışına taşmasını engeller."""
    kok = cikti_dizini.resolve()
    hedef = (kok / dosya_adi).resolve()
    if hedef.parent != kok:
        raise ServisHatasi(f"Güvensiz çıktı dosya yolu reddedildi: {dosya_adi!r}")
    return hedef


def _atomik_json_yaz(hedef: Path, veri: dict[str, Any]) -> None:
    hedef.parent.mkdir(parents=True, exist_ok=True)
    icerik = json.dumps(veri, separators=(",", ":"), ensure_ascii=False)
    fd, tmp_yol = tempfile.mkstemp(dir=str(hedef.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(icerik)
        os.replace(tmp_yol, hedef)
    except Exception:
        try:
            os.unlink(tmp_yol)
        except OSError:
            pass
        raise


def _kaynak_sinifla(dosya_stem: str) -> str:
    ad = dosya_stem.lower()
    if ad.startswith("web_"):
        return "web"
    if "trt" in ad:
        return "trt"
    if ad.startswith("gsr_"):
        return "gsr"
    if ad.startswith("korner_"):
        return "korner"
    if ad.startswith("j03"):
        return "idsse"
    return "diger"


def video_bilgi_oku(video_yolu: str | Path) -> dict[str, Any]:
    """`ffprobe` (yoksa/başarısızsa `cv2.VideoCapture`) ile video temel özelliklerini okur."""
    yol = Path(video_yolu)
    if shutil.which("ffprobe") is not None:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(yol),
        ]
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if pr.returncode == 0 and pr.stdout.strip():
                veri = json.loads(pr.stdout)
                akislar = veri.get("streams") or []
                if akislar:
                    st = akislar[0]
                    genislik = int(st.get("width") or 0)
                    yukseklik = int(st.get("height") or 0)
                    fps = _fps_coz(st.get("avg_frame_rate")) or _fps_coz(st.get("r_frame_rate"))
                    sure_s = _sure_coz(st.get("duration")) or _sure_coz((veri.get("format") or {}).get("duration"))
                    nb_frames = 0
                    raw_nb = st.get("nb_frames")
                    if raw_nb is not None and str(raw_nb).isdigit():
                        nb_frames = int(raw_nb)
                    if genislik > 0 and yukseklik > 0 and sure_s > 0.0 and fps > 0.0:
                        if nb_frames <= 0:
                            nb_frames = int(round(sure_s * fps))
                        return {
                            "genislik": genislik,
                            "yukseklik": yukseklik,
                            "fps": float(fps),
                            "sure_s": float(sure_s),
                            "n_kare": nb_frames,
                        }
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, json.JSONDecodeError):
            pass

    # Yedek yol: OpenCV
    try:
        import cv2
    except ImportError as exc:
        raise VideoDogrulamaHatasi("Video okunamadı: ffprobe başarısız oldu ve OpenCV kullanılamıyor.") from exc

    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        raise VideoDogrulamaHatasi("Video dosyası açılamadı veya geçerli bir video akışı içermiyor.")
    try:
        genislik = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        yukseklik = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if genislik <= 0 or yukseklik <= 0 or not math.isfinite(fps) or fps <= 0.0 or n_kare <= 0:
        raise VideoDogrulamaHatasi("Video çözünürlük, fps veya kare sayısı bilgisi geçersiz.")
    sure_s = float(n_kare / fps)
    if not math.isfinite(sure_s) or sure_s <= 0.0:
        raise VideoDogrulamaHatasi("Video süresi geçersiz.")
    return {
        "genislik": genislik,
        "yukseklik": yukseklik,
        "fps": float(fps),
        "sure_s": sure_s,
        "n_kare": n_kare,
    }


def _ayar_dogrula(ayar: ServisAyar) -> None:
    if ayar.maks_boyut_mb <= 0:
        raise VideoDogrulamaHatasi("maks_boyut_mb pozitif olmalı.")
    if not _sonlu_mu(ayar.maks_sure_s) or ayar.maks_sure_s < MIN_SURE_S:
        raise VideoDogrulamaHatasi(f"maks_sure_s en az {MIN_SURE_S:.1f} saniye olmalı.")
    if ayar.kalib_adim < 1:
        raise VideoDogrulamaHatasi("kalib_adim en az 1 olmalı.")
    if not _sonlu_mu(ayar.suzgec) or ayar.suzgec < 0.0:
        raise VideoDogrulamaHatasi("suzgec negatif olamaz.")
    if not _sonlu_mu(ayar.top_bosluk_s) or ayar.top_bosluk_s < 0.0:
        raise VideoDogrulamaHatasi("top_bosluk_s negatif olamaz.")
    if not _sonlu_mu(ayar.hucum_gozlenen_esik) or not (0.0 <= float(ayar.hucum_gozlenen_esik) <= 1.0):
        raise VideoDogrulamaHatasi("hucum_gozlenen_esik [0, 1] aralığında olmalı.")
    if ayar.min_temas_kare < 0:
        raise VideoDogrulamaHatasi("min_temas_kare negatif olamaz.")
    if not _sonlu_mu(ayar.min_sahip_pay) or not (0.0 <= float(ayar.min_sahip_pay) <= 1.0):
        raise VideoDogrulamaHatasi("min_sahip_pay [0, 1] aralığında olmalı.")
    if ayar.kenar < 0:
        raise VideoDogrulamaHatasi("kenar negatif olamaz.")
    if ayar.baslangic_s is not None and (not _sonlu_mu(ayar.baslangic_s) or float(ayar.baslangic_s) < 0.0):
        raise VideoDogrulamaHatasi("Başlangıç saniyesi negatif olmayan sonlu bir sayı olmalı.")
    if ayar.bitis_s is not None and (not _sonlu_mu(ayar.bitis_s) or float(ayar.bitis_s) <= 0.0):
        raise VideoDogrulamaHatasi("Bitiş saniyesi pozitif ve sonlu bir sayı olmalı.")
    if ayar.baslangic_s is not None and ayar.bitis_s is not None:
        if float(ayar.baslangic_s) >= float(ayar.bitis_s):
            raise VideoDogrulamaHatasi("Başlangıç saniyesi bitiş saniyesinden küçük olmalı.")
        if float(ayar.bitis_s) - float(ayar.baslangic_s) < MIN_SURE_S:
            raise VideoDogrulamaHatasi(f"Seçilen aralık en az {MIN_SURE_S:.1f} saniye olmalı.")


def video_dogrula(video_yolu: str | Path, ayar: ServisAyar | None = None) -> dict[str, Any]:
    """Video dosyasını ve işleme ayarlarını doğrular; teknik metadata sözlüğü döner."""
    cfg = ayar or ServisAyar()
    _ayar_dogrula(cfg)

    yol = Path(video_yolu)
    if yol.suffix.lower() not in IZINLI_UZANTILAR:
        izinli = ", ".join(sorted(IZINLI_UZANTILAR))
        raise VideoDogrulamaHatasi(f"Desteklenmeyen dosya uzantısı ({yol.suffix or 'yok'}). İzinli: {izinli}")
    if not yol.exists() or not yol.is_file():
        raise VideoDogrulamaHatasi(f"Video dosyası bulunamadı: {yol.name}")

    boyut = yol.stat().st_size
    if boyut <= 0:
        raise VideoDogrulamaHatasi("Video dosyası boş.")
    maks_bayt = int(cfg.maks_boyut_mb) * 1024 * 1024
    if boyut > maks_bayt:
        raise VideoDogrulamaHatasi(
            f"Video boyutu sınırı aşıyor ({boyut / (1024 * 1024):.1f} MB > {cfg.maks_boyut_mb} MB)."
        )

    bilgi = video_bilgi_oku(yol)
    sure_s = float(bilgi["sure_s"])
    if sure_s < MIN_SURE_S:
        raise VideoDogrulamaHatasi(f"Video çok kısa ({sure_s:.1f} s). En az {MIN_SURE_S:.1f} saniye gerekli.")

    bas_s = 0.0 if cfg.baslangic_s is None else float(cfg.baslangic_s)
    if bas_s >= sure_s:
        raise VideoDogrulamaHatasi(f"Başlangıç ({bas_s:.1f} s) video süresinden ({sure_s:.1f} s) büyük veya eşit.")
    if cfg.bitis_s is not None and float(cfg.bitis_s) > sure_s + 0.25:
        raise VideoDogrulamaHatasi(f"Bitiş ({float(cfg.bitis_s):.1f} s) video süresini ({sure_s:.1f} s) aşıyor.")
    bit_s = sure_s if cfg.bitis_s is None else min(float(cfg.bitis_s), sure_s)
    etkili_sure = bit_s - bas_s
    if etkili_sure < MIN_SURE_S:
        raise VideoDogrulamaHatasi(
            f"İşlenecek aralık çok kısa ({etkili_sure:.1f} s). En az {MIN_SURE_S:.1f} saniye gerekli."
        )
    if etkili_sure > float(cfg.maks_sure_s):
        raise VideoDogrulamaHatasi(
            f"İşlenecek süre sınırı aşıyor ({etkili_sure:.1f} s > {float(cfg.maks_sure_s):.1f} s). "
            "Lütfen başlangıç/bitiş aralığı seçin."
        )

    kirpma_gerekli = cfg.baslangic_s is not None or cfg.bitis_s is not None
    return {
        **bilgi,
        "boyut_mb": round(boyut / (1024 * 1024), 2),
        "baslangic_s": round(bas_s, 3),
        "bitis_s": round(bit_s, 3),
        "etkili_sure_s": round(etkili_sure, 3),
        "kirpma_gerekli": kirpma_gerekli,
    }


def _video_kirp(kaynak: Path, hedef: Path, baslangic_s: float, sure_s: float) -> None:
    if shutil.which("ffmpeg") is None:
        raise ServisHatasi("Video kırpma için ffmpeg bulunamadı.")
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{baslangic_s:.3f}",
        "-i",
        str(kaynak),
        "-t",
        f"{sure_s:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(hedef),
    ]
    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ServisHatasi(f"Video kırpma çalıştırılamadı: {exc}") from exc
    if pr.returncode != 0 or not hedef.exists() or hedef.stat().st_size == 0:
        ayrinti = (pr.stderr or "").strip()[:300]
        raise ServisHatasi(f"Video kırpma başarısız oldu. {ayrinti}".strip())


def _cuda_onbellek_bosalt() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


class _IlerlemeTakipci:
    """Ham aşama oranlarını tekdüze (monotonic) `[0.0, 1.0]` servis olaylarına dönüştürür."""

    def __init__(self, cb: IlerlemeCb | None):
        self._cb = cb
        self._son_yuzde = 0.0

    def yay(self, asama: str, oran: float, mesaj: str, detay: dict[str, Any] | None = None) -> None:
        if asama == "bitti":
            # VideoOnUc kendi içinde 'bitti' gönderdiğinde servis henüz ön işleme/hayalet aşamalarındadır.
            asama = "on_isleme"
            oran = 0.0
        bas, bit = ASAMA_ARALIKLARI.get(asama, (self._son_yuzde, self._son_yuzde))
        kistirilmis = max(0.0, min(1.0, float(oran)))
        ham_yuzde = bas + kistirilmis * (bit - bas)
        self._son_yuzde = max(self._son_yuzde, min(1.0, ham_yuzde))
        if self._cb is not None:
            self._cb(IlerlemeOlayi(asama=asama, yuzde=self._son_yuzde, mesaj=mesaj, detay=detay))


def sahne_listele(sahne_dizin: str | Path | None = None) -> list[dict[str, Any]]:
    """`outputs/sahne3d/*.json` dosyalarını en yeniden eskiye listeler; bozuk JSON'ları atlar."""
    dizin = Path(sahne_dizin) if sahne_dizin is not None else SAHNE_DIZIN
    if not dizin.exists() or not dizin.is_dir():
        return []

    kayitlar: list[dict[str, Any]] = []
    for yol in dizin.glob("*.json"):
        if not yol.is_file() or yol.name.startswith("."):
            continue
        try:
            st = yol.stat()
            veri = json.loads(yol.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(veri, dict):
            continue
        t_dizi = veri.get("t")
        hz = veri.get("hz")
        if not isinstance(t_dizi, list) or not _sonlu_mu(hz) or float(hz) <= 0.0:
            continue
        n_kare = len(t_dizi)
        sure_s = round(n_kare / float(hz), 2)
        dosya = yol.name
        veri_url = f"/outputs/sahne3d/{dosya}"
        kayitlar.append(
            {
                "dosya": dosya,
                "ad": yol.stem,
                "veri_url": veri_url,
                "izleyici_url": f"/web3d/index.html?veri={veri_url}",
                "boyut_kb": round(st.st_size / 1024.0, 1),
                "degisim_ts": float(st.st_mtime),
                "sure_s": sure_s,
                "n_kare": n_kare,
                "kaynak": _kaynak_sinifla(yol.stem),
            }
        )
    kayitlar.sort(key=lambda x: x["degisim_ts"], reverse=True)
    return kayitlar


class VideoServis:
    """Tekil GPU kilidiyle V7 video → `sahne3d` JSON dönüştürme servisi."""

    def __init__(
        self,
        cikti_dizini: str | Path | None = None,
        calistirici: IsCalistirici | None = None,
    ):
        self.cikti_dizini = Path(cikti_dizini) if cikti_dizini is not None else SAHNE_DIZIN
        self._calistirici = calistirici
        self._gpu_kilit = threading.Lock()
        self._durum_kilit = threading.Lock()
        self._aktif_is_id: str | None = None

    def mesgul_mu(self) -> bool:
        return self._gpu_kilit.locked()

    def aktif_is_id(self) -> str | None:
        with self._durum_kilit:
            return self._aktif_is_id

    def _varsayilan_calistirici(
        self,
        is_id: str,
        islenen_video: Path,
        orijinal_ad: str,
        ayar: ServisAyar,
        bilgi: dict[str, Any],
        zaman_ofset_s: float,
        yay: Callable[[str, float, str, dict[str, Any] | None], None],
    ) -> tuple[list[BolumOzeti], list[dict[str, Any]], float, float]:
        import numpy as np
        import torch

        _scripts_ekle()
        import video_hayalet_v7 as vh7
        from ghostdef.data import gsr_on, video_giris as vg
        from ghostdef.data.ortak_format import N_TAKIM
        from sahne3d_aktar import aktar

        mod_cihaz = ayar.cihaz if (ayar.cihaz != "cuda" or torch.cuda.is_available()) else "cpu"

        yay("sahne", 0.1, "Sahne kesmeleri tespit ediliyor...", None)
        kesmeler = vg.kesme_kareleri(islenen_video, fps=float(bilgi["fps"]))
        yay("sahne", 1.0, f"{len(kesmeler)} sahne kesmesi bulundu.", {"n_kesme": int(len(kesmeler))})

        def _onuc_cb(asama: str, oran: float, mesaj: str) -> None:
            yay(asama, oran, mesaj, None)

        sonuc = vh7.onuc_calistir_veya_yukle(
            islenen_video,
            None,
            kalib_adim=ayar.kalib_adim,
            cihaz=mod_cihaz,
            yeniden=True,
            ilerleme_cb=_onuc_cb,
        )
        if abs(float(sonuc.fps) - float(bilgi["fps"])) > 0.05:
            kesmeler = vg.kesme_kareleri(islenen_video, fps=float(sonuc.fps))

        kalib_ok_oran = float(sonuc.kalib_ok.mean()) if sonuc.n_kare else 0.0
        yay("on_isleme", 0.15, "Geniş açı kareleri ve parçalar ayrılıyor...", None)
        oz = vh7.kare_ozellikleri_onuc(sonuc)
        neden = vg.genis_aci_neden(oz)
        par = vg.parcala(neden, kesmeler, min_kare=int(round(MIN_SURE_S * sonuc.fps)))
        par = par.assign(
            bas_s=(par.bas / sonuc.fps).round(2),
            sure_s=((par.bit - par.bas) / sonuc.fps).round(2),
        )
        par["parca"] = np.where(par.tur == "parca", np.cumsum(par.tur == "parca"), 0)

        sb = gsr_on.sablon_bilgi()
        atlanan_parcalar: list[dict[str, Any]] = []
        islenen_parcalar: list[tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        top_kapsamlar: list[float] = []

        par_satirlar = list(par.itertuples(index=False))
        toplam_par = max(len(par_satirlar), 1)
        for pi, p in enumerate(par_satirlar, 1):
            bas_s_orig = round(float(p.bas_s) + zaman_ofset_s, 2)
            bit_s_orig = round(float(p.bas_s + p.sure_s) + zaman_ofset_s, 2)
            if p.tur != "parca":
                atlanan_parcalar.append(
                    {
                        "baslangic_s": bas_s_orig,
                        "bitis_s": bit_s_orig,
                        "sure_s": round(float(p.sure_s), 2),
                        "tur": str(p.tur),
                        "neden": str(p.neden),
                    }
                )
                continue
            klip_ad = f"web_{is_id}_p{int(p.parca):02d}"
            yay(
                "on_isleme",
                0.2 + 0.75 * (pi / toplam_par),
                f"Parça {int(p.parca):02d} ön işleniyor ({bas_s_orig:.1f}–{bit_s_orig:.1f} s)...",
                None,
            )
            of, _top, liste, _ham, st = vh7.parca_isle_v7(
                int(p.bas),
                int(p.bit),
                sonuc,
                sb,
                klip_ad=klip_ad,
                top_ara_s=ayar.top_bosluk_s,
                suzgec=ayar.suzgec,
                top_suz_etkin=True,
                yon_kilitle=True,
                min_temas_kare=ayar.min_temas_kare,
                min_sahip_pay=ayar.min_sahip_pay,
            )
            top_kapsamlar.append(float(st["top_kapsam"]))
            if of is None:
                atlanan_parcalar.append(
                    {
                        "parca": int(p.parca),
                        "baslangic_s": bas_s_orig,
                        "bitis_s": bit_s_orig,
                        "sure_s": round(float(p.sure_s), 2),
                        "tur": "parca",
                        "neden": "pencere_yok",
                    }
                )
                continue
            islenen_parcalar.append((p, of, liste, st))

        top_kapsama = float(np.mean(top_kapsamlar)) if top_kapsamlar else 0.0
        yay("doldurma", 0.15, "Modeller yükleniyor (r1b kisa + d3_v)...", None)
        if not islenen_parcalar:
            yay("paketleme", 1.0, "Uygun oyun bölümü bulunamadı.", None)
            return [], atlanan_parcalar, kalib_ok_oran, top_kapsama

        modeller = None
        bolum_ozetleri: list[BolumOzeti] = []
        try:
            from video_degerlendir import kat_haritasi, uygula
            from video_model_doldur import KODLAR, video_yigini

            modeller, sab_o = vh7.modelleri_yukle(
                kat=ayar.kat, cihaz=mod_cihaz, transformer_dahil=ayar.transformer_dahil
            )
            L = vh7.L
            is_kuyrugu: list[tuple[Any, int, list[int], dict, dict, dict, np.ndarray, np.ndarray, np.ndarray, dict]] = []
            for pi, (p, of, liste, st) in enumerate(islenen_parcalar, 1):
                bas_s_orig = round(float(p.bas_s) + zaman_ofset_s, 2)
                bit_s_orig = round(float(p.bas_s + p.sure_s) + zaman_ofset_s, 2)
                yay(
                    "doldurma",
                    0.2 + 0.75 * (pi / len(islenen_parcalar)),
                    f"Parça {int(p.parca):02d} doldurma yığını hazırlanıyor...",
                    None,
                )
                eski, bos = kat_haritasi(of, sab_o)
                y_tum, _ = video_yigini(of, eski, bos, KODLAR["kisa"])
                u = uygula(of, eski, bos)
                oran = of["gorunur"][:, :N_TAKIM].reshape(len(liste["baslar"]), L, N_TAKIM).mean((1, 2))
                uygun = oran > float(ayar.hucum_gozlenen_esik)
                bolumler = vg.boluklere_ayir(liste["baslar"], liste["hucum"], uygun, gsr_on.ADIM)
                if not bolumler:
                    atlanan_parcalar.append(
                        {
                            "parca": int(p.parca),
                            "baslangic_s": bas_s_orig,
                            "bitis_s": bit_s_orig,
                            "sure_s": round(float(p.sure_s), 2),
                            "tur": "parca",
                            "neden": "hucum_gozlenen_orani_dusuk",
                        }
                    )
                    continue
                for bi, idx in enumerate(bolumler, 1):
                    is_kuyrugu.append((p, bi, idx, y_tum, of, u, eski, bos, oran, liste))

            if not is_kuyrugu:
                yay("paketleme", 1.0, "Hücum gözlenen oranı eşiğini geçen bölüm bulunamadı.", None)
                return [], atlanan_parcalar, kalib_ok_oran, top_kapsama

            self.cikti_dizini.mkdir(parents=True, exist_ok=True)
            uretilen_veri: list[tuple[str, dict[str, Any], BolumOzeti]] = []
            toplam_b = len(is_kuyrugu)
            for si, (p, bi, idx, y_tum, of, u, eski, bos, oran, liste) in enumerate(is_kuyrugu, 1):
                ad_json = f"web_{is_id}_p{int(p.parca):02d}_b{bi}"
                yay(
                    "hayalet",
                    (si - 0.5) / toplam_b,
                    f"Bölüm {si}/{toplam_b} için hayalet savunma üretiliyor...",
                    {"bolum": ad_json},
                )
                t0_s = float(p.bas / sonuc.fps) + zaman_ofset_s
                d_s, res = vh7.bolum_uret_v7(
                    idx,
                    y_tum,
                    of,
                    u,
                    modeller,
                    mod_cihaz,
                    ayar.tohum,
                    eski,
                    bos,
                    f"web_{is_id}",
                    t0_s,
                )
                js = aktar(d_s, 0, res["hayalet"], res["hucum"], res["uretilen"], kenar=ayar.kenar)
                if res["hayalet_tr"] is not None:
                    js["hayalet_transformer"] = aktar(d_s, 0, res["hayalet_tr"], kenar=ayar.kenar)["hayalet"]
                js["video"] = {
                    "ad": f"web_{is_id}",
                    "kaynak": orijinal_ad,
                    "on_uc": "v7_pnlcalib_yolo_botsort_siglip",
                    "parca": int(p.parca),
                    "bolum": bi,
                    "bas_kare": int(round(p.bas + liste["baslar"][idx[0]] * (sonuc.fps / gsr_on.HZ))),
                    "kat": ayar.kat,
                    "hucum_takim": int(liste["hucum"][idx[0]]),
                    "takim0_sol": bool(liste["takim0_sol"]),
                    "yon_yontemi": str(liste["yon_yontemi"]),
                    "pencere": len(idx),
                    "kalib_adim": ayar.kalib_adim,
                    "suzgec": ayar.suzgec,
                    "min_temas_kare": ayar.min_temas_kare,
                    "min_sahip_pay": ayar.min_sahip_pay,
                }
                hatalar = vh7.sahne3d_dogrula(js)
                if hatalar:
                    raise ServisHatasi(f"Üretilen sahne3d JSON doğrulamadan geçemedi ({ad_json}): {'; '.join(hatalar)}")

                sure_s = float(len(js["t"]) / float(js["hz"]))
                bas_s_bolum = float(js["t"][0])
                bit_s_bolum = bas_s_bolum + sure_s
                dosya_adi = f"{ad_json}.json"
                veri_url = f"/outputs/sahne3d/{dosya_adi}"
                ozet = BolumOzeti(
                    ad=ad_json,
                    dosya=dosya_adi,
                    veri_url=veri_url,
                    izleyici_url=f"/web3d/index.html?veri={veri_url}",
                    sure_s=sure_s,
                    pencere_sayisi=len(idx),
                    hucum_gozlenen=float(oran[idx].mean()),
                    hucum_takim=int(liste["hucum"][idx[0]]),
                    baslangic_s=bas_s_bolum,
                    bitis_s=bit_s_bolum,
                )
                uretilen_veri.append((dosya_adi, js, ozet))
                yay("hayalet", si / toplam_b, f"Bölüm {si}/{toplam_b} tamamlandı.", {"bolum": ad_json})

            for pi, (dosya_adi, js, ozet) in enumerate(uretilen_veri, 1):
                yay("paketleme", pi / len(uretilen_veri), f"Kaydediliyor: {dosya_adi}", None)
                hedef = _guvenli_cikti_yolu(self.cikti_dizini, dosya_adi)
                _atomik_json_yaz(hedef, js)
                bolum_ozetleri.append(ozet)
        finally:
            del modeller
            _cuda_onbellek_bosalt()

        return bolum_ozetleri, atlanan_parcalar, kalib_ok_oran, top_kapsama

    def is_calistir(
        self,
        video_yolu: str | Path,
        ayar: ServisAyar | None = None,
        *,
        is_id: str | None = None,
        orijinal_ad: str | None = None,
        ilerleme_cb: IlerlemeCb | None = None,
        mesgul_hata: bool = True,
    ) -> IsSonucu:
        """Videoyu tekil GPU kilidi altında uçtan uca işler ve `IsSonucu` döner."""
        cfg = ayar or ServisAyar()
        temiz_id = _is_id_dogrula(is_id)
        kaynak = Path(video_yolu)
        temiz_ad = guvenli_dosya_adi(orijinal_ad if orijinal_ad is not None else kaynak.name)

        alindi = self._gpu_kilit.acquire(blocking=not mesgul_hata)
        if not alindi:
            raise ServisMesgulHatasi(
                "Şu an başka bir video işleniyor. Tamamlanmasını bekleyin.",
                aktif_is_id=self.aktif_is_id(),
            )

        with self._durum_kilit:
            self._aktif_is_id = temiz_id

        t0 = time.perf_counter()
        takipci = _IlerlemeTakipci(ilerleme_cb)
        gecici_dizin: tempfile.TemporaryDirectory[str] | None = None
        try:
            takipci.yay("dogrulama", 0.2, "Video doğrulanıyor...", None)
            bilgi = video_dogrula(kaynak, cfg)
            zaman_ofset_s = 0.0
            islenen_video = kaynak

            if bilgi["kirpma_gerekli"]:
                takipci.yay(
                    "dogrulama",
                    0.65,
                    f"Video kırpılıyor ({bilgi['baslangic_s']:.1f}–{bilgi['bitis_s']:.1f} s)...",
                    None,
                )
                gecici_dizin = tempfile.TemporaryDirectory(prefix=f"ghostdef_{temiz_id}_")
                kirpilmis = Path(gecici_dizin.name) / "kesit.mp4"
                _video_kirp(kaynak, kirpilmis, float(bilgi["baslangic_s"]), float(bilgi["etkili_sure_s"]))
                islenen_video = kirpilmis
                zaman_ofset_s = float(bilgi["baslangic_s"])

            takipci.yay("dogrulama", 1.0, "Video doğrulandı.", {"sure_s": bilgi["etkili_sure_s"]})

            calistirici = self._calistirici or self._varsayilan_calistirici
            bolumler, atlanan_parcalar, kalib_ok_oran, top_kapsama = calistirici(
                temiz_id, islenen_video, temiz_ad, cfg, bilgi, zaman_ofset_s, takipci.yay
            )
            takipci.yay("paketleme", 1.0, f"Tamamlandı: {len(bolumler)} bölüm üretildi.", None)

            return IsSonucu(
                is_id=temiz_id,
                video_adi=temiz_ad,
                video_sure_s=float(bilgi["sure_s"]),
                islem_s=round(time.perf_counter() - t0, 2),
                kalib_ok_oran=float(kalib_ok_oran),
                top_kapsama=float(top_kapsama),
                bolumler=bolumler,
                atlanan_parcalar=atlanan_parcalar,
            )
        finally:
            if gecici_dizin is not None:
                gecici_dizin.cleanup()
            _cuda_onbellek_bosalt()
            with self._durum_kilit:
                self._aktif_is_id = None
            self._gpu_kilit.release()


def video_isle_servis(
    video_yolu: str | Path,
    ayar: ServisAyar | None = None,
    *,
    cikti_dizini: str | Path | None = None,
    is_id: str | None = None,
    orijinal_ad: str | None = None,
    ilerleme_cb: IlerlemeCb | None = None,
) -> IsSonucu:
    """Tek çağrıyla saf Python video işleme servisini çalıştırır."""
    servis = VideoServis(cikti_dizini=cikti_dizini)
    return servis.is_calistir(
        video_yolu,
        ayar,
        is_id=is_id,
        orijinal_ad=orijinal_ad,
        ilerleme_cb=ilerleme_cb,
        mesgul_hata=True,
    )
