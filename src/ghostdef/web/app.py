"""Yerel FastAPI sunucusu (W2).

Kesin API sözleşmesi:
  - GET  /api/saglik
  - GET  /api/sahneler
  - GET  /api/maclar (outputs/mac3d/*.json meta özeti; maç modu)
  - POST /api/videolar (multipart/form-data)
  - GET  /api/isler/{is_id}
  - GET  /api/isler/{is_id}/olaylar (SSE)
  - GET  / -> src/ghostdef/web/static/index.html
  - /static, /web3d, /outputs/sahne3d, /outputs/mac3d (GZip)
"""
from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ghostdef.servis.video_servis import (
    IZINLI_UZANTILAR,
    MIN_SURE_S,
    SAHNE_DIZIN as VARS_SAHNE_DIZIN,
    IlerlemeOlayi,
    ServisAyar,
    VideoServis,
    guvenli_dosya_adi,
    sahne_listele,
)

KOK = Path(__file__).resolve().parents[3]
VARS_YUKLEME_DIZIN = KOK / "data" / "uploads"
VARS_STATIK_DIZIN = Path(__file__).resolve().parent / "static"
VARS_WEB3D_DIZIN = KOK / "web3d"
VARS_MAC_DIZIN = KOK / "outputs" / "mac3d"
VARS_PAS_DIZIN = KOK / "outputs" / "pas_demo"

_PARCA_BOYUT = 1024 * 1024  # 1 MiB akışlı okuma
_SSE_HEARTBEAT_S = 15.0
_MAKS_KAYIT_SAYISI = 100


@dataclass
class _IsKaydi:
    is_id: str
    dosya_adi: str
    durum: str = "bekliyor"  # bekliyor | calisiyor | tamamlandi | hata
    asama: str = "dogrulama"
    yuzde: float = 0.0
    mesaj: str = "Kuyruğa alındı..."
    baslangic_ts: float = field(default_factory=time.time)
    bitis_ts: float | None = None
    hata: str | None = None
    sonuc: dict[str, Any] | None = None
    surum: int = 0

    def sozluge(self) -> dict[str, Any]:
        bit = self.bitis_ts if self.bitis_ts is not None else time.time()
        return {
            "is_id": self.is_id,
            "dosya_adi": self.dosya_adi,
            "durum": self.durum,
            "asama": self.asama,
            "yuzde": round(float(self.yuzde), 4),
            "mesaj": self.mesaj,
            "baslangic_ts": float(self.baslangic_ts),
            "gecen_s": round(max(0.0, float(bit - self.baslangic_ts)), 2),
            "hata": self.hata,
            "sonuc": self.sonuc,
        }


def _gpu_bilgisi_oku() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"gpu_var": False, "gpu_adi": "", "vram_toplam_mb": 0}
        oz = torch.cuda.get_device_properties(0)
        return {
            "gpu_var": True,
            "gpu_adi": str(torch.cuda.get_device_name(0)),
            "vram_toplam_mb": int(oz.total_memory // (1024 * 1024)),
        }
    except Exception:
        return {"gpu_var": False, "gpu_adi": "", "vram_toplam_mb": 0}


def _opsiyonel_float(ham: str | None, alan_adi: str) -> float | None:
    if ham is None:
        return None
    s = str(ham).strip().replace(",", ".")
    if not s:
        return None
    try:
        val = float(s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz sayısal değer: {alan_adi}") from exc
    if not math.isfinite(val):
        raise HTTPException(status_code=400, detail=f"Sonlu olmayan değer reddedildi: {alan_adi}")
    return val


def _sse_satir(olay: str, veri: dict[str, Any]) -> str:
    return f"event: {olay}\ndata: {json.dumps(veri, ensure_ascii=False)}\n\n"


def _yeni_surum_bekle(kosul: threading.Condition, son_surum: int, isler: dict[str, _IsKaydi], is_id: str, zaman_asimi: float) -> tuple[int, dict[str, Any] | None]:
    with kosul:
        kayit = isler.get(is_id)
        if kayit is None:
            return son_surum, None
        if kayit.surum == son_surum and kayit.durum not in ("tamamlandi", "hata"):
            kosul.wait(timeout=zaman_asimi)
        kayit = isler.get(is_id)
        if kayit is None:
            return son_surum, None
        return kayit.surum, kayit.sozluge()


def uygulama_olustur(
    servis: VideoServis | None = None,
    sahne_dizin: str | Path | None = None,
    yukleme_dizin: str | Path | None = None,
    statik_dizin: str | Path | None = None,
    web3d_dizin: str | Path | None = None,
    maks_boyut_mb: int = 200,
    mac_dizin: str | Path | None = None,
    pas_dizin: str | Path | None = None,
) -> FastAPI:
    """Yapılandırılabilir FastAPI uygulaması fabrikası."""
    sahne_yol = Path(sahne_dizin) if sahne_dizin is not None else VARS_SAHNE_DIZIN
    yukleme_yol = Path(yukleme_dizin) if yukleme_dizin is not None else VARS_YUKLEME_DIZIN
    statik_yol = Path(statik_dizin) if statik_dizin is not None else VARS_STATIK_DIZIN
    web3d_yol = Path(web3d_dizin) if web3d_dizin is not None else VARS_WEB3D_DIZIN

    mac_yol = Path(mac_dizin) if mac_dizin is not None else VARS_MAC_DIZIN
    pas_yol = Path(pas_dizin) if pas_dizin is not None else VARS_PAS_DIZIN
    mac_yol.mkdir(parents=True, exist_ok=True)
    sahne_yol.mkdir(parents=True, exist_ok=True)
    yukleme_yol.mkdir(parents=True, exist_ok=True)
    statik_yol.mkdir(parents=True, exist_ok=True)

    aktif_servis = servis if servis is not None else VideoServis(cikti_dizini=sahne_yol)
    gpu_cache: dict[str, Any] | None = None

    # shortcut: iş kayıtları bellekte tutulur (yeniden başlatmada silinir); çok kullanıcılı/kalıcı kullanımda SQLite'a taşınmalı.
    durum_kilit = threading.Lock()
    durum_kosul = threading.Condition(durum_kilit)
    isler: dict[str, _IsKaydi] = {}
    rezerve_is_id: str | None = None

    app = FastAPI(title="Hayalet Savunma Yerel Sunucu", version="0.1.0")
    app.add_middleware(GZipMiddleware, minimum_size=1024)  # mac3d .bin ~15 MB

    @app.middleware("http")
    async def _kod_onbellek(istek, cagri):
        # Başlıksız JS modülleri tarayıcıda kestirimle önbelleğe alınıyor → güncellemeden sonra eski modül + yeni import hatası.
        # no-cache: her seferinde ETag ile yeniden doğrula (değişmediyse 304, ucuz).
        yanit = await cagri(istek)
        if istek.url.path == "/" or istek.url.path.startswith(("/static/", "/web3d/", "/outputs/pas_demo/")):
            yanit.headers.setdefault("Cache-Control", "no-cache")
        return yanit
    app.state.servis = aktif_servis
    app.state.sahne_dizin = sahne_yol
    app.state.yukleme_dizin = yukleme_yol
    app.state.statik_dizin = statik_yol
    app.state.web3d_dizin = web3d_yol
    app.state.maks_boyut_mb = int(maks_boyut_mb)

    def _aktif_id_getir() -> str | None:
        with durum_kilit:
            rid = rezerve_is_id
        return rid if rid is not None else aktif_servis.aktif_is_id()

    def _kayitlari_budala() -> None:
        if len(isler) <= _MAKS_KAYIT_SAYISI:
            return
        bitmis = [
            (k, v.baslangic_ts)
            for k, v in isler.items()
            if v.durum in ("tamamlandi", "hata")
        ]
        bitmis.sort(key=lambda x: x[1])
        fazla = len(isler) - _MAKS_KAYIT_SAYISI
        for k, _ in bitmis[:max(0, fazla)]:
            isler.pop(k, None)

    @app.get("/", include_in_schema=False)
    async def ana_sayfa():
        index_yolu = statik_yol / "index.html"
        if index_yolu.is_file():
            return FileResponse(index_yolu)
        return HTMLResponse(
            content=(
                "<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
                "<title>Hayalet Savunma</title></head><body>"
                "<h1>Arayüz dosyası henüz hazır değil</h1>"
                "<p><code>src/ghostdef/web/static/index.html</code> bulunamadı.</p>"
                "</body></html>"
            ),
            status_code=503,
        )

    @app.get("/api/saglik")
    async def saglik():
        nonlocal gpu_cache
        if gpu_cache is None:
            gpu_cache = _gpu_bilgisi_oku()
        return {
            "durum": "hazir",
            "gpu_var": gpu_cache["gpu_var"],
            "gpu_adi": gpu_cache["gpu_adi"],
            "vram_toplam_mb": gpu_cache["vram_toplam_mb"],
            "aktif_is_id": _aktif_id_getir(),
            "sahne_sayisi": len(sahne_listele(sahne_yol)),
        }

    @app.get("/api/sahneler")
    async def sahneler():
        return {"sahneler": sahne_listele(sahne_yol)}

    @app.get("/api/maclar")
    async def maclar():
        liste = []
        for yol in sorted(mac_yol.glob("*.json")):
            try:
                v = json.loads(yol.read_text(encoding="utf-8"))
                hz = float(v["hz"])
                if not (math.isfinite(hz) and hz > 0):
                    continue
                kayit = {
                    "mac": v["mac"], "takimlar": v["takimlar"], "n": int(v["n"]), "segment_sayisi": len(v["segmentler"]),
                    "sure_s": round(v["n"] / hz, 2), "veri_url": f"/outputs/mac3d/{yol.name}",
                    "ikili_url": f"/outputs/mac3d/{yol.stem}.bin",
                    "izleyici_url": f"/web3d/mac.html?mac={quote(yol.stem)}",  # dosya adı = maç kimliği; metadaki serbest metin URL'ye girmez
                }
                json.dumps(kayit, allow_nan=False)  # metada NaN/Inf varsa tüm liste 500 vermesin: bu kayıt atlanır (ValueError)
                liste.append(kayit)
            except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
                continue  # bozuk/eksik meta atlanır (sahne_listele gibi)
        return {"maclar": liste}

    @app.post("/api/videolar", status_code=202)
    async def video_yukle(
        dosya: UploadFile = File(...),
        baslangic_s: str | None = Form(None),
        bitis_s: str | None = Form(None),
        top_bosluk_s: str | None = Form("1.0"),
        hucum_gozlenen_esik: str | None = Form("0.5"),
    ):
        nonlocal rezerve_is_id

        try:
            orijinal_ad = guvenli_dosya_adi(dosya.filename or "")
            uzanti = Path(orijinal_ad).suffix.lower()
            if uzanti not in IZINLI_UZANTILAR:
                izinli = ", ".join(sorted(IZINLI_UZANTILAR))
                raise HTTPException(
                    status_code=400,
                    detail=f"Desteklenmeyen dosya uzantısı ({uzanti or 'yok'}). İzinli: {izinli}",
                )

            bas_val = _opsiyonel_float(baslangic_s, "baslangic_s")
            bit_val = _opsiyonel_float(bitis_s, "bitis_s")
            bosluk_val = _opsiyonel_float(top_bosluk_s, "top_bosluk_s")
            if bosluk_val is None:
                bosluk_val = 1.0
            esik_val = _opsiyonel_float(hucum_gozlenen_esik, "hucum_gozlenen_esik")
            if esik_val is None:
                esik_val = 0.5

            if bas_val is not None and bas_val < 0.0:
                raise HTTPException(status_code=400, detail="baslangic_s negatif olamaz.")
            if bit_val is not None and bit_val <= 0.0:
                raise HTTPException(status_code=400, detail="bitis_s pozitif olmalı.")
            if bas_val is not None and bit_val is not None:
                if bas_val >= bit_val:
                    raise HTTPException(status_code=400, detail="baslangic_s, bitis_s değerinden küçük olmalı.")
                if bit_val - bas_val < MIN_SURE_S:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Seçilen aralık en az {MIN_SURE_S:.1f} saniye olmalı.",
                    )
            if bosluk_val < 0.0:
                raise HTTPException(status_code=400, detail="top_bosluk_s negatif olamaz.")
            if not (0.0 <= esik_val <= 1.0):
                raise HTTPException(status_code=400, detail="hucum_gozlenen_esik [0, 1] aralığında olmalı.")

            is_id = uuid.uuid4().hex[:10]
            with durum_kilit:
                mevcut_aktif = rezerve_is_id or aktif_servis.aktif_is_id()
                if mevcut_aktif is not None or aktif_servis.mesgul_mu():
                    return JSONResponse(
                        status_code=409,
                        content={
                            "detail": "Şu an başka bir video işleniyor. Tamamlanmasını bekleyin.",
                            "aktif_is_id": mevcut_aktif,
                        },
                    )
                rezerve_is_id = is_id

            hedef_yol = (yukleme_yol.resolve() / f"{is_id}{uzanti}").resolve()
            if hedef_yol.parent != yukleme_yol.resolve():
                with durum_kilit:
                    if rezerve_is_id == is_id:
                        rezerve_is_id = None
                raise HTTPException(status_code=400, detail="Geçersiz yükleme yolu.")

            maks_bayt = int(maks_boyut_mb) * 1024 * 1024
            toplam = 0
            kayit_basladi = False
            try:
                with hedef_yol.open("wb") as cikti:
                    while True:
                        parca = await dosya.read(_PARCA_BOYUT)
                        if not parca:
                            break
                        toplam += len(parca)
                        if toplam > maks_bayt:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Video boyutu sınırı aşıyor (en fazla {maks_boyut_mb} MB).",
                            )
                        cikti.write(parca)
                if toplam == 0:
                    raise HTTPException(status_code=400, detail="Yüklenen video dosyası boş.")

                ayar = ServisAyar(
                    baslangic_s=bas_val,
                    bitis_s=bit_val,
                    top_bosluk_s=bosluk_val,
                    hucum_gozlenen_esik=esik_val,
                    maks_boyut_mb=int(maks_boyut_mb),
                )
                kayit = _IsKaydi(is_id=is_id, dosya_adi=orijinal_ad)
                with durum_kosul:
                    _kayitlari_budala()
                    isler[is_id] = kayit
                    durum_kosul.notify_all()
                kayit_basladi = True
            except Exception:
                hedef_yol.unlink(missing_ok=True)
                if not kayit_basladi:
                    with durum_kilit:
                        if rezerve_is_id == is_id:
                            rezerve_is_id = None
                raise

            def _isci() -> None:
                nonlocal rezerve_is_id

                def _ilerleme_cb(olay: IlerlemeOlayi) -> None:
                    with durum_kosul:
                        k = isler.get(is_id)
                        if k is None:
                            return
                        k.durum = "calisiyor"
                        k.asama = olay.asama
                        k.yuzde = float(olay.yuzde)
                        k.mesaj = olay.mesaj
                        k.surum += 1
                        durum_kosul.notify_all()

                try:
                    with durum_kosul:
                        k = isler.get(is_id)
                        if k is not None:
                            k.durum = "calisiyor"
                            k.mesaj = "Video işleme başlatılıyor..."
                            k.surum += 1
                            durum_kosul.notify_all()

                    sonuc = aktif_servis.is_calistir(
                        hedef_yol,
                        ayar,
                        is_id=is_id,
                        orijinal_ad=orijinal_ad,
                        ilerleme_cb=_ilerleme_cb,
                        mesgul_hata=True,
                    )
                    with durum_kosul:
                        k = isler.get(is_id)
                        if k is not None:
                            k.durum = "tamamlandi"
                            k.asama = "paketleme"
                            k.yuzde = 1.0
                            k.mesaj = f"Tamamlandı: {len(sonuc.bolumler)} bölüm üretildi."
                            k.bitis_ts = time.time()
                            k.sonuc = sonuc.sozluge()
                            k.surum += 1
                            durum_kosul.notify_all()
                except Exception as exc:
                    with durum_kosul:
                        k = isler.get(is_id)
                        if k is not None:
                            k.durum = "hata"
                            k.hata = str(exc)
                            k.mesaj = str(exc)
                            k.bitis_ts = time.time()
                            k.surum += 1
                            durum_kosul.notify_all()
                finally:
                    try:
                        hedef_yol.unlink(missing_ok=True)
                    except OSError:
                        pass
                    with durum_kilit:
                        if rezerve_is_id == is_id:
                            rezerve_is_id = None

            is_parcacigi = threading.Thread(target=_isci, name=f"ghostdef-job-{is_id}", daemon=True)
            try:
                is_parcacigi.start()
            except Exception as exc:
                hedef_yol.unlink(missing_ok=True)
                with durum_kosul:
                    k = isler.get(is_id)
                    if k is not None:
                        k.durum = "hata"
                        k.hata = f"Arka plan işi başlatılamadı: {exc}"
                        k.mesaj = k.hata
                        k.bitis_ts = time.time()
                        k.surum += 1
                    if rezerve_is_id == is_id:
                        rezerve_is_id = None
                    durum_kosul.notify_all()
                raise HTTPException(status_code=500, detail="İş başlatılamadı.") from exc

            return {"is_id": is_id, "durum": "bekliyor", "dosya_adi": orijinal_ad}
        finally:
            await dosya.close()

    @app.get("/api/isler/{is_id}")
    async def is_durumu(is_id: str):
        with durum_kilit:
            kayit = isler.get(is_id)
            if kayit is None:
                raise HTTPException(status_code=404, detail="İş bulunamadı.")
            return kayit.sozluge()

    @app.get("/api/isler/{is_id}/olaylar")
    async def is_olaylari(is_id: str):
        with durum_kilit:
            if is_id not in isler:
                raise HTTPException(status_code=404, detail="İş bulunamadı.")

        async def _uretici():
            son_surum = -1
            try:
                while True:
                    with durum_kilit:
                        kayit = isler.get(is_id)
                        if kayit is None:
                            return
                        anlik_surum = kayit.surum
                        anlik = kayit.sozluge()

                    if anlik_surum != son_surum:
                        son_surum = anlik_surum
                        if anlik["durum"] == "tamamlandi":
                            yield _sse_satir("tamamlandi", anlik)
                            return
                        if anlik["durum"] == "hata":
                            yield _sse_satir("hata", anlik)
                            return
                        yield _sse_satir("ilerleme", anlik)

                    yeni_surum, yeni = await asyncio.to_thread(
                        _yeni_surum_bekle, durum_kosul, son_surum, isler, is_id, _SSE_HEARTBEAT_S
                    )
                    if yeni is None:
                        return
                    if yeni_surum == son_surum and yeni["durum"] not in ("tamamlandi", "hata"):
                        yield ": ping\n\n"
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _uretici(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    app.mount("/static", StaticFiles(directory=str(statik_yol)), name="static")
    if web3d_yol.exists() and web3d_yol.is_dir():
        app.mount("/web3d", StaticFiles(directory=str(web3d_yol)), name="web3d")
    app.mount("/outputs/sahne3d", StaticFiles(directory=str(sahne_yol)), name="sahne3d")
    app.mount("/outputs/mac3d", StaticFiles(directory=str(mac_yol)), name="mac3d")
    if pas_yol.is_dir():   # pas demo sayfaları (web3d/pas*.html) veriyi buradan okur; dizin yoksa sessiz geç
        app.mount("/outputs/pas_demo", StaticFiles(directory=str(pas_yol)), name="pas_demo")

    return app


app = uygulama_olustur()
