"""Video Girişi V7 varlıklarını idempotent olarak indirir (modeller, GSR dev kareleri, TRT kesiti).

Kullanım:
    .venv/Scripts/python scripts/video_v7_indir.py --modeller
    .venv/Scripts/python scripts/video_v7_indir.py --gsr-dev
    .venv/Scripts/python scripts/video_v7_indir.py --trt --trt-baslangic 00:25:00 --trt-sure 75
    .venv/Scripts/python scripts/video_v7_indir.py --gsr-test-zip   # YALNIZ V7.5 (11,17 GB)

Var olan ve boyutu doğrulanan dosyalar atlanır (--yeniden ile üzerine yazılır).
Tüm çıktılar data/ altındadır (gitignore).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
MODEL_DIZIN = KOK / "data" / "modeller" / "video_v7"
SIGLIP_DIZIN = MODEL_DIZIN / "siglip"
PNLCALIB_REF_DIZIN = MODEL_DIZIN / "pnlcalib_ref"
GSR_KARELER_DIZIN = KOK / "data" / "raw" / "gsr" / "kareler"
GSR_TEST_ZIP = KOK / "data" / "raw" / "gsr" / "valid.zip"
TRT_KESIT = KOK / "data" / "raw" / "video" / "trt_tam_mac_kesit.mp4"

HF_OYUNCU_REPO = "martinjolif/yolo-football-player-detection"
HF_OYUNCU_DOSYA = "yolo-football-player-detection.pt"
HF_TOP_REPO = "martinjolif/yolo-football-ball-detection"
HF_TOP_DOSYA = "yolo-football-ball-detection.pt"
HF_SIGLIP_REPO = "google/siglip-base-patch16-224"
HF_SIGLIP_DESENLER = ["config.json", "model.safetensors", "preprocessor_config.json"]

PNLCALIB_SURUM_URL = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0"
PNLCALIB_AGIRLIKLAR = {
    "SV_kp": 264_964_645,
    "SV_lines": 264_857_893,
}
PNLCALIB_RAW_URL = "https://raw.githubusercontent.com/mguti97/PnLCalib/main"
PNLCALIB_REF_DOSYALAR = [
    "LICENSE",
    "README.md",
    "inference.py",
    "config/hrnetv2_w48.yaml",
    "config/hrnetv2_w48_l.yaml",
    "model/cls_hrnet.py",
    "model/cls_hrnet_l.py",
    "utils/utils_calib.py",
    "utils/utils_heatmap.py",
    "utils/utils_optimize.py",
]

GSR_VALID_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/valid.zip"
GSR_DEV_KLIPLER = ("SNGS-021", "SNGS-022", "SNGS-023")

TRT_SORGULAR = [
    "UEFA Gençlik Ligi Final Trabzonspor U19 Barcelona U19 Maçın Tamamı TRT Spor",
    "2025 Kadınlar Avrupa Şampiyonası Elemeleri Türkiye 2-1 Macaristan Maçın tamamı TRT SPOR",
]


def _mb(bayt: int) -> str:
    return f"{bayt / (1024 * 1024):.1f} MB"


def _url_indir(
    url: str,
    hedef: Path,
    beklenen_boyut: int | None = None,
    yeniden: bool = False,
    devam_et: bool = False,
    tekrar: int = 3,
) -> None:
    """Akışlı HTTPS indirme; .part ile atomik taşıma ve isteğe bağlı Range devam."""
    if not yeniden and hedef.exists():
        boyut = hedef.stat().st_size
        if boyut > 0 and (beklenen_boyut is None or boyut == beklenen_boyut):
            print(f"var: {hedef} ({_mb(boyut)})")
            return
        print(f"uyarı: {hedef} boyutu beklenmeyen ({boyut} != {beklenen_boyut}), yeniden indiriliyor")

    hedef.parent.mkdir(parents=True, exist_ok=True)
    gecici = hedef.with_name(hedef.name + ".part")
    if yeniden and gecici.exists():
        gecici.unlink()

    for deneme in range(1, tekrar + 1):
        try:
            baslangic = gecici.stat().st_size if (devam_et and gecici.exists()) else 0
            headers = {"User-Agent": "ghostdef-video-v7"}
            if baslangic > 0:
                headers["Range"] = f"bytes={baslangic}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as yanit:
                durum = getattr(yanit, "status", 200)
                if baslangic > 0 and durum != 206:
                    # Sunucu Range desteklemediyse sıfırdan yaz
                    baslangic = 0
                toplam_hdr = yanit.headers.get("Content-Length")
                toplam = (baslangic + int(toplam_hdr)) if toplam_hdr else beklenen_boyut
                mod = "ab" if baslangic > 0 else "wb"
                inen = baslangic
                son_yazdir = time.monotonic()
                print(f"indiriliyor: {hedef.name} ({url})")
                with open(gecici, mod) as fp:
                    while True:
                        parca = yanit.read(1024 * 1024)
                        if not parca:
                            break
                        fp.write(parca)
                        inen += len(parca)
                        simdi = time.monotonic()
                        if simdi - son_yazdir >= 5.0:
                            oran = f" ({100.0 * inen / toplam:.1f}%)" if toplam else ""
                            print(f"  {_mb(inen)}{oran}", flush=True)
                            son_yazdir = simdi
            boyut = gecici.stat().st_size
            if beklenen_boyut is not None and boyut != beklenen_boyut:
                raise IOError(f"eksik indirme: {boyut} != {beklenen_boyut}")
            if boyut == 0:
                raise IOError("boş dosya indi")
            gecici.replace(hedef)
            print(f"tamam: {hedef} ({_mb(boyut)})")
            return
        except Exception as exc:
            print(f"hata (deneme {deneme}/{tekrar}): {hedef.name} -> {exc}")
            if deneme == tekrar:
                raise
            time.sleep(2.0 * deneme)


def modeller_indir(yeniden: bool = False) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    MODEL_DIZIN.mkdir(parents=True, exist_ok=True)

    # 1. YOLO oyuncu ve top ağırlıkları
    for repo, dosya in [(HF_OYUNCU_REPO, HF_OYUNCU_DOSYA), (HF_TOP_REPO, HF_TOP_DOSYA)]:
        hedef = MODEL_DIZIN / dosya
        if not yeniden and hedef.exists() and hedef.stat().st_size > 0:
            print(f"var: {hedef} ({_mb(hedef.stat().st_size)})")
        else:
            print(f"indiriliyor (HF): {repo}/{dosya}")
            yol = hf_hub_download(
                repo_id=repo,
                filename=dosya,
                local_dir=str(MODEL_DIZIN),
                force_download=yeniden,
            )
            print(f"tamam: {yol} ({_mb(Path(yol).stat().st_size)})")

    # 2. PnLCalib v1.0.0 ağırlıkları
    for ad, boyut in PNLCALIB_AGIRLIKLAR.items():
        _url_indir(
            url=f"{PNLCALIB_SURUM_URL}/{ad}",
            hedef=MODEL_DIZIN / ad,
            beklenen_boyut=boyut,
            yeniden=yeniden,
            devam_et=True,
        )

    # 3. PnLCalib referans kaynak dosyaları (V7.2 incelemesi için)
    for goreli in PNLCALIB_REF_DOSYALAR:
        _url_indir(
            url=f"{PNLCALIB_RAW_URL}/{goreli}",
            hedef=PNLCALIB_REF_DIZIN / goreli,
            yeniden=yeniden,
        )

    # 4. SigLIP vision encoder (yalnız safetensors + config + preprocessor_config)
    siglip_hazir = all(
        (SIGLIP_DIZIN / ad).exists() and (SIGLIP_DIZIN / ad).stat().st_size > 0
        for ad in HF_SIGLIP_DESENLER
    )
    if not yeniden and siglip_hazir:
        toplam = sum((SIGLIP_DIZIN / ad).stat().st_size for ad in HF_SIGLIP_DESENLER)
        print(f"var: {SIGLIP_DIZIN} ({_mb(toplam)})")
    else:
        SIGLIP_DIZIN.mkdir(parents=True, exist_ok=True)
        print(f"indiriliyor (HF): {HF_SIGLIP_REPO} -> {SIGLIP_DIZIN}")
        snapshot_download(
            repo_id=HF_SIGLIP_REPO,
            local_dir=str(SIGLIP_DIZIN),
            allow_patterns=HF_SIGLIP_DESENLER,
            force_download=yeniden,
        )
        toplam = sum((SIGLIP_DIZIN / ad).stat().st_size for ad in HF_SIGLIP_DESENLER if (SIGLIP_DIZIN / ad).exists())
        print(f"tamam: {SIGLIP_DIZIN} ({_mb(toplam)})")


def _gsr_hedef_yolu(uye_adi: str) -> tuple[str, Path] | None:
    parcalar = Path(uye_adi).parts
    klip = next((k for k in GSR_DEV_KLIPLER if k in parcalar), None)
    if klip is None:
        return None
    if "img1" not in parcalar:
        return None
    if not uye_adi.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    idx = parcalar.index(klip)
    goreli = Path(*parcalar[idx:])
    return klip, GSR_KARELER_DIZIN / goreli


def _gsr_aralik_indir(
    url: str,
    bas: int,
    bit: int,
    session,
    tekrar: int = 3,
) -> bytes:
    """Tek bir ardışık byte aralığını yeniden denemeyle indirir."""
    headers = {"Range": f"bytes={bas}-{bit}"}
    beklenen = bit - bas + 1
    for deneme in range(1, tekrar + 1):
        try:
            with session.get(url, headers=headers, stream=True, timeout=120) as yanit:
                if yanit.status_code not in (200, 206):
                    raise IOError(f"beklenmeyen HTTP durum: {yanit.status_code}")
                parcalar = []
                inen = 0
                for chunk in yanit.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        parcalar.append(chunk)
                        inen += len(chunk)
                veri = b"".join(parcalar)
                if len(veri) != beklenen:
                    raise IOError(f"eksik aralık verisi: {len(veri)} != {beklenen}")
                return veri
        except Exception as exc:
            print(f"  aralık indirme hatası ({deneme}/{tekrar}): {exc}")
            if deneme == tekrar:
                raise
            time.sleep(2.0 * deneme)
    raise RuntimeError("ulaşılamaz")


def _zip_uyesi_coz(tampon: bytes, goreli_bas: int, bilgi) -> bytes:
    """Merkez dizinden bilinen ZipInfo için yerel başlığı atlayıp veriyi çözer ve CRC doğrular."""
    import struct
    import zipfile
    import zlib

    # Yerel dosya başlığı: 30 bayt, sabit imza PK\x03\x04
    imza = tampon[goreli_bas : goreli_bas + 4]
    if imza != b"PK\x03\x04":
        raise ValueError(f"geçersiz yerel ZIP başlığı ({bilgi.filename}): {imza!r}")
    _, _, _, _, _, _, _, _, _, ad_uzunluk, ek_uzunluk = struct.unpack(
        "<IHHHHHIIIHH", tampon[goreli_bas : goreli_bas + 30]
    )
    veri_bas = goreli_bas + 30 + ad_uzunluk + ek_uzunluk
    ham = tampon[veri_bas : veri_bas + bilgi.compress_size]
    if bilgi.compress_type == zipfile.ZIP_STORED:
        veri = ham
    elif bilgi.compress_type == zipfile.ZIP_DEFLATED:
        veri = zlib.decompress(ham, -zlib.MAX_WBITS)
    else:
        raise NotImplementedError(f"desteklenmeyen sıkıştırma türü: {bilgi.compress_type}")
    if len(veri) != bilgi.file_size:
        raise ValueError(f"boyut uyuşmazlığı ({bilgi.filename}): {len(veri)} != {bilgi.file_size}")
    if (zlib.crc32(veri) & 0xFFFFFFFF) != (bilgi.CRC & 0xFFFFFFFF):
        raise ValueError(f"CRC hatası ({bilgi.filename})")
    return veri


def gsr_dev_indir(yeniden: bool = False) -> None:
    import requests
    from remotezip import RemoteZip

    GSR_KARELER_DIZIN.mkdir(parents=True, exist_ok=True)
    print(f"remotezip açılıyor: {GSR_VALID_URL}")
    session = requests.Session()
    session.headers.update({"User-Agent": "ghostdef-video-v7"})
    with RemoteZip(GSR_VALID_URL, session=session) as zf:
        klip_uyeler: dict[str, list[tuple[object, Path]]] = {k: [] for k in GSR_DEV_KLIPLER}
        for bilgi in zf.infolist():
            if bilgi.is_dir():
                continue
            eslesme = _gsr_hedef_yolu(bilgi.filename)
            if eslesme is not None:
                klip, hedef = eslesme
                klip_uyeler[klip].append((bilgi, hedef))

        toplam_secilen = sum(len(v) for v in klip_uyeler.values())
        if toplam_secilen == 0:
            ornekler = [b.filename for b in zf.infolist()[:15]]
            raise RuntimeError(f"GSR dev klipleri bulunamadı! İlk üyeler: {ornekler}")

        # İndirilecek klipler için ardışık tek Range isteği at (bağlantı kopmasını önler)
        toplam_kare = 0
        toplam_bayt = 0
        for klip in GSR_DEV_KLIPLER:
            uyeler = sorted(klip_uyeler[klip], key=lambda x: x[0].header_offset)
            eksik = [
                (b, h)
                for b, h in uyeler
                if yeniden or not (h.exists() and h.stat().st_size == b.file_size)
            ]
            klip_bayt = sum(b.file_size for b, _ in uyeler)
            toplam_kare += len(uyeler)
            toplam_bayt += klip_bayt
            if not eksik:
                print(f"var {klip}: {len(uyeler)} kare, {_mb(klip_bayt)}")
                continue

            min_off = min(b.header_offset for b, _ in eksik)
            # Her yerel başlık için 4 KB güvenli üst pay
            max_end = max(b.header_offset + b.compress_size + len(b.filename.encode("utf-8")) + 4096 for b, _ in eksik)
            # Toplam aralığı gereksiz şişirmemek için çok geniş boşluk varsa dosya dosya oku
            sum_comp = sum(b.compress_size for b, _ in eksik)
            print(f"indiriliyor {klip}: {len(eksik)}/{len(uyeler)} kare ({_mb(max_end - min_off)})", flush=True)
            if (max_end - min_off) <= sum_comp * 1.25 + 8 * 1024 * 1024:
                tampon = _gsr_aralik_indir(GSR_VALID_URL, min_off, max_end, session)
                for bilgi, hedef in eksik:
                    veri = _zip_uyesi_coz(tampon, bilgi.header_offset - min_off, bilgi)
                    hedef.parent.mkdir(parents=True, exist_ok=True)
                    gecici = hedef.with_name(hedef.name + ".part")
                    gecici.write_bytes(veri)
                    gecici.replace(hedef)
            else:
                for bilgi, hedef in eksik:
                    veri = zf.read(bilgi.filename)
                    hedef.parent.mkdir(parents=True, exist_ok=True)
                    gecici = hedef.with_name(hedef.name + ".part")
                    gecici.write_bytes(veri)
                    gecici.replace(hedef)
            print(f"tamam {klip}: {len(uyeler)} kare, {_mb(klip_bayt)}", flush=True)

    print(f"tamam GSR dev: {toplam_kare} kare, {_mb(toplam_bayt)} -> {GSR_KARELER_DIZIN}")


def gsr_test_zip_indir(yeniden: bool = False) -> None:
    print("UYARI: tam valid.zip (~11,17 GB) indiriliyor...")
    _url_indir(GSR_VALID_URL, GSR_TEST_ZIP, yeniden=yeniden, devam_et=True)


def _saniye_coz(deger: str) -> int:
    parcalar = [int(p) for p in deger.split(":")]
    if len(parcalar) == 3:
        return parcalar[0] * 3600 + parcalar[1] * 60 + parcalar[2]
    if len(parcalar) == 2:
        return parcalar[0] * 60 + parcalar[1]
    return parcalar[0]


def _hhmmss(saniye: int) -> str:
    sa = saniye // 3600
    dk = (saniye % 3600) // 60
    sn = saniye % 60
    return f"{sa:02d}:{dk:02d}:{sn:02d}"


def _trt_video_bul(ozel_url: str | None = None) -> dict:
    import yt_dlp

    ydl_opt = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    if ozel_url:
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
            bilgi = ydl.extract_info(ozel_url, download=False)
            return {
                "url": bilgi.get("webpage_url") or ozel_url,
                "title": bilgi.get("title", ""),
                "channel": bilgi.get("channel") or bilgi.get("uploader", ""),
                "duration": bilgi.get("duration") or 0,
            }

    for sorgu in TRT_SORGULAR:
        print(f"aranıyor: {sorgu}")
        with yt_dlp.YoutubeDL(ydl_opt) as ydl:
            sonuc = ydl.extract_info(f"ytsearch8:{sorgu}", download=False)
        adaylar = []
        for entry in (sonuc or {}).get("entries") or []:
            if not entry:
                continue
            sure = entry.get("duration") or 0
            baslik = entry.get("title") or ""
            kanal = entry.get("channel") or entry.get("uploader") or ""
            # Tam maç için >= 60 dk adaylara öncelik ver
            trt_puan = 1 if "trt" in (kanal + " " + baslik).lower() else 0
            tam_puan = 1 if sure >= 3600 else 0
            adaylar.append((tam_puan, trt_puan, sure, entry))
        adaylar.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        for tam_puan, trt_puan, sure, entry in adaylar:
            if tam_puan == 0:
                continue
            url = entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}"
            if not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={entry['id']}"
            try:
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
                    detay = ydl.extract_info(url, download=False)
                return {
                    "url": detay.get("webpage_url") or url,
                    "title": detay.get("title", ""),
                    "channel": detay.get("channel") or detay.get("uploader", ""),
                    "duration": detay.get("duration") or sure,
                    "formats": detay.get("formats") or [],
                }
            except Exception as exc:
                print(f"  erişilemedi ({url}): {exc}")
    raise RuntimeError("Uygun erişilebilir TRT tam-maç videosu bulunamadı.")


def trt_kesit_indir(
    baslangic_str: str = "00:25:00",
    sure_s: int = 75,
    ozel_url: str | None = None,
    yeniden: bool = False,
) -> None:
    if not yeniden and TRT_KESIT.exists() and TRT_KESIT.stat().st_size > 0:
        print(f"var: {TRT_KESIT} ({_mb(TRT_KESIT.stat().st_size)})")
        return

    bilgi = _trt_video_bul(ozel_url)
    bas_s = _saniye_coz(baslangic_str)
    bit_s = bas_s + sure_s
    if bilgi["duration"] and bit_s >= bilgi["duration"]:
        raise ValueError(f"Kesit aralığı ({bas_s}-{bit_s}) video süresini ({bilgi['duration']}) aşıyor.")

    print(f"seçildi: {bilgi['title']} | {bilgi['channel']} | süre={bilgi['duration']} s | {bilgi['url']}")
    TRT_KESIT.parent.mkdir(parents=True, exist_ok=True)
    ham_dosya = TRT_KESIT.with_name("trt_tam_mac_ham.mp4")
    gecici_cikti = TRT_KESIT.with_name(TRT_KESIT.name + ".part.mp4")
    for p in (ham_dosya, gecici_cikti):
        if p.exists():
            p.unlink()

    bolum = f"*{_hhmmss(bas_s)}-{_hhmmss(bit_s)}"
    yt_cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "--merge-output-format",
        "mp4",
        "--download-sections",
        bolum,
        "--force-keyframes-at-cuts",
        "-o",
        str(ham_dosya),
        bilgi["url"],
    ]
    print(f"indiriliyor kesit {bolum}...")
    subprocess.run(yt_cmd, check=True)
    if not ham_dosya.exists():
        # Farklı uzantıyla inmiş olabilir
        adaylar = sorted(TRT_KESIT.parent.glob("trt_tam_mac_ham.*"))
        if not adaylar:
            raise FileNotFoundError("yt-dlp kesit dosyasını oluşturmadı")
        ham_dosya = adaylar[0]

    # Tutarlı H.264 25 fps MP4'e dönüştür (OpenCV + tarayıcı uyumlu)
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(ham_dosya),
        "-t",
        str(sure_s),
        "-r",
        "25",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(gecici_cikti),
    ]
    subprocess.run(ff_cmd, check=True)
    gecici_cikti.replace(TRT_KESIT)
    if ham_dosya.exists():
        ham_dosya.unlink()

    meta_yol = TRT_KESIT.with_suffix(".meta.json")
    meta = {
        "url": bilgi["url"],
        "title": bilgi["title"],
        "channel": bilgi["channel"],
        "duration_s": bilgi["duration"],
        "section_start": _hhmmss(bas_s),
        "section_end": _hhmmss(bit_s),
        "requested_seconds": sure_s,
        "output_bytes": TRT_KESIT.stat().st_size,
    }
    meta_yol.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"tamam TRT kesit: {TRT_KESIT} ({_mb(TRT_KESIT.stat().st_size)})")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="Video Girişi V7 varlık indiricisi")
    p.add_argument("--modeller", action="store_true", help="YOLO, PnLCalib, SigLIP ağırlıklarını indir")
    p.add_argument("--gsr-dev", action="store_true", help="GSR valid.zip'ten SNGS-021/022/023 karelerini çıkar")
    p.add_argument("--gsr-test-zip", action="store_true", help="GSR valid.zip tamamını indir (11,17 GB)")
    p.add_argument("--trt", action="store_true", help="TRT tam-maç videosundan 60-90 s kesit indir")
    p.add_argument("--trt-baslangic", default="00:25:00", help="TRT kesit başlangıcı (HH:MM:SS)")
    p.add_argument("--trt-sure", type=int, default=75, help="TRT kesit süresi (saniye)")
    p.add_argument("--trt-url", default=None, help="İsteğe bağlı doğrudan YouTube URL")
    p.add_argument("--yeniden", action="store_true", help="Var olan dosyaları yeniden indir")
    args = p.parse_args()

    if not any([args.modeller, args.gsr_dev, args.gsr_test_zip, args.trt]):
        p.print_help()
        return

    if args.modeller:
        modeller_indir(yeniden=args.yeniden)
    if args.gsr_dev:
        gsr_dev_indir(yeniden=args.yeniden)
    if args.gsr_test_zip:
        gsr_test_zip_indir(yeniden=args.yeniden)
    if args.trt:
        trt_kesit_indir(
            baslangic_str=args.trt_baslangic,
            sure_s=args.trt_sure,
            ozel_url=args.trt_url,
            yeniden=args.yeniden,
        )


if __name__ == "__main__":
    main()
