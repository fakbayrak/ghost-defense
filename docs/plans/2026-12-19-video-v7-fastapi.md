# Video Girişi V7 (Yerel RTX 5070 Ön Uç) + Yerel FastAPI Web Entegrasyonu — Plan

Onay: Faruk, 2026-12-19.
Geçiş kuralı: Aşama 1 (V7) sonuçları Faruk'a sunulup onay alındıktan sonra Aşama 2 (FastAPI) başlayacak.

## Amaç
1. **Aşama 1 (Video Girişi V7):** Colab L4 + `torch 1.13.1` bağımlı yavaş `sn-gamestate` ön ucu (~0,8 fps, ~17 dk / 30 s klip, TRT'de %20,2 top kapsama) yerine yerel **RTX 5070 (`torch 2.11+cu128`, 8 GB VRAM)** üzerinde çalışan, hazır açık ağırlıklı modern futbol görüntü ön ucunu kurup GSR (dev 021/022/023 + 54 test klibi) ve kesiksiz bir TRT tam-maç yayın kesitinde ölçmek.
2. **Aşama 2 (Yerel Web Arayüzü):** Kullanıcının yüklediği maç videosunu yerel RTX 5070'te uçtan uca `outputs/sahne3d/*.json` formatına çevirip mevcut `web3d/` görüntüleyicisinde oynatan yerel **FastAPI + tarayıcı** servisi (çekirdek akış web'den bağımsız saf Python servis katmanında, ileride Streamlit'e taşınabilir).

## Korunan Bileşenler (Dokunulmayacak)
- Mevcut çekirdek modeller (`outputs/modeller/`).
- Mevcut `web3d/index.html`, `web3d/main.js` ve mevcut 3D demoları.
- Kapsam dışı: canlı akış, video modellerini sıfırdan eğitmek, bulut/sunucu dağıtımı.

## V7 Model Yığını (Doğrulandı — API Key / C++ Derleme Yok)
- **Oyuncu / Kaleci / Hakem:** `martinjolif/yolo-football-player-detection` (YOLO11m, `40,6 MB`, AGPL-3.0, `imgsz=1280`).
- **Top Dedektörü (Ayrı):** `martinjolif/yolo-football-ball-detection` (YOLO11n, `5,5 MB`, AGPL-3.0, `imgsz=1280`) + kinematik kapı.
- **Saha Kalibrasyonu:** `mguti97/PnLCalib` `v1.0.0` (`SV_kp` `265,0 MB` + `SV_lines` `264,9 MB`, CC BY 4.0 ağırlıklar / GPL-2.0+ kod) — 57 nokta + 23 çizgi, anahtar-kare PnL + zamansal homografi yumuşatma.
- **Takip:** `boxmot` BoT-SORT (`lapx` wheel).
- **Takım Kümelemesi:** `google/siglip-base-patch16-224` (`812,7 MB`, Apache-2.0, yalnız vision encoder) + L2-kosinüs KMeans (`scikit-learn`) + `track_id` çoğunluk oylaması.

## TRT Tam-Maç Test Videosu
- Birincil: `UEFA Gençlik Ligi Final | Trabzonspor U19 - Barcelona U19 (Maçın Tamamı)` (TRT Spor YouTube) — `yt-dlp --download-sections` ile yalnız 60–90 s kesiksiz geniş açı kesit (`data/raw/video/trt_tam_mac_kesit.mp4`).
- Yedek: `2025 Kadınlar Avrupa Şampiyonası Elemeleri | Türkiye 2-1 Macaristan (Maçın tamamı) - TRT SPOR`.

## Adımlar

### Aşama 1 — Video Girişi V7
| # | İş | Dosyalar / Çıktılar | Durum |
|---|---|---|---|
| V7.1 | Bağımlılık kurulumu (`.venv`, `torch 2.11+cu128` korunur) + ağırlık indirici + GSR dev 3 klip (`021/022/023`, `remotezip`) + TRT 60–90 s kesit + tek kare RTX 5070 duman testi | `scripts/video_v7_indir.py`, `data/modeller/video_v7/`, `data/raw/gsr/kareler/`, `data/raw/video/trt_tam_mac_kesit.mp4` | bitti 2026-12-19 |
| V7.2 | Yerel futbol ön ucu: çift YOLO + BoT-SORT + SigLIP takım kümeleme + PnLCalib anahtar-kare + zamansal homografi yumuşatma → `gsr.ham_mac` uyumlu çıktı | `src/ghostdef/data/video_onuc.py`, `src/ghostdef/data/pnlcalib/`, `tests/test_video_onuc.py` | bitti 2026-12-20 |
| V7.3 | Sağlamlaştırma: hava topu / saha dışı top süzgeci, parça-boyu tutarlı yön kilidi + geçerli toptan sahip kararı, `yuva_hizala` Macar hizalamasının ortak modüle alınması | `src/ghostdef/data/yuva_hizala.py`, `src/ghostdef/data/gsr_on.py`, `src/ghostdef/data/video_giris.py`, `scripts/gsr_goruntu_aktar.py`, `tests/test_video_v7_saglam.py` | bitti 2026-12-19 |
| V7.4 | GSR Dev (021, 022, 023) doğrulaması ve eşik dondurma: hız, konum hatası, top kapsama, `r1b kisa` + `d3_v` ΔortADE (eski V4 dev ile kıyas) | `scripts/video_v7_gsr.py`, `outputs/sonuclar/video_v7_dev.csv` | bitti 2026-12-20 (`kalib_adim=5`, `suzgec=0.0`; Dif. ΔortADE `+1,432 → +0,199 m`, Tr. `+1,294 → +0,135 m`, 88,8 s/klip) |
| V7.5 | GSR Test (54 klip, `valid.zip` 11,17 GB) tam kıyası: eski V4 test (`ΔortADE +2,41 m`, gözlenen `+0,73 m`, medyan `0,81 m`, eşleşme `%44,7`) ile birebir kıyas | `outputs/sonuclar/video_v7_test_ozet.csv`, `outputs/sonuclar/video_v7_kiyas.png` | bitti 2026-12-20 (Dif. `v7_model_kisa` ΔortADE `+2,414 → +0,701 m`, gözlenen `+0,519 m`, doldurulan `+0,909 m`; Tr. `+2,988 → +0,900 m`; eşleşme med. `%44,7 → %80,5`, konum `0,81 → 0,60 m`, `89,6 s/klip`) |
| V7.6 | TRT kesiksiz tam-maç kesiti uçtan uca doğrulaması (V7 → `sahne3d` JSON + 2D mini harita MP4/GIF, eski V5 `%20,2` top / 0 bölüm ile kıyas) | `outputs/sahne3d/video_v7_trt_*.json`, `outputs/mini_harita/video_v7_trt_*.mp4` | bitti 2026-12-20 (75 s → 235 s / 7,97 fps, top `%72,1`, katı kuralda 4 bölüm / 32 s, 4/4 `web3d dogrula` OK) |

**>>> DURAK: Aşama 1 sonuçları Faruk'a sunulur; Aşama 2 için açık onay beklenir. <<<**

### Aşama 2 — Yerel Web Arayüzü Entegrasyonu (Onay Sonrası)
| # | İş | Dosyalar / Çıktılar | Durum |
|---|---|---|---|
| W1 | Web'den bağımsız saf Python video işleme servisi (`ilerleme_cb`, GPU kilidi, Streamlit uyumlu) | `src/ghostdef/servis/video_servis.py`, `tests/test_video_servis.py` | bitti 2026-12-20 (web importu sıfır, 50/50 test) |
| W2 | Yerel FastAPI sunucusu (`POST /api/videolar`, `GET /api/isler/{id}`, SSE `/olaylar`, `GET /api/sahneler`, statik `/web3d` ve `/outputs/sahne3d`) | `src/ghostdef/web/app.py`, `scripts/web_sunucu.py`, `tests/test_web_api.py` | bitti 2026-12-20 (canlı RTX 5070 14 s TRT kırpma + 171 SSE olayı + `200 OK` JSON uçtan uca geçti) |
| W3 | Tarayıcı arayüzü (mevcut `web3d/index.html` ve `main.js`'e dokunmadan gömülü/tam ekran 3D oynatma) | `src/ghostdef/web/static/{index.html,app.js,style.css}` | bitti 2026-12-20 (`impeccable detect` 0 uyarı, `node --check` 0 hata) |
| W4 | Belgeleme (`docs/deney_notlari.md`, `CLAUDE.md` ilerleme kaydı) | `docs/deney_notlari.md`, `CLAUDE.md` | bitti 2026-12-20 |
