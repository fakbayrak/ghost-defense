# Video girişi (Ek hedef — öncelik 2) — plan

Onay: Faruk, 2026-12-16 (çerçeve: GSR ile ölçüm + her yerel videoda çalışan sahne seçici).

## Amaç
Yayın görüntüsünden oyuncu/top saha konumlarını SoccerNet'in hazır `sn-gamestate` (TrackLab) hattıyla çıkarıp hayalet
savunmayı bu konumlardan üretmek; AS3 sağlamlığını simülasyon yerine **gerçek video** ile ölçmek.

## Kapsam ve sınırlar
- Ölçüm ve rapor yalnız **SoccerNet-GSR** klipleriyle (lisanslı, NDA yok, elle etiketli saha konumları).
- Modül genel amaçlı: herhangi bir **yerel video dosyası** verilir; sahne seçici kesintisiz, geniş açılı ≥5 s parçaları bulur,
  hayalet yalnız bunlarda üretilir. GSR dışı kaynaklar (2026-12-17, Faruk): TRT maçı (akademik izin; işleme + rapor/demoda
  gösterim) ve SoccerTrack v2 (CC BY 4.0, etiketli → hata ölçülebilir).
- Model sıfırdan eğitilmez (video modelleri kapsam dışı); hazır ağırlıklar.
- GSR etiketleri yalnız kadrajdaki oyuncuları içerir (araştırmayla doğrulanacak) → "gerçek savunma"ya karşı ADE yalnız
  görünen savunmacılar için; asıl kıyas **hayalet(etiket) ↔ hayalet(video)**, iki kolda aynı kadraj dışı doldurma.

## Adımlar
| # | İş | GPU | Durum |
|---|---|---|---|
| V0 | Kurulum keşfi: sn-gamestate sürüm kısıtları, Blackwell uyumu, GSR bölme boyutları, etiket biçimi (araştırma agent'ı) | yok | bitti 2026-12-16 (aşağıda) |
| V1 | Colab'de GSR `valid.zip` (11,2 GB) indirilir, yalnız etiket JSON'ları Drive'a → yerel `data/raw/gsr/` (git dışı) + `ghostdef.data.gsr` okuyucu → ortak format (25 → 10 Hz, 105×68 m, takım, rol, top, `gorunur` maskesi) | yok | bitti 2026-12-17: `ghostdef.data.gsr` (x+52,5, 34−y), `scripts/gsr_konum_hatasi.py`, testler, veri notları GSR bölümü. 3 klip konum hatası (eşleşenler, ≤5 m) medyan 0,58/0,51/1,65 m, eşleşme %82/87/61 → `gsr_konum_hatasi_3klip.csv` |
| V2 | **Colab L4**'te ayrı Python 3.9 ortamı (uv) + repo pinleri aynen (torch 1.13.1 cu117, mmcv 2.0.1); sn-gamestate önce 2–3 klipte, sonra tüm valid'de; çıktı → aynı ortak format. Konum hatası etiketlere karşı (m, medyan/p90) | evet | 3 klip bitti 2026-12-17: GS-HOTA %31,9, 68 dk (~17 dk/klip + ağırlık indirmesi), kimlik kopması 232 iz / 68 gerçek; CSV dışa aktarım çalıştı. Tüm valid hücre 7'de 6 parça (~17 sa), bekliyor |
| V3 | Klip ön işleme: hücum yönü (kalecilerin yarı sahası), top sahibi takım, rol bazlı sabit sıra (şablon eşleştirme), kadraj dışı doldurma (AS3'teki tahminle doldurma; yoksa son görülen + rol ortalaması) | yok | dev klipleri bitti 2026-12-17 (`docs/plans/2026-12-17-video-v3-on-isleme.md`); 55 test klibi Colab çıktısını bekliyor |
| V4 | Değerlendirme (kurulum A, d3_v + Transformer, tek cihaz): hayalet(etiket) ↔ hayalet(video) farkı; görünen savunmacılarda ADE; AS3 simülasyonundaki +0,08–0,12 m ile kıyas → `outputs/sonuclar/video_*.csv/png` | evet | dev bitti 2026-12-17 (`scripts/video_degerlendir.py`; ΔADE video difüzyon +1,71 / Transformer +1,53 m, AS3 sim. +0,15/+0,09 → ~10× düşük tahmin; gözlenen pencerelerde +0,37/+0,97, doldurulanlarda +2,48/+2,17; süzgeç ADE'ye etkisiz). V4b model doldurma (Faruk onayı 2026-12-17, `scripts/video_model_doldur.py`, `--model-kol`): r1b ile yalnız şablon (c) kareleri (`kisa`) → ΔADE +1,43 / +1,29 (şablona göre −0,27 / −0,23, 7/7 kat); doldurma hatası iyileşmedi, kazancın nedeni açıklanamadı. **Karar (Faruk 2026-12-17): video kolunun yöntemi model doldurma `kisa`; V5 sahne seçicisine eşik kuralı (hücum gözlenen oranı > 0,5 olan pencerelerde hayalet).** Test: 2026-12-18 54 test klibi işlendi (süzgeçli + ham kol; 096'nın tahmini yok, Colab p5'te çıkmamış); **bitti 2026-12-18**: ΔADE şablon Difüzyon +2,67 / Transformer +3,02, model `kisa` +2,41 / +2,99 (Difüzyon kazancı 7/7 kat tekrarlandı, Transformer'da yok); AS3 sim. ~18–35× hafife alıyor (deney notları) |
| V5 | Sahne seçici + uçtan uca betik `scripts/video_hayalet.py <video>`: sahne kesmesi (ffmpeg `scdet`), geniş açı filtresi (kalibrasyon başarısı + görünen oyuncu sayısı), ≥5 s parçalar → sahne3d JSON + mini harita; doldurma `kisa` model doldurma, hayalet yalnız hücum gözlenen oranı > 0,5 pencerelerde (2026-12-17) | evet | **bitti 2026-12-18:** 8a/8b bitti (SoccerTrack M7 panorama alan kaymasından çıkarıldı, Faruk 2026-12-18; TRT `trt_euro24_final.mp4` 720p 5:06 / 7655 kare, klip 950). `ghostdef.data.video_giris` + `scripts/video_hayalet.py`: 41 kesme, %45,7 geniş açı (3500 kare), 15 parça (120,4 s), 29 kısa, 61 atılan. Darboğaz seyrek top tespiti (707 geniş açı kare): 13/15 parçada pencere yok; katı kuralda (top boşluk ≤1 s, hücum gözlenen >0,5) **0 bölüm** (`video_hayalet_trt_*.csv`, parça 4 oran 0,480); gevşek demo koşusunda (`--top-bosluk-s 2.0`, eşik <0,47) **1 bölüm** (`video_trt_gevsek_p04_b1`, 8,0 s, 4 pencere, hücum gözlenen 0,486 → `outputs/sahne3d/video_trt_gevsek_p04_b1.json` + `outputs/mini_harita/video_trt_gevsek_p04_b1.{gif,mp4}`) |
| V6 | Not/rapor: `docs/deney_notlari.md`, veri notları (GSR bölümü), takvim, CLAUDE.md ilerleme | yok | **bitti 2026-12-18** |

## V0 bulguları (2026-12-16, kaynak: sn-gamestate `pyproject.toml`, HF kartı, arXiv 2404.11335)
- sn-gamestate: Python `>=3.9,<3.10`, `torch==1.13.1`, mmcv 2.0.1/mmdet 3.1/mmocr 1.0.1; Windows resmi değil.
  torch 1.13 RTX 5070 (sm_120) çekirdeği içermez → **çıkarım yerelde değil Colab L4'te** (sm_89, sm_86 ikilileri çalışır);
  proje `.venv`'ine dokunulmaz. Hat: YOLOv11 → StrongSORT + PRTReid → TVCalib → MMOCR. Top çıktısı yok.
- GSR (HF `SoccerNet/SN-GSR-2025`, GPL-3.0): train 9,8 / valid 11,2 / test 8,8 / challenge 5,3 GB (zip). Etiket metre, orijin
  orta nokta; rol player/goalkeeper/referee/other; takım left/right; yalnız kadrajdakiler etiketli; klipler kesiksiz 30 s.
- Baseline GS-HOTA valid 18,1 / test 22,3 (düşük) → konum hatası büyük çıkabilir; ölçmek V2'nin işi.
- Çelişki: top etiketi — 01.11 kontrolümüz "var" diyor, makale 2024 sürümünde çıkarıldı diyor → V1'de dosyadan doğrulanır.
- TrackLab'de harici video sarmalayıcısı var (`tracklab.wrappers.ExternalVideo`, `configs/dataset/youtube.yaml`) → V5 GSR dışı
  yerel dosyada bununla koşar (`video_path` yerel yol; YouTube indirmesi yapılmaz).
- Sahne kesmesi için hazır modül yok → V5'te ffmpeg `scdet` (PySceneDetect yalnız gerekirse).

## Kabul ölçütleri
- V2: konum hatası etiketlere karşı raporlanır (eşik yok; sayı ne çıkarsa yazılır).
- V4: hayalet farkı (m) ve "işlenebilir kare oranı" raporlanır; hüküm AS3 simülasyonuyla kıyasla verilir (simülasyon gerçeği
  temsil ediyor mu?).
- V5: GSR dışı bir yerel videoda (kullanıcının vereceği) uçtan uca çalışır, atlanan parçaları gerekçesiyle listeler.

## İzinler
- İndirme: sn-gamestate kodu, pip bağımlılıkları, hazır model ağırlıkları, GSR valid bölmesi.
  Boyut V0'da netleşir; indirme boyutlarıyla birlikte Faruk'a sorulur, onaydan sonra başlar. Disk boş alanı ~111 GB.
- GPU işleri (V2, V4, V5) render bitince; aynı anda tek GPU işi.

## Açık sorular
- Top: sn-gamestate top konumu üretmiyorsa → top yolu GSR etiketinden (V4'te "yarı video" kolu) ya da ayrı top tespiti (sonra).
- GSR video karelerini raporda göstermek SoccerNet lisansıyla mümkün mü — gösterilmez varsayımı.
