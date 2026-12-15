# Sinematik render (Blender) + maç modu — 2026-12-14

Ek hedef 6'nın (gerçekçi 3D görünüm) ek işi. **Mevcut demo (`web3d/index.html`, `main.js` ve modülleri) değişmez**;
yeni işler ayrı dosyalarda. Kapsam dışı aynen geçerli: gerçek oyuncu yüzü/benzerliği, kulüp/turnuva logosu, yayın görüntüsü yok.
Model ideal değil TİPİK savunmayı gösterir; görsel metinlerde bu ayrım korunur.

## Kararlar (Faruk, 2026-12-14)
- Sıra: önce **A) `J03WOH_seg101` kahraman klip** (IDSSE: top z var, hayalet hazır), sonra **B) maç modu** (hem Three.js hem render).
- Render hattı genel yazılır (segment/zaman aralığı argümanla); yalnız seçilen klipler render edilir (tüm maç EEVEE'de ~40 sa/maç).
- Render GPU boşken (EEVEE GPU ister; Cycles CPU ~5–15× yavaş → yalnız tek kare kontrolleri).
- Colab (77 birim): yalnız Cycles güvenilir (EEVEE başsız belirsiz). Karar yerel Cycles kare süresi ölçülünce: çok uzunsa Colab'e
  hiç girilmez, render yerelde EEVEE (+ seçili kareler Cycles) (Faruk, 2026-12-14).
- Araçlar: Blender 5.3 (`C:/Program Files/Blender Foundation/Blender 5.3/blender.exe`, `--background --python`), ffmpeg 9.1,
  Mixamo varlıkları `web3d/assets/mixamo/` (git dışı; lisans `web3d/LISANSLAR.md`). Render çıktıları `outputs/render/` (git dışı).

## A) Kahraman klip — `scripts/blender/`
| # | İş | Durum |
|---|---|---|
| A1 | Sahne kurulumu: sahne JSON'u (`outputs/sahne3d/J03WOH_seg101.json`) → saha (geometry nodes çim, biçme şeritleri, çizgiler), ağlı kaleler, HDRI + projektör ışıkları, basit tribün + kalabalık, top (z + yuvarlanma dönüşü) | ilk sürüm bitti 2026-12-14 |
| A2 | Oyuncular: Mixamo karakter + klipler, hıza göre karışım, adım senkronu (ayak kayması yok), yön yumuşatma, genel takım renkleri; hayalet = yarı saydam ışıyan figürler + gerçek–hayalet bağı, ayrı render katmanı | ilk sürüm bitti 2026-12-14 |
| A3 | Kameralar: yayın kamerası (topu gecikmeli/yumuşak izler, ana tribün yüksekliği), oyuncu gözü | ilk sürüm bitti 2026-12-14 |
| A4 | Render: tek kare Cycles CPU kontrolü → (GPU boşken) EEVEE önizleme → Cycles final; ffmpeg mp4 | GPU ölçümü bitti 2026-12-15: EEVEE 1280×720/64 örnek **3,1 s/kare** (506 kare ≈ 27 dk), Cycles GPU (OptiX) 1920×1080/256 **29 s/kare** (≈ 4 sa). `render.py` hatası düzeltildi (view_layer.use=False → boş kare; artık `layer=`). Karar: **Colab'e girilmez** (yerel 4 sa gece koşusuyla yeter, L4 laptoptan hızlı değil); önizleme EEVEE, final Cycles yerelde. İki motorun pozlaması çok farklı (Cycles soluk/aşırı açık, EEVEE karanlık + hayalet patlıyor) → A5'te kalibre |
| A5 | Gerçekçilik turu 2: kalabalık (oyuncu LOD örnekleri), ışık/AgX ve iki motorun tutarlı pozlaması, çim tonu, oyuncu gözü kamerası (kafa yumuşatma, bulanıklık), hayalet kenar ışığı/parlama, ayak kayması yakın plan kontrolü | bitti 2026-12-15: kalabalık oyuncu.glb'den ~500 üçgen pozlu figürler; EEVEE light_threshold kök hatası (projektörler hiç yanmıyordu) düzeltildi, projektör 15 kW, motor başına pozlama (iki motor farkı ≤%16); ortak çim tonu; göz kamerası topa bakar (0,35 s yumuşatma); hayalet fresnel kenar + zemin halkası; ayak kayması kök nedeni NLA `frame_start` (Blender 5.3 şeridi geriyor → `frame_start_ui`), klip hızları yeniden ölçüldü, temaslı ayak 4,5 → ~0,6 m/s; `KameraYakin`. Süre EEVEE 3,7 / Cycles ~32 s/kare. Kareler `outputs/render/tur2/` |
| A6 | Geri bildirim turu (Faruk 2026-12-15: fps düşük, stadyum karanlık, oyuncu gözü versiyonu): 50 fps (FADE/parça saniye tabanlı; NLA ölçeği `1/r` hatası düzeltildi), tribün dolgu ışıkları + prosedürel gökyüzü; yayın + göz (oyuncu 15) tam klip EEVEE 50 fps | sahneler bitti 2026-12-15 (dogrula geçti, motor farkı %8). Ekran 144 Hz → 50 fps iptal, **144 fps** (2909 kare; 50 fps 144 Hz'de düzensiz oynar). EEVEE 1080p/32 örnek 2,6 s/kare (çözünürlük süreyi az etkiliyor; 16↔32 örnek PSNR 45 dB) → klip ~2,1 sa. Kuyruk: EEVEE yayın → EEVEE göz → Cycles kıyas klibi (yayın, kare 1297–1728 = 3 s). Kıyas `scripts/blender/kalite_karsilastir.py` (PSNR/SSIM/parlaklık/titreme + yan yana mp4) | bitti 2026-12-15: yayın 129 dk, göz 139 dk (2909 kare, 144 fps) |
| A7 | Cycles amacı (Faruk sorusu): fiziksel ışık taşıma referansı; tam klip yerine kıyas klibi + seçili kareler | bitti 2026-12-15: 432 kare, Cycles ~26 s/kare (EEVEE'nin ~10×; tam klip ~21 sa). PSNR 20,9 dB, SSIM 0,88; fark çoğunlukla kalibrasyon (tribün EEVEE'de çok açık: 0,28 vs 0,17, PSNR 18; saha PSNR 26, Cycles biraz parlak), Cycles'ta çim dokusu/temas gölgeleri daha zengin; titreme EEVEE 0,022 / Cycles 0,020 → final EEVEE |

## B) Maç modu (taslak; A1'den sonra ayrıntılandırılıp onaya sunulur)
- B1 `scripts/mac_aktar.py <maç>`: tam maç, mutlak saha koordinatı, ölü toplar dahil (ham tracking), canlı/ölü bayrağı, segment
  bazlı hayalet mutlak çerçeveye geri çevrilmiş; boyut nedeniyle JSON meta + Float32 ikili dosya.
- B2 `web3d/mac.html` + `mac.js` (mevcut modülleri değiştirmeden içe aktarır): zaman çizgisi, segment atlama, hayalet aç/kapa, hız.
- B3 Blender betiği maç dosyasından zaman aralığı render eder.
