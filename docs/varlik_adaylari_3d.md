# 3D varlık adayları (gerçekçi maç görünümü v2, adım 0)

Tarih: 2026-12-11. Hiçbir şey indirilmedi. Bilgiler kaynak sayfalarından okundu; okunamayan alan "doğrulanmadı". Gerçek kulüp/oyuncu/logo içerenler elendi.

## 1. Rig'li insan modeli

| Ad | Kaynak | Lisans | Yeniden dağıtım (git) | Biçim / boyut / poligon | Rig | Kalite | Not |
|---|---|---|---|---|---|---|---|
| **Quaternius Universal Base Characters** (ÖNERİLEN) | https://quaternius.itch.io/universal-base-characters , https://quaternius.com/packs/universalbasecharacters.html | CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/) | Evet, git'e konabilir | glTF + FBX (sayfa); Standard zip 122 MB (Unreal/Unity/Godot projeleri dahil, yalnız glTF kısmı daha küçük, doğrulanmadı); ort. ~13k üçgen | Humanoid rig, Universal Animation Library ile uyumlu | Stilize-yarı gerçekçi (foto gerçekçi değil) | Ücretsiz katmanda 2 temel model + 5 saç (sayfa dili belirsiz: Source için $19.99+). Forma için ayrı malzeme var mı: doğrulanmadı (futbol forması yok; kıyafet/malzeme Blender'da ayrılmalı). Kulüp/yüz benzerliği yok |
| MakeHuman / MPFB çıktısı | https://static.makehumancommunity.org/about/license.html , https://extensions.blender.org/add-ons/mpfb/ | Çıktı CC0 (resmi, değiştirilmemiş MakeHuman'dan dışa aktarım; MPFB eklentisi GPLv3+ ama çıktı CC0 deniyor); topluluk varlıkları ayrı lisans | Evet (yalnız dahili çekirdek varlıklarla) | Blender'dan GLB dışa aktarım gerekir; boyut/poligon seçime bağlı | Evet (Game Engine rig seçeneği) | Gerçekçiye yakın, yüz/vücut özelleştirilebilir | Futbol forması, animasyon uyarlaması ve Blender işi gerekir (en çok emek). Lisans ifadesi kullanıcı forumlarında "belirsiz" tartışıldı; resmî sayfa CC0 diyor |
| Mixamo karakterleri (Adobe) | https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html (403 verdi) ; SSS metni: https://community.adobe.com/t5/mixamo-discussions/mixamo-faq-licensing-royalties-ownership-eula-and-tos/td-p/13234775 | Adobe şartları: ticari/ticari olmayan projede kullanım serbest, ham karakter/animasyon dosyalarını dağıtmak yasak | **Hayır** (ham dosya dağıtımı yasak; repo gizli olsa da `.gitignore` + yerel önerilir, herkese açık web sunumunda dosyaların sunulması risk) | FBX/DAE (GLB yok; Blender ile dönüştürülür); boyut/poligon doğrulanmadı | Evet (mixamorig, otomatik) | Gerçekçi genel karakterler; hangi modelin "futbolcu" olduğu doğrulanmadı | Adobe hesabı gerekir (kullanıcı yapar). 2026'da çalışıyor ama bakım modunda (ikincil kaynak: Cinevva). Resmi SSS sayfası bu araçla okunamadı, topluluk alıntısı kullanıldı |
| three.js `Soldier.glb`, `Xbot.glb` | https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf | **Lisans belirtilmemiş** (issue #23089: "no license"; kapandı, şikayet olursa kaldırılır) https://github.com/mrdoob/three.js/issues/23089 | Belirsiz, ELE (kalıcı varlık olarak) | GLB; boyut doğrulanmadı | Evet, Idle/Walk/Run klipleri (ikincil kaynak) | Gerçekçi değil/robot-asker | Yalnız hızlı prototip testi için, teslimde kullanılmaz |
| Khronos CesiumMan vb. örnek modeller | https://github.com/KhronosGroup/glTF-Sample-Models | doğrulanmadı | doğrulanmadı | GLB | Evet | Düşük kalite | Aday değerlendirilmedi (lisans okunmadı) |
| Sketchfab CC-BY futbolcu modelleri | https://sketchfab.com/3d-models/football-player-portugal-5f1a05f9c0964821bbb5322aee27a34e | CC BY 4.0 (bu model) | Atıfla evet | 17,3k üçgen; indirme biçimi doğrulanmadı | **Hayır (rig'siz)** | Gerçekçi | Gerçek oyuncu/milli takım taklidi yok ama rig yok. Aramada çıkan Beckham/Mbappé/Álvarez vb. gerçek kişi modelleri ELENDİ. Rig'li ve CC-BY genel futbolcu bulunamadı |
| KayKit Adventurers / Kenney karakterleri | https://kaylousberg.itch.io/kaykit-adventurers , https://kenney.itch.io/kenney-character-assets | CC0 (arama sonucu) | Evet | glTF olduğu doğrulanmadı | Evet | Stilize/blok, hedef kaliteye uymaz | Elendi (gerçekçilik) |
| Ready Player Me | https://techcrunch.com/2025/12/19/netflix-acquires-gaming-avatar-maker-ready-player-me/ | — | — | — | — | — | **Hizmet 31 Ocak 2026'da kapandı** (Netflix satın aldı); ELENDİ |
| Meshy (yapay zekâ üretimi) | https://help.meshy.ai/en/articles/9992001-can-i-use-my-generated-assets-for-commercial-projects | Ücretsiz plan CC BY 4.0 (Meshy'ye atıf), ücretli plan özel lisans | Ücretsiz planda atıfla; ücretsiz indirme kısıtı doğrulanmadı | GLB çıktı | Otomatik rig kalitesi doğrulanmadı | Değişken | Ücretli/kotalı, ELENDİ |

**Önerilen: Quaternius Universal Base Characters (CC0).** Neden: lisans güvenliği (CC0, git'e girer, atıf gerekmez), UAL ile aynı rig (retargeting yok). Eksik: foto gerçekçi değil; forma malzemesi ayrımı Blender'da yapılmalı (doğrulanmadı). Daha gerçekçi istenirse yedek: MPFB (CC0 çıktı), emek yüksek. Mixamo en gerçekçi/kolay yol ama git'e konamaz.

## 2. Animasyonlar

| Ad | Kaynak | Lisans | Biçim / boyut | Kapsam | Not |
|---|---|---|---|---|---|
| **Quaternius Universal Animation Library (UAL)** (ÖNERİLEN) | https://quaternius.itch.io/universal-animation-library , https://quaternius.com/packs/universalanimationlibrary.html | CC0 | Standard 15 MB (ücretsiz, 45 animasyon); Pro 41 MB ($9.99+, 120+ animasyon, FBX+GLB); Source 46 MB ($14.99+, .blend) | 8 yönlü hareket, jog, sprint, itme, oturma vb. Idle/walk/yan adım/geri koşu/kaleci duruşu adıyla sayfada listelenmiyor (doğrulanmadı); kaleci duruşu muhtemelen yok, ayrıca üretilmeli | v3.0 kök hareketi var (iki sürüm); biz hızı veriden aldığımız için kök hareketsiz sürüm gerekir. Standard'ın GLB içerip içermediği doğrulanmadı (Pro GLB içeriyor). UAL 2 (Ocak 2026): https://quaternius.itch.io/universal-animation-library-2 , Standard ücretsiz (~%70) |
| Mixamo animasyonları | Mixamo (yukarıdaki SSS) | Adobe şartları (ham dosya dağıtımı yasak) | FBX/DAE; GLB için Blender'da içe/dışa aktarım (https://discourse.threejs.org/t/free-in-browser-fbx-to-glb-converter-mixamo-skeleton-and-animations-kept-and-glb-compressor/96212 ikincil araç) | Idle, walk, jog, sprint, strafe, back-run, goalkeeper stance gibi klipler var olduğu bilinir, bu oturumda tek tek doğrulanmadı | Mixamo iskeletine uyar; Quaternius rigine uygulanırsa retargeting gerekir (Blender) |

Retargeting: UAL + UBC aynı rig olduğu için gerekmez. Mixamo klipleri başka iskelete uygulanırsa kemik adı eşleme gerekir (three.js'te `SkeletonUtils.retargetClip`).

**Önerilen: UAL (CC0).** Kaleci duruşu eksik kalırsa kaleciyi idle + eller açık pozla kuralım (açık soru).

## 3. Çim dokusu

| Ad | Kaynak | Lisans | Boyut | Not |
|---|---|---|---|---|
| **ambientCG Grass004** (ÖNERİLEN; kullanılmadan önce önizleme) | https://ambientcg.com/view?id=Grass004 | CC0 1.0 (https://docs.ambientcg.com/license/) | JPG zip 1K ≈ 10 MB, 2K ≈ 38 MB; 1K/2K/4K/8K | Harita türleri sayfada listelenmedi (PBR set deniyor) |
| ambientCG Grass001 vb. | https://ambientcg.com | CC0 | doğrulanmadı | Bu oturumda sayfa okunmadı |
| Poly Haven çim dokuları | https://polyhaven.com/license | CC0, dağıtım serbest | doğrulanmadı | Belirli doku adı doğrulanmadı |

Biçim şeritleri: dokuyu kullanmadan, kod ile. Saha düzleminde iki ton çarpanlı şeritli (açık/koyu) bir `CanvasTexture` / vertex rengi ile dokuyu çarp (şerit genişliği 105/ n); çim doku tekrarlanır. Ek lisans gerekmez.

## 4. Stadyum, kalabalık, kale, ışık direği

Uygun CC0/CC-BY, logosuz, GLB doğrulanmış hazır model bulunamadı.
- Sketchfab "low poly football stadium soccer field" (CC BY, ~218,8k üçgen, GLB/logo doğrulanmadı): https://sketchfab.com/3d-models/low-poly-football-stadium-soccer-field-3d-model-7af9fea33016437da7c24edee6e47cef (çok ağır).
- Narendra Modi Stadium (CC BY, 16,2k üçgen): gerçek stadyum, ELENDİ.
- OpenGameArt CC0 küçük futbol sahası seti (saha, kale, tribün; zip ≈ 25,8 KB): https://opengameart.org/node/122529 (sayfa okunamadı, ayrıntı doğrulanmadı).
- OpenGameArt CC0 futbol kalesi (~145 üçgen): https://opengameart.org/node/141921 (sayfa 403 verdi; lisans/biçim arama özetinden, doğrulanmadı).
- Kalabalık: CC0 hazır paket bulunamadı (bulunanlar CGTrader ücretli). Floodlight: ücretsiz CC0 bulunamadı (Sketchfab $5, CGTrader ücretli).

**Önerilen: tamamı prosedürel (Three.js), yeni varlık yok.** Tribün: basamaklı kutu/`ExtrudeGeometry`; koltuk dokusu kodla; kalabalık: `InstancedMesh` ile düşük poligonlu figür veya renkli nokta dokulu billboard (renk gürültüsü, kodla); kale: silindir direk + `LineSegments` ağ; ışık direği: silindir + panel + `SpotLight`. Neden: lisans riski sıfır, boyut ~0, logo yok. Beton/koltuk dokusu gerekirse ambientCG/Poly Haven CC0.

## 5. HDRI

| Ad | Kaynak | Lisans | Boyut | Not |
|---|---|---|---|---|
| **Poly Haven Stadium 01** (ÖNERİLEN, ayrıntı) | https://polyhaven.com/a/stadium_01 | CC0 (https://polyhaven.com/license) | 1k HDR 1,53 MB, 2k HDR 6,16 MB, 4k HDR 25 MB (API) | Gün doğumu, çimli saha + boş tribün, "football/soccer" etiketli. Akşam değil; ışık yönü ve ton ayarla |
| Poly Haven Orlando Stadium | https://polyhaven.com/a/orlando_stadium | CC0 | 1k 1,55 MB, 2k 6,15 MB | Öğle güneşi, yüksek kontrast |
| Poly Haven Belfast Sunset (Pure Sky) | https://polyhaven.com/a/belfast_sunset_puresky | CC0 | 1k 1,19 MB, 2k 4,56 MB | Yalnız gökyüzü, akşam; yapay ışıkla birleşik kullanım için |

Poly Haven'da "gece/ışıklı stadyum" HDRI bulunamadı (gece kategorisinde yok; liste: 61 öğe). HDRI'ı yalnız ortam ışığı/yansıma için kullan, görünür arka plan için akşam gökyüzü (Belfast Sunset Pure Sky) + prosedürel stadyum.

## Önerilen set ve boyut
- UBC (Standard) + UAL (Standard 15 MB; Pro 41 MB ($9.99+) kapsam yetmezse) + ambientCG Grass004 (1K ≈ 10 MB zip) + Poly Haven stadium_01 2k (6 MB) + belfast_sunset_puresky 1k (1,2 MB) + prosedürel stadyum.
- İndirilen zip toplamı ≈ 122 + 15 + 10 + 7 ≈ 155 MB; asıl kullanılan GLB'ler çok daha küçük olur (doğrulanmadı).

## Lisans riskleri
1. UBC/UAL: CC0, risk düşük; yalnız "ücretsiz katman" kapsamı (2 model, 45 animasyon) ve sayfa dili belirsiz; Source/Pro için ödeme.
2. Mixamo kullanılırsa: ham dosya dağıtımı yasak, repo ve herkese açık web sunumuna girmez.
3. three.js Soldier/Xbot: lisanssız, kullanma.
4. Kalabalık, kale, ışık direği prosedürel: risk yok.

## Açık sorular / kullanıcı kararı
1. UBC "ücretsiz katman" yeterli mi (2 temel model, 5 saç)? İsteğe bağlı bağış mı?
2. UAL Standard'da idle/walk/yan adım/geri koşu/kaleci var mı? İndirmeden ve onaysız doğrulanamadı; Pro gerekirse $9.99+.
3. Daha gerçekçi görünüm için MPFB (emek) veya Mixamo (yerel, git dışı, Adobe hesabıyla indirme) denenecek mi?
4. Forma malzemesi ayrımı: UBC'de kıyafet malzemesi ayrı mı, Blender'da ayırma işi var mı (indirdikten sonra bakılır).
5. HDRI akşam isteniyorsa tek karar: Stadium 01 (gün doğumu) + ışık ayarı mı, Belfast Sunset arka plan mı?
