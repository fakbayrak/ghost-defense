# Veri notları

## IDSSE (Bassek vd., 2025) — işlendi 2026-11-01

**Ham format (DFL/Sportec XML):**
- 25 Hz (40 ms), metre, orijin saha merkezi, y ekseni yukarı (sol bek hücum yönüne göre +y).
- Her 7 maçta saha 105×68 (meta `PitchX/PitchY`).
- **Top z koordinatı VAR** (`Z`, metre): medyan ≈0,14 m, p99 ≈11 m, maks. 17–27 m.
- Topta `BallPossession` (1 ev, 2 deplasman) ve `BallStatus` (1 oyunda, 0 ölü) var.
- Pozisyon kodları meta XML'de (`PlayingPosition`): TW, IVL/IVR/IVZ, LV/RV, DML/DMR/DMZ/DLM/DRM,
  ZO, OLM/ORM, LM/RM, HL/HR, LA/RA, STL/STR/STZ. HL/HR anlamı doğrulanmadı (orta sahaya atandı).
- Maç başına konum XML'i ≈400 MB; kloppy ile yükleme ≈30–40 s, ≈1,7 GB RAM.
- kloppy 3.19 hatası: `PositionType.parent` WingBack için KeyError → rol grubu kendi eşlememizle.

**İşlenmiş veri (`data/processed/idsse/<maç>.npz`, 10 Hz, yalnız segment kareleri):**

| Maç | Segment | Oyunda süre (dk) | Ort. segment (s) | Eksik yuva % | Not |
|---|---|---|---|---|---|
| J03WMX Köln–Bayern | 320 | 53,5 | 10,0 | 0,0 | 1. Bundesliga |
| J03WN1 Bochum–Leverkusen | 333 | 42,6 | 7,7 | 4,3 | kırmızı kart |
| J03WOH Düsseldorf–Regensburg | 295 | 46,0 | 9,4 | 0,0 | |
| J03WOY Düsseldorf–Rostock | 329 | 48,4 | 8,8 | 0,0 | |
| J03WPY Düsseldorf–Nürnberg | 301 | 52,3 | 10,4 | 0,0 | |
| J03WQQ Düsseldorf–St. Pauli | 303 | 54,3 | 10,8 | 1,3 | |
| J03WR9 Düsseldorf–Kaiserslautern | 277 | 55,3 | 12,0 | 0,0 | |
| **Toplam** | **2158** | **352,4** | | | |

Segment = top oyunda + sahiplik değişmeden ≥2 s. Akıl sağlığı: oyuncu hızı p99,9 ≈8,1–8,4 m/s,
12 m/s aşımı <0,01 %; saha dışı (±3 m) <0,01 %; karelerin ≈%80'inde topa en yakın oyuncu hücumcu.
Ayrıntı: `data/processed/idsse/kontrol_raporu.json`.

**Olay zamanı ≠ temas anı (2026-12-11, J03WMX; `scripts/olay_kayma_tani.py`, `top_sahibi_olay_kontrol.py`):** ham
`events_raw` EventTime ile konum karesi T mutlak zamanda senkron (sabit ofset yok); kloppy yalnız dönem 1'de olayları +0,37 s
kaydırıyor (KickOff'a göre). Asıl sorun elle girilmiş damga gürültüsü: pas olayı − son temas karesi (≤1,5 m) p10/50/90
−0,7/+0,1/+1,7 s; olay anında olay oyuncusu topa medyan 5 m uzak, topa en yakın hücumcu yalnız %52'sinde o. Dönem içi
sürüklenme yok. Kaynak: ELASTIC (arXiv 2508.09238) "manually recorded event timestamps often suffer from temporal
inaccuracies"; Bassek vd. 2025'in ifadesi doğrulanmadı. **Sonuç:** iz hattımız olay dosyasını okumuyor (sahiplik/oyun durumu
konum XML'inden) → etkilenmez; IDSSE olaylarıyla kare düzeyinde iş yapılacaksa senkronizasyon gerekir.

**npz alanları:** `pos` [N,23,2] (0–10 hücum, 11–21 savunma, 22 top; metre, orijin sol alt,
hücum hep +x), `mask` [N,23], `top_z` [N], `rol` [N,22] (`rol_kodlari` indisi; 0 = boş/bilinmiyor),
`segment_id`, `period`, `t`, `seg_hucum_takim` [S] (0 ev / 1 dep), `seg_oyuncu` [S,22]
(`oyuncu_id` indisi), `oyuncu_id/oyuncu_takim/oyuncu_rol`, `mac_id`, `hz`.

**Yöntem kararları:**
- Yön: kalecinin periyot medyan x'inden; hücum eden takım −x'e gidiyorsa 180° döndürme
  (aynalama değil → sol/sağ korunur).
- 10 Hz: zaman ızgarasına doğrusal ara değer; komşulardan biri yoksa NaN (uydurma yok);
  kategorikler en yakın kare.
- Rol sırası: segment içinde sabit; GK → DEF → MID → FWD, grup içinde ortalama y artan
  (hücum için sağdan sola). Formasyon değişince yuvanın anlamı kayabilir → ileride şablon eşleştirme.

## Pencere ve kurulumlar — 2026-11-03

- Pencere 5 s = 50 kare (geçmiş H = 20, gelecek F = 30); segment sınırını geçmez, < 5 s segment atılır
  (segmentlerin %56'sı kalır). Adım: eğitim 0,5 s, değerlendirme 1 s → IDSSE'de ≈12,7 bin test penceresi.
- **A — hayalet:** koşul = tüm pencere hücum + top (x, y, z); savunma verilmez.
  **B — tahmin:** ek olarak savunmanın ilk 20 karesi. Metrik her ikisinde son 30 kare (A'da ayrıca tam pencere).
- Bölme: 7 kat bir-maçı-dışarıda-bırak; doğrulama = listede test maçından sonraki maç.
- Kod: `ghostdef.data.pencere.PencereVeriSeti`, `ghostdef.data.bolme`, `ghostdef.metrikler`,
  `ghostdef.baseline.basit`. Model sonuçları: `docs/deney_notlari.md`.
- Yuva sıralaması tanısı (J03WMX): pencerelerin %8'i 3'lü veya 5'li defans → DEF/MID sınırındaki yuvanın
  anlamı kayıyor; sıralamanın hataya payı ≈1,8 m (ayrıntı deney notlarında).
- **Şablon yuvaları (2026-11-03, önerilen varsayılan):** `PencereVeriSeti(..., sablon=Sablon.ogren(egitim_maclari, klasor))`.
  Her taraf: yuva 0 = kaleci (TW kodu; yoksa kendi kalesine en yakın), yuva 1–10 = şablon rolleri
  (segment ortalama şekli − takım merkezi, Macar ataması). Şablon yalnız eğitim maçlarından → sızıntı yok.
  npz'ler değişmez; `sablon=None` eski rol grubu sırası. `rol` (pozisyon kodu) yuvayla birlikte taşınır.

## PFF FC / Gradient Sports — WC 2022 (indirildi 2026-11-03)

**Kaynak:** PFF'nin herkese açık Google Drive klasörü
(`1_a_q1e9CXeEPJ3GdCv_3-rNO3gPqacfa`; bağlantı J. Bekkers'ın AIMS 2025 sunumunda). Mail yanıtı beklenmeden
erişildi. İndirme: `scripts/veri_pff_indir.py` (gdown) → `data/raw/pff/`. Dosya listesi önbelleği
`data/raw/pff/_drive_liste.tsv`.
- Klasör: `Tracking Data/<id>.jsonl.bz2` (≈42 MB/maç), `Event Data/<id>.json` (≈16 MB/maç; güncel sürüm,
  tarihli alt klasörler eski sürüm), `Metadata/<id>.json`, `Rosters/<id>.json`, `players.csv`,
  `competitions.csv`, spesifikasyonlar (tracking v2.2, olay v2.5), `PFF FC Change Log.docx`
  (son değişiklik 2025-06-03). 64 maç, kimlikler 3812–3859 ve 10502–10517. Toplam ≈3,7 GB.
- **Lisans:** klasörde, spesifikasyonda ve değişiklik günlüğünde lisans/koşul yok; PDF'lerde yalnız
  "PFFA Acquisition LLC proprietary information". **2026-11-03: PFF 2026-11-01 mailine yanıt verdi →
  akademik kullanım serbest, makalede kullanım için izin var.** Veri yine yeniden dağıtılmaz.
  Veri yeniden dağıtılmaz.

**Ham format (spesifikasyon v2.2 + 3840 Kamerun–Sırbistan incelemesi):**
- Sportlogiq yayın tracking'i + PFF olayları. 29,97 fps (meta `fps`), metre, orijin saha merkezi,
  x touch çizgisi boyunca, y yukarı; saha 105×68 (meta `stadium.pitches`). `homeTeamStartLeft` meta'da.
- Kare alanları: `homePlayers/awayPlayers` (ham) ve `*Smoothed` (Kalman), `balls` (ham) ve
  `ballsSmoothed` (olaylara göre: top taşıyıcıya konur, olaylar arası doğrusal). Oyuncu:
  `jerseyNum`, `confidence` (LOW/MEDIUM/HIGH), `visibility`, `x`, `y`. Top: `visibility`, `x`, `y`, `z`.
- **Kadraj dışı oyuncular tahminle doldurulmuş:** `visibility` = VISIBLE / ESTIMATED → maske kanalı
  doğrudan bundan. 3840'ta oyuncu konumlarının **%71'i ESTIMATED** (1,19 M görünür / 2,93 M tahmin).
- **Top z VAR:** 3840'ta medyan 0,06 m, p95 5,6 m, p99 11,4 m, maks. 21,8 m; min. −6,2 m (gürültü →
  kırpılmalı). Karelerin %43'ünde top yok; topun olduğu karelerin %41'inde top ESTIMATED.
- Karelerin %99,8'inde 11+11 oyuncu; %0,2'de bir takımda 12 (değişiklik anları).
- **Pas yüksekliği VAR:** olay verisinde `possessionEvents.ballHeightType`, ayrıca
  `initialTouch.initialHeightType`; `passType`, `passOutcomeType`, `bodyType` da var.
  2025-05 sürümünde topu alma anları ayrı olay (`possessionEventType = IT`); 2025-06'da
  `teamAttackingDirection` ve oyuncu `positionGroupType` eklendi (rol bilgisi için kullanılabilir).
- kloppy 3.19 okuyor: `pff.load_tracking(raw_data, meta_data, roster_meta_data, coordinates=...)`.

**64 maç bütünlük kontrolü (2026-11-03):** her tracking dosyası sonuna kadar açıldı, her satır JSON
olarak ayrıştırıldı; olay/meta/kadro dosyaları yüklendi. Hata 0, bozuk satır 0, geri giden `frameNum` 0.
Toplam 11,89 M kare (29,97 fps ≈ 110 saat video), 144,5 bin olay. Her maçta fps 29,97, saha 105×68,
karelerin çoğunda 22 oyuncu. Maç başına sayılar: `data/raw/pff/_kontrol_raporu.json`.

| Ölçüt (maç ortalaması) | Ort. | Min | Maks |
|---|---|---|---|
| Oyuncu konumu ESTIMATED (tüm kareler) | %62,6 | %48,7 (3850) | %74,8 (3841) |
| Oyuncu konumu ESTIMATED (topun olduğu kareler) | %44,8 | %30,8 | %61,3 |
| Top olan kare | %67,7 | %53,2 (3844) | %78,8 |
| Top ESTIMATED (top olan karelerde) | %38,6 | %24,4 | %52,8 |
| Top z < −0,5 m | %0,4 | %0,0 | %0,8 |

- Top z maks. 13,8–26,3 m; negatif z az ama var → [0, ~30] kırpma.
- **Uzatma eksik:** uzatmaya giden 5 maçtan 3'ünde dönem 3–4 var (10506 Japonya–Hırvatistan,
  10508 Fas–İspanya, 10517 Arjantin–Fransa). **10510 Hırvatistan–Brezilya ve 10511 Hollanda–Arjantin'de
  tracking yalnız dönem 1–2.** Penaltı atışları hiçbir maçta beklenmez.

**Sonuçları:** Ön eğitimde kayıp yalnız VISIBLE yuvalarda (maskeli kayıp); ESTIMATED oranı 3. araştırma
sorusu (gürültüye sağlamlık) için gerçek gürültü kaynağı. Top olan karelerde bile savunmacıların yaklaşık
yarısı tahmin → yalnız VISIBLE hedefle eğitilirse örnek sayısı ciddi düşer; pencere başına asgari görünür
oyuncu eşiği okuyucu planında belirlenecek.

**Okuyucu kararları (plan `docs/plans/2026-11-03-pff-okuyucu.md`, ölçümler 3840/3850/3841):**
- **Yumuşatılmış konum.** Ham izlerde karelerin %50'si önceki kareyle aynı (etkin 15 Hz); ham oyuncu hızı
  p99,9 42 m/s, yumuşatılmış 8,4 m/s. Ham top olay anında sahipten p50 2,3 m / p90 10,8 m uzak;
  yumuşatılmış top olaya sabit ama olaylar arası doğrusal (havadaki top eğrisi yok → IDSSE ile alan farkı).
- **Ölü top:** olay durum makinesi (OUT/END/VID ölü; OTB/başlama oyunda) + `home_ball` sahipliği + top var.
  Topsuz kareler ana kamera dışı: oyuncuların %100'ü ESTIMATED (3840'ta 152 parça, 45 dk).
- **Görünürlük eşiği Dataset'te.** Savunmacı görünürlüğü topa uzaklıkla düşüyor (<15 m %79–94,
  >30 m %16–43). 5 s pencerede ort. ≥0,7 görünür savunmacı: 3850 %73, 3840 %31, 3841 %14 → sert eşik
  maç/kamera tarzına göre seçer. Ön eğitimde {0; 0,5; 0,7} ablasyonu.
- kloppy'nin PFF okuyucusu kullanılmadı: görünürlüğü atıyor, dosyayı tümüyle belleğe okuyor, yinelenen
  kareleri ayıklamıyor. Forma numarası `jerseyNum` metin (str).

**İşlenmiş veri (`data/processed/pff/<id>.npz`, 2026-11-03):** `scripts/veri_isle.py --kaynak pff`
(6 süreç, maç başına ≈30 s). npz alanları IDSSE ile aynı + **`gorunur` [N,23]** (IDSSE'de = `mask`).
- 64 maç, 17 253 segment, **3567 dk oyunda (≈59,5 saat, IDSSE'nin ≈10 katı)**; maç başına 43–75 dk,
  ort. segment 12,6 s. Toplam 338 MB.
- Akıl sağlığı: oyuncu hızı p99,9 7,7–9,6 m/s (ort. 8,6); 12 m/s aşımı <0,04 %; saha dışı <0,01 %;
  eksik yuva ≈0 (PFF her oyuncuyu dolduruyor → eksiklik `gorunur`'da).
- Segment içi görünürlük (maç ort.): hücum %57 (40–69), savunma %60 (41–76), top %69 (54–80).
- Maçta görünen oyuncu sayısı 26–35. Kadroda olmayan forma uyarısı çıkmadı.
- Rol kodları: PFF `positionGroupType` (GK, LCB/MCB/RCB, LB/RB, LWB/RWB, DM/CM/AM, LM/RM, LW/RW, CF)
  `ROL_KODLARI` sonuna eklendi; IDSSE indisleri değişmedi. PFF ve DFL kodları ayrı gömme satırı →
  transfer için ortak rol sözlüğü kararı model planında.
- Mini harita: `scripts/mini_harita.py <id> --kaynak pff` (tahmin konumlar içi boş daire).

**Uzatma etiket hatası (2026-11-05, PFF–StatsBomb 360 karşılaştırmasıyla bulundu):** 10506 Japonya–Hırvatistan
ve 10517 Arjantin–Fransa'nın **uzatma dönemlerinde (3–4) tracking takım listeleri ters.** Kanıt: SB noktaları
ancak PFF takımları değiştirilip 180° çevrilince ~3 m'de örtüşüyor (değiştirmeden ≥7 m); kalecilerden çıkan yön
meta'nın `homeTeamStartLeftExtraTime`'ı ile çelişiyor (diğer 62 maçın 1–2. dönemlerinde ve 10508'in uzatmasında
uyumlu); SB olay takımları kadrolarla tutarlı. `home_ball` da aynı ters etiketle tutarlı (topa en yakın = sahip
%83) → eski npz'lerde hücum/savunma ayrımı doğruydu, **oyuncu kimlikleri ve rol kodları yanlıştı**. Forma
numaraları listenin kendi kadrosundan atanmış görünüyor (takımlar çevrilince kadroda olmayan formalar çıkıyor:
Japonya #4 Itakura cezalı, #11 Kubo oynamadı) → kimlik kurtarılamıyor. **Karar: bu dönemler okuyucuda
dışlanır** (`pff.TAKIM_TERS_DONEMLER`); iki maç yeniden işlendi. PFF toplamı 3567,1 → **3533,9 dk**, segment
17 253 → **17 051**. Okuyucu artık kaleci yönü meta ile çelişirse uyarı veriyor.

## Metrica örnek verisi — incelendi 2026-11-04, işlendi 2026-11-20 (yalnız sıfır atış testi)

**Kaynak:** github.com/metrica-sports/sample-data → `data/raw/metrica/` (175 MB). Lisans dosyası yok; README:
"sorumlu kullan, herkese açık kullanımda kaynağı belirt". Takım/oyuncu/lig anonim.
- 3 maç: Oyun 1–2 CSV (ev/deplasman ayrı, koordinat [0,1], (0,0) sol üst, saha 105×68), Oyun 3 EPTS (FIFA) +
  JSON olay; kloppy `metrica.load_tracking_csv` / `load_tracking_epts` okuyor.
- 25 Hz, maç başına ≈95 dk ham (ölü top dahil); **her karede 22 oyuncu** (%100) → tam saha. Kadraj dışı
  oyuncular tahminle mi doldurulmuş, **doğrulanmadı** (görünürlük alanı yok).
- Akıl sağlığı (bizim ölçüm): oyuncu hızı p99,9 8,0–8,1 m/s (IDSSE 8,1–8,4), 12 m/s aşımı <%0,04, ardışık aynı
  konum %0,5–0,7 → IDSSE düzeyinde temiz. Oyuncu x −3,8…110 m (saha dışına birkaç metre, normal).
- **Top z YOK**, top durum (oyunda/ölü) YOK (Oyun 3'te `ball_state` boş) → ölü top olaydan (BALL OUT, SET
  PIECE) çıkarılmalı. Top olan kare %59–68. Pozisyon kodu yok → yalnız şablon yuvaları (kaleci konumdan).
- Olay: 1745–1935/maç (PASS, RECOVERY, BALL LOST, CHALLENGE, SET PIECE, SHOT…), tracking ile senkron.

**Okuyucu (`ghostdef.data.metrica`, plan `docs/plans/2026-11-20-metrica-sifir-atis.md`):** maçlar `metrica_1..3`.
Oyun 1–2 CSV'si pandas ile (kloppy'nin CSV okuyucusu y'yi kendisi çeviriyor, EPTS okuyucusu çevirmiyor → iki yol aynı
ham koordinatta tutulsun diye), Oyun 3 kloppy EPTS. Ham (0,0) sol üst, y aşağı → `y = (1 − y) × 68`. Yön kontrolü:
savunmanın en ileri oyuncusu medyan x 96–99 m, hücumun en geri oyuncusu 9–16 m (IDSSE 91–92 / 14–16) → doğru.
- **Ölü top (olaydan):** dönem başı → ilk SET PIECE; BALL OUT bitişi, gol olan SHOT bitişi ve FAULT RECEIVED
  başlangıcı → sonraki SET PIECE. Ayrıca top NaN ise segment dışı (ortak format). Planda yalnız BALL OUT vardı;
  faul ve gol eklendi (aynı kuralın doğal uzantısı). Kural uyumu: top NaN iken olay "ölü" %69–81, olay "ölü" iken
  top NaN %78–90 → iki kural tam örtüşmüyor (top canlı oyunda da kayboluyor); segment ikisini birden ister, temkinli.
- **Sahiplik (olaydan):** son PASS/CARRY/SHOT/RECOVERY/SET PIECE'in takımı; BALL LOST/CHALLENGE değiştirmez;
  dönem başında sıfırlanır. Belirsiz kare %0,1–0,5.
- Pozisyon kodu hepsinde "?" (Oyun 3'te kloppy GK veriyor ama üç maç aynı kuralla olsun diye kullanılmadı).
- Oyun 3: 35 farklı oyuncu ama her karede takım başına tam 11 (çok değişiklikli demo maçı).
- **İşlenmiş:** `data/processed/metrica/*.npz`: 255 / 230 / 267 segment, 49 / 51 / 59 dk, ortalama segment 11,6–13,3 s
  (IDSSE 7,7–12,0 s; olaydan sahiplik daha az kesiyor olabilir), hız p99,9 8,1–8,3 m/s. Mini harita
  `outputs/mini_harita/metrica_1_seg184.gif`.

## StatsBomb Open Data 360 — incelendi 2026-11-04, işlendi 2026-11-05

**Kaynak:** github.com/statsbomb/open-data → `data/raw/statsbomb/` (`scripts/veri_statsbomb_indir.py`: WC 2022'nin
64 maçı için events + lineups + three-sixty, 661 MB).
User Agreement: ticari kullanım ve yeniden dağıtım yok, yayında StatsBomb logosu.
- 360 olan turnuvalar: WC 2022 (**64/64 maç**, PFF ile aynı maçlar), Euro 2020/2024, 1. Bundesliga 2023/24,
  La Liga 2020/21, Ligue 1 2021/22–2022/23, MLS 2023, AFCON 2023, kadın Euro 2022/2025, kadın WC 2023.
- **Tracking değil, olay anı fotoğrafı:** olayların %84–93'ünde bir kare (Pass, Ball Receipt, Carry, Pressure…),
  kareler arası medyan 1 s ama sürekli zaman serisi yok.
- Karede yalnız yayın kadrajındaki oyuncular: medyan 13–18 (p10 9–13, maks 21; **22 oyunculu kare %0**),
  rakip takımdan medyan 6–9. `visible_area` poligonu = sahanın medyan %24–34'ü.
- Oyuncu alanları yalnız `teammate`, `actor`, `keeper`, `location` → **kimlik yok**, kareler arası eşleme yapılamaz.
- Sonuç: 5 s yörünge penceresi kurulamaz → hayalet modelinin eğitim/test verisi olamaz. Kullanılabilecek yerler:
  (1) gerçek yayın kamerası görünür alan poligonları (AS3 kamera maskesi), (2) aynı 64 maçta PFF konumlarının
  bağımsız kontrolü, (3) pas modeli (planlı, 11. hafta).

**Okuyucu (`ghostdef.data.statsbomb`):** 360 dosyaları ham JSON'dan (kloppy'nin olay okuyucusu `visible_area`'yı
dönüştürmüyor); koordinat dönüşümü kloppy'nin standart saha → IFAB bölge eşlemesi (eksen başına parça parça
doğrusal, kırılma noktalarından vektörel; kloppy ile fark 1e-14 m). 120×80, sol üst, y aşağı → 105×68 m, sol alt,
y yukarı (y = 68 − f(y)). Kareler olay takımı bakışında (hücum +x); mutlak koordinata PFF'nin dönem yönüyle
(`pff_sb.sb_mutlak`). Maç eşleme (tarih + takım adı) 64/64, ad benzerliği 1,0, ev/dep tersliği yok.

**İşlenmiş:** `data/processed/pff_sb/<pff_id>.npz` (eşleşen nokta çiftleri, görünürlük sayaçları, mutlak
koordinatlı 360 kareleri) ve `data/processed/statsbomb/kamera_alanlari.npz` (P2 kütüphanesi). Sonuçlar
`docs/deney_notlari.md` → "PFF–StatsBomb 360".

## Pas verisi (PFF olay + StatsBomb 360) — işlendi 2026-12-14

Plan `docs/plans/2026-12-14-pas-modeli.md`. `ghostdef.data.pas`, `scripts/pas_veri.py` → `data/processed/pas/{pff,sb}.npz`
(satır = pas, oyuncu dizileri [N,22,…]: yuva 0–10 pasörün takımı, 11–21 rakip; hücum +x, metre 105×68).
- **PFF:** pas (PA) + orta (CR; sonuç `crossOutcomeType`, pasör `crosserPlayerId`). Şartname v2.5: B engellendi, C tamam,
  D savunma kesmesi, O saha dışı, S duruş, I/G istemsiz şut/kendi kale; veride şartnamede olmayan 'U' (dışlandı).
  Açık oyun = `gameEvents.setpieceType == "O"`. Ters dönemler (10506/10517 uzatma) dışarıda. **61 636 açık oyun pas
  (%82,7 başarı; 1 615 orta, %20,6)**. Hedefi bulunamayan 418 (%0,68, çoğu orta) → `hedef_xy` NaN.
- **Olay anlık görüntüsü = pas anı:** `eventTime` anındaki ham tracking karesiyle oyuncu/top farkı 0,000 m (3 maç × 150 pas);
  `startTime` ile 1,2–1,8 m. Anlık görüntüde **hız yok** (jerseyNum, x, y, visibility, confidence, positionGroupType);
  yumuşatılmamış konum, %39 ESTIMATED; pasör %86,6 VISIBLE. Pasör–top medyan 2,0 m (p99 29 m, ESTIMATED topta hatalı).
- **SB 360:** açık oyun (Open play / Recovery / Interception), 360 karesi olan **54 307 pas (%83,4)**; yuva doluluğu ort.
  15,2/22; hedef = `end_location` (başarısızda kesilme yeri → etiket sızıntısı); top z yok.
- **Eşleme (2026-12-14, zaman tabanlı):** maç + dönem + takım, δ-düzeltmeli |dt| ≤ 0,5 s (δ dönem başına, medyan −0,49 s),
  Macar maliyeti |dt|, mesafe eşiği yok; pasör PFF–SB farkı `eslesme_uzaklik` (medyan 2,7 m, p90 6,8 m, >10 m %5,5) →
  **52 189 çift** (PFF %84,7, SB %96,1), etiket uyuşmazlığı %1,1. Eski kural (±1 s + pasör ≤6 m) 45 770 veriyordu; kaçan
  çiftlerin zaman farkı medyan 0,06 s, etiket uyumu %96–98 → mesafe farkı PFF'nin ESTIMATED pasör konumundan.
  **Seçim yanlılığı:** eşleşen/eşleşmeyen pasör VISIBLE %94,0/%44,2, başarı %84,0/%75,2 (eşleşmeyenlerin çoğu SB'de 360
  karesi olmayan kadraj dışı paslar) → P2 yalnız eşleşenlerde, bu yanlılıkla birlikte raporlanır. Sorunlu yerler: uzatma
  dönemleri, 10512 d1 ilk ~15 dk (yerel δ ≈1,8 s farklı; düzeltilmedi, ~220 pas). "Orta" tanımı kaynaklar arasında farklı
  → çapraz kıyasta `ortada`'ya güvenme.
- **PFF 'U' kodu:** şartnamede ve değişiklik günlüğünde yok; yalnız ortalarda (96, açık oyunda 83). Hepsinde
  `incompletionReasonType` dolu ama alıcı/kesen/engelleyen yok; sonraki olay 54 aynı takım / 39 rakip, SB %70 "Complete"
  → anlamı belirsiz, **dışlandı**.

## SoccerNet-GSR (Game State Reconstruction) — okuyucu 2026-12-17 (plan `docs/plans/2026-12-16-video-girisi.md`, adım V1)

**Dosyalar (git dışı, `data/raw/gsr/`):** `valid_etiket.zip` (58 klip, `SNGS-0xx/Labels-GameState.json`), `valid_3klip-*.zip`
(sn-gamestate tahmini, klip 021/022/023: `0xx.csv` + `0xx_image.csv`). Okuyucu `ghostdef.data.gsr` → `HamMac` (+ `yeniden_ornekle`).
- 25 fps, klip 750 kare (30 s). Kategori kimlikleri: 1 oyuncu, 2 kaleci, 3 hakem, 4 top, 5 saha çizgisi (görüntü anotasyonu, saha
  konumu değil), 6 kamera, 7 diğer. Okuyucu 1/2/4'ü alır; hakem, diğer, çizgi, kamera ayıklanır. `attributes`: role, jersey, team
  (left/right/None). Kare sırası `images` listesi sırasıdır (image_id ↔ kare indisi); tahminde `0xx_image.csv` `id` ↔ `frame` (0 tabanlı).
- Konum = `bbox_pitch.{x,y}_bottom_middle` (metre, orijin saha ORTASI; ayağın zemine izdüşümü). Yalnız kadrajdakiler etiketli → o karede
  satır yok = `gorunur` False. 58 klipte 1/2/4 kategorisinde 686 420 anotasyonun 10 584'ünde (%1,5) `bbox_pitch` boş → okuyucu atlar.
- **Koordinat dönüşümü:** GSR y AŞAĞI (üst çizgi −34; kare 1 oyuncularında `bbox_image` y ↔ `bbox_pitch` y korelasyonu +0,94) →
  x' = x + 52,5, y' = 34 − y (sol alt, y yukarı, ortak format). **Hücum yönü çevrilmez** (kamera/takım yönü V3'te; GSR'de left/right takım
  etiketi var ama hangi takım hücumda belirlenmedi). y yönü tek klip korelasyonuyla doğrulandı, saha çizgisi poligonlarıyla değil.
- **Top VAR (yalnız etikette), z yok** (NaN; saha izdüşümü, havadaki top kaymış olabilir). Kare başına ~1 top (birden fazlaysa ilki).
  **Tahminde top:** GSR V1–V4'te etiket topu kullanılır; TrackLab ham CSV'sinde `role == "ball"` satırları vardır ancak seyrektir (etiketsiz V5'te `video_giris.top_tablosu` + 40 m/s hız süzgeciyle kullanılır; TRT geniş açı karelerinin yalnız %20,2'sinde tespit). Top olmayan kare = `top_gorunur` False.
- Takım: left → 0, right → 1; iz için çoğunluk değeri (kare başı etiket konum hatası ölçümünde satır değeri). Rol: kaleci çoğunluğu.
  Oyuncu ekseni = ham `track_id` (klip içinde benzersiz). **Kimlik kopması:** tahminde 021/022/023 için 80/84/59 iz, etiket 21/21/21
  (oyuncu+kaleci; üç klip birlikte 232 tahmin izi / 68 gerçek) → izler birleştirilmedi, ham track_id korundu (çözüm V3).
- 25 → 10 Hz: `ortak_format.yeniden_ornekle` (doğrusal, görünürlük temkinli: iki komşu da görünür).

**Tahmin ↔ etiket konum hatası** (`scripts/gsr_konum_hatasi.py` → `outputs/sonuclar/gsr_konum_hatasi_3klip.csv`; 25 Hz kareler; aynı karede aynı
(takım, rol) içinde Hungarian, eşik 5 m üstü eşleşmemiş; eşleşme oranı = eşleşen / etiket nesnesi; hakem ve top hariç):

| klip | etiket nesne | tahmin nesne | eşleşme | medyan (m) | p90 (m) |
|---|---|---|---|---|---|
| 021 | 10 735 | 9 898 | %82,4 | 0,58 | 1,85 |
| 022 | 9 107 | 8 303 | %87,1 | 0,51 | 1,25 |
| 023 | 14 381 | 11 132 | %60,5 | 1,65 | 3,56 |

Eşleşmeyenler: tahmin kadrajdaki oyuncuyu kaçırmış, takım/rol yanlış, ya da >5 m. Hata yalnız eşleşenler üzerinden (seçim yanlılığı: iyimser).

### V3 ön işleme (2026-12-17; plan `docs/plans/2026-12-17-video-v3-on-isleme.md`)

`ghostdef.data.gsr_on`, `scripts/gsr_isle.py` → `data/processed/gsr/{etiket,video}/<klip>.npz` (git dışı) + `outputs/sonuclar/gsr_on_isleme.csv`
(klip başına özet; `dev` sütunu). Tahmin zip'leri `data/raw/gsr/valid_*.zip` (etiket zip'i hariç) içinden klip listesiyle okunur (`gsr.tahmin_klipleri`);
yeni zip gelince aynı betik, CSV'de klip satırı üzerine yazılır. **Geliştirme klipleri 021/022/023; eşik/yöntem kararları yalnız bunlarda, diğerleri test.**
- **V3.0 eksen:** kare başına ayak noktalarından (bbox_image alt orta ↔ bbox_pitch) H kestirilip GSR koordinatında bilinen çizgiler görüntüye izdüşürüldü
  (`scripts/gsr_eksen_dogrula.py`, 021/022/023, her 5. kare): "Side line top" anotasyonu y=−34 çizgisinin izdüşümüne medyan 10 px; y çevrilirse (+34) ≈900–1240 px
  → y aşağı, `y' = 34 − y` DOĞRU. Sol ceza sahası çizgisi x=−36'ya 3–5 px (x çevrilirse görüntüde yok). Etiket takımları: 021'de takım 0 solda (kaleci x≈5), 023'te
  takım 1 sağda (x≈100) → takım left/right etiketi klip içinde sabit, hücum yönü kaleci x'inden. Mini harita `outputs/gsr/eksen_<klip>.png`.
- **Temizlik:** sahadan >10 m taşan oyuncu satırı (top >60 m) atılır (bozuk izdüşüm: 022'de y≈1400 m): etiket 022'de 52 (top), tahmin 022/023'te 21/7 satır.
- **V3.1 iz birleştirme (yalnız video kolu):** aynı takım+rol, zaman örtüşmesi yok, boşluk ≤10 s, uç mesafesi ≤ 8 m/s·boşluk + 2 m, tek Hungarian
  (maliyet = mesafe + boşluk s). Plandan sapma: pay 1→2 m, boşluk üst sınırı 10 s (dev klipte taranan {2,4,6,10,20} s × {5,8} m/s × {0,5–3} m; ≥10 s'de kazanç yok).
  Ölçüt = etikete göre; saflık = eşleşenlerin baskın etiket kimliğine payı.

  | klip | iz tahmin önce → sonra / etiket | IDF1 önce → sonra | saflık önce → sonra | eşleşen medyan hata (m) önce / sonra | eşleşme oranı |
  |---|---|---|---|---|---|
  | 021 | 80 → 33 / 21 | 0,554 → 0,690 | 0,990 → 0,894 | 0,58 / 0,58 | %82,4 |
  | 022 | 84 → 35 / 21 | 0,619 → 0,751 | 0,982 → 0,920 | 0,51 / 0,51 | %87,1 |
  | 023 | 59 → 30 / 21 | 0,397 → 0,434 | 0,842 → 0,757 | 1,65 / 1,65 | %60,5 |

  İz sayısı tahmin/etiket 3,8/4,0/2,8× → 1,6/1,7/1,4× (hedef ≤1,5×: 023'te sağlandı, diğerlerinde değil). Birleştirme konumu değiştirmez → hata aynı;
  bedel: saflık düşer (yanlış birleştirme). Birleştirme sonrası da takım başına pencerede >11 iz kalır (video kolunda pencere başına ~2–4 iz kırpıldı:
  en az geçerli karesi olanlar atılır; yanlış pozitif/kopuk kısa izler).
- **V3.2:** top ve sahip takım **etiketten** (iki kolda aynı, pencere listesi etiketten). Sahip = kare başı topa en yakın gözlenen oyuncunun takımı (≤1,5 m),
  klip içinde ileri/geri doldurulur, pencere çoğunluğu (eşitlikte son kare). Yön: kalecilerin klip medyan x'i (yalnız biri görünüyorsa onunla; üçünde de tek kaleci
  göründü → "kaleci(tek)"), pencere başına hücum eden takım +x'e döndürülür (`dondur_180`). Elenen pencere: topsuz/sahipsiz 0 (3 klipte 26/26 pencere, adım 1 s).
- **V3.3 doldurma** (kod `doldurma` [N,23]: 0 gözlenen, 1 ara, 2 ekstrapolasyon, 3 şablon/kaleci hedefi): (a) iki ucu gözlenen ≤1 s doğrusal; (b) uçtan ≤2 s hızı
  sönümlü (τ 1 s, ≤8 m/s) öteleme; (c) kalan yuva boşlukları = PFF şablon rolünün topa göre ortalama konumu (kaleci: PFF kaleci x ortalaması + y'nin top y'sine
  doğrusal bağı) + gözlenen uçlarla süreklilik için ofset (iki uç doğrusal, tek uç 3 m/s ile söner). Plandan sapma: şablonun dayandığı "top" referansı hız sınırlıdır
  (6 m/s; uzun paslarda şablon oyuncu hızından hızlı kaymasın; önce Gaussian σ denendi, 022'de ivme aşımı %3–4 kaldı → hız sınırı %0,7). Doldurulanlar `gorunur=False`,
  `mask=True`; kaleci görünmüyorsa şablon ataması için sentetik kaleci konur (yoksa en yakın oyuncuyu kaleci sanır). Top: ≤1 s boşluk doğrusal.
- **V3.4:** her 5 s pencere (50 kare, adım 1 s → 30 s klipte 26) ayrı segment; yuvalar PFF şablonuyla (`yuva_haritasi`; şablon PFF 56 eğitim maçından,
  `data/processed/gsr/pff_sablon.npz` önbelleği) sıralı → `PencereVeriSeti(..., sablon=None)`; başka şablonla (`sablon=...`) yeniden sıralama da çalışır. npz = ortak
  format alanları + `doldurma`. Dataset kurulum A yüklemesi iki kolda 78 pencereyle (3 klip) çalıştı; `kontrol()` iki kolda geçer sayılabilir (aşağıda).
- **Özet (dev 021/022/023; yuva oranları pencere×kare×yuva payı):**

  | klip | kol | gözlenen | ara | ekstrap. | şablon | ivme aşımı >12 m/s |
  |---|---|---|---|---|---|---|
  | 021 | etiket | %62,6 / 67,0 | %0,2 / 0 | %8,6 / 10,5 | %28,6 / 22,5 | %0,9 |
  | 021 | video | %54,2 / 59,1 | %3,4 / 4,0 | %21,3 / 15,8 | %21,1 / 21,1 | %4,1 |
  | 022 | etiket | %51,6 / 56,9 | %0 / 0 | %15,7 / 19,1 | %32,8 / 24,1 | %0,7 |
  | 022 | video | %48,5 / 47,4 | %3,2 / 3,5 | %21,9 / 27,6 | %26,5 / 21,6 | %3,1 |
  | 023 | etiket | %86,7 / 88,7 | %0,2 / 0,3 | %3,6 / 2,1 | %9,5 / 8,9 | %0,3 |
  | 023 | video | %46,3 / 72,6 | %5,5 / 6,7 | %11,5 / 8,6 | %36,7 / 12,1 | %5,4 |

  (hücum / savunma yuvaları.) Etiket kolunda doldurulan–doldurulan geçişlerde aşım %0,9; video kolundaki aşım gözlenen konumlardaki tracker sıçramalarından
  (en az biri gözlenen geçişlerde %6,7; p99,9 62–371 m/s; saha dışı oranı 021'de %4). Top yuvası gözlenen: %100 / %83 / %100.
- **V3.6 sıçrama süzgeci (yalnız video kolu; `gsr_on.sicrama_suz`, `gsr_isle.py --suzgec`, varsayılan 12 m/s, 0 = kapalı/ham kol):** iz birleştirmeden sonra, 25 Hz
  gözlenen noktalarda önceki VE sonraki gözlenen noktaya hız > eşik ise nokta atılır (uçlarda tek komşu; 2 tur) → "gözlenmedi", sonra (a)/(b)/(c) ile dolar.
  Etiket koluna uygulanmaz. Eşik yalnız dev klipleri; kalıcı seviye kayması yakalanmaz. Tarama (aşım = `kontrol()` >12 m/s, video kolu; etiket %0,9/0,7/0,3):

  | eşik m/s | 021 aşım / atılan / medyan hata | 022 | 023 |
  |---|---|---|---|
  | kapalı | %4,1 / 0 / 0,579 | %3,1 / 0 / 0,511 | %5,4 / 0 / 1,647 |
  | 10 | %0,9 / %18,0 / 0,529 | %1,6 / %12,4 / 0,490 | %1,0 / %16,0 / 1,605 |
  | **12** | %0,9 / %13,9 / 0,536 | %1,7 / %9,4 / 0,493 | %1,2 / %12,8 / 1,592 |
  | 15 | %1,2 / %10,5 / 0,543 | %1,8 / %6,8 / 0,497 | %1,5 / %9,8 / 1,580 |
  | 20 | %1,7 / %6,8 / 0,556 | %2,1 / %4,2 / 0,501 | %2,1 / %6,9 / 1,585 |

  12 seçildi (aşımı etikete en çok yaklaştıran 10–12 arası; 10'da atılan daha fazla, `kontrol()` eşiğiyle aynı). Atılan oran 25 Hz'te gözlenen noktaların %9–14'ü
  (çoğu ≤1 m'lik tracker titremesi; eşleşen medyan hata iyileşir, kötüleşmez); gözlenen yuva oranı yaklaşık %5–10 puan düşer (atılanlar ara değer/ekstrapolasyonla dolar).
  Aşım etiket düzeyine inmedi (022/023'te 2–4×); p99,9 62–371 → 24–128 m/s. V4'te süzgeçsiz ham satır da raporlanır (`--suzgec 0 --cikti ... --csv ...`).
  **10 Hz denemesi (`--suzgec_hz 10`, `gsr_on.sicrama_suz_hz`):** hız 0,1 s kovalarında (kova ortasına en yakın ham kare; kova ortalaması sıçramayı sulandırıp daha kötü çıktı) ölçülür,
  atılan kovanın 25 Hz satırları atılır. Eşik 12'de aşım video 021/022/023: 25 Hz %0,9/1,7/1,2, 10 Hz %2,5/2,1/3,0 (kapalı %4,1/3,1/5,4); atılan %3,2–4,5 (25 Hz'te %9–14);
  eşleşen medyan hata ≈ aynı. 10 Hz az nokta atar ama sıçramaların yarısını bırakır → aşım hedefi için 25 Hz kalır.
- **Test bölmesi (54 klip, 2026-12-18; `gsr_on_isleme{,_ham}.csv`):** `valid_p0..p5` indirildi (`096` Colab p5'ten çıkmadı → 3 dev + 54 test = 57 klip). 54 test klibinde
  eşleşen konum hatası medyanlarının medyanı **0,81 m** (p10/p90 0,52 / 2,21 m), eşleşme oranı medyan **%44,7** (dev %82,4), iz birleştirme IDF1 medyan 0,309 → 0,322,
  video kolu hücum gözlenen oranı ort. **0,342** (dev 0,411) → test kliplerinde takip ve kadraj kapsama dev'den belirgin daha zor.
- **Etiketsiz yayın videosu (V5, 2026-12-18; `ghostdef.data.video_giris`, `scripts/video_hayalet.py`):** TRT Euro 2024 finali (`data/raw/video/trt_euro24_final.mp4`, 720p,
  25 fps, 7655 kare / 5:06; Colab `SNGS-950` tahmini `data/raw/gsr/trt-*.zip`). `ffmpeg scdet` (41 kesme) + dev'den sabit geniş açı süzgeci (eğim ≥45,9°, saha içi oyuncu ≥6,
  oran ≥0,8) → %45,7 geniş açı (15 parça ≥5 s, toplam 120,4 s). Ayrıntı `docs/deney_notlari.md` → V5.

## Açık kontroller
- **Şablon kalecisi PFF'de kodla bulunmuyor:** `sablon.TW` yalnız DFL'nin "TW" kodu; PFF'de kod "GK" → her zaman
  yedek yol (kendi kalesine en yakın). PFF ön eğitim planında düzeltilmeli (6. hafta).
- PFF: 35 oyunculu maçlar (6. değişiklik + olası forma kimliği hataları) incelenebilir.
- PFF: Dataset'e `gorunur` desteği (eşik, maskeli kayıp, giriş kanalı) → ön eğitim planı.
- SoccerNet-GSR: top konumu ve kapısız indirme.
