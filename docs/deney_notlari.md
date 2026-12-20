# Deney notları

Pencere/kurulum tanımları: `docs/veri_notlari.md`. Tüm sayılar IDSSE, 7 kat bir-maçı-dışarıda-bırak,
ortalama ± std (katlar arası), metre, son 3 s (30 kare). Güncel birleşik tablo:
`.venv/Scripts/python scripts/sonuc_tablosu.py` (kaynak: `outputs/sonuclar/*_idsse.csv`).

## Baseline'lar — 2026-11-03

Plan: `docs/plans/2026-11-03-dataset-metrik-baseline.md` · betik `scripts/baseline_degerlendir.py`.

| Model | Kurulum | ADE | FDE |
|---|---|---|---|
| Rol ortalaması | A/B | 16,79 ± 1,23 | 16,96 ± 1,22 |
| Topa göre rol ort. (7×5 ızgara) | A/B | 12,33 ± 0,68 | 12,29 ± 0,67 |
| Sabit hız | B | 1,80 ± 0,08 | 4,50 ± 0,22 |

Tanı (test J03WMX, topa göre rol ort.): kare başına Macar eşleştirmesiyle ADE 11,7 → 9,9 m; yani yuva
sıralamasının payı ≈1,8 m. En kötü yuvalar DEF/MID sınırı (yuva 4: 15,5 m) ve forvet hattı; pencerelerin
%8'i (J03WMX) 3'lü veya 5'li defans → yuva anlamı kayıyor. Şablon eşleştirme notu geçerliliğini koruyor.

## LSTM (rol başına, etkileşimsiz) — 2026-11-03

Plan: `docs/plans/2026-11-03-lstm-baseline.md` · betik `scripts/lstm_egit.py` · modeller `outputs/modeller/lstm/`.
Çift yönlü, 2 katman, gizli 128; tek tohum; en çok 40 epoch, doğrulama ADE'sinde 6 epoch sabır.

| Model | Kurulum | ADE | FDE |
|---|---|---|---|
| Topa göre rol ort. | A/B | 12,33 ± 0,68 | 12,29 ± 0,67 |
| **LSTM** | **A** | **9,94 ± 2,00** | **11,19 ± 1,49** |
| Sabit hız | B | 1,80 ± 0,08 | 4,50 ± 0,22 |
| **LSTM** | **B** | **1,90 ± 0,12** | **3,45 ± 0,23** |

Kat başına ADE (A): J03WMX 8,75 · J03WN1 8,97 · J03WOH 8,27 · **J03WOY 13,00** · J03WPY 8,98 ·
**J03WQQ 13,15** · J03WR9 8,45. Kat başına ADE (B): 1,75–2,08.

Başarı ölçütü: A geçti (5 katta ≈3–3,5 m iyileşme). B'de FDE geçti (−1,05 m), **ADE geçmedi** (+0,10 m).

**Tanı 1 — B'de kısa ufuk (J03WOH, ufuk boyunca ADE, m):**

| Ufuk (s) | 0,1 | 0,4 | 0,7 | 1,0 | 1,3 | 1,6 | 1,9 | 2,2 | 2,5 | 2,8 |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM | 0,17 | 0,50 | 0,86 | 1,20 | 1,54 | 1,86 | 2,16 | 2,46 | 2,74 | 3,02 |
| Sabit hız | 0,02 | 0,17 | 0,43 | 0,78 | 1,21 | 1,71 | 2,27 | 2,89 | 3,55 | 4,26 |

LSTM ≈1,7 s'den sonra üstün, kısa ufukta anlık hızı yakalayamıyor (0,1 s'de 0,17 m hata). Sızıntı değil
(testler: gelecek görülmüyor). Neden: kayma son *konuma* göre; hız bilgisini normalize girdiden
(1 m ≈ 0,01) yeniden üretmek zor. Ayrıca B koşularının çoğunda en iyi epoch 37–40 → eğitim yetersiz.

**Tanı 2 — A'daki iki kötü kat = 3'lü defans (segment başına savunan takımın DEF sayısı):**
J03WOY deplasman 164/164 segment 3'lü; J03WQQ iki takım da 3'lü (ev 156/158, dep 130/145 + 2'li 15).
Diğer maçlarda 4'lü baskın. Eğitimde 4'lü çoğunlukta olduğundan 3'lü takımlarda yuvanın anlamı kayıyor
(ör. 4. yuva 4'lüde son defans oyuncusu, 3'lüde ilk orta saha oyuncusu). Model hatası değil, temsil (yuva sıralaması) sorunu;
J03WOH katındaki erken durmanın nedeni de bu (doğrulama maçı J03WOY).

## Şablon eşleştirme — 2026-11-03

Plan: `docs/plans/2026-11-03-sablon-eslestirme.md` · modül `ghostdef.data.sablon` · tanı `scripts/sablon_tani.py`
(şekil `outputs/sablon/sablonlar.png`). Yuva = kaleci + 10 şablon rolü; şablon her katta yalnız eğitim maçlarından
(kısıtlı k-ortalamalar), atama segment başına Macar. Hücum ve savunmaya ayrı şablon.

**Şablon kararlılığı:** 7 katın şablonları neredeyse üst üste (4'lü defans + 4'lü orta saha + 2 forvet şekli);
yalnız merkez orta saha rolleri (6, 7) katlar arasında birkaç metre oynuyor.

**Şekil hatası** (oyuncunun segment şeklinin atandığı rol ortalamasına uzaklığı, m; test maçı, kat şablonu):

| Test maçı | Hücum eski | Hücum şablon | Savunma eski | Savunma şablon |
|---|---|---|---|---|
| J03WMX | 10,72 | 6,93 | 10,00 | 6,11 |
| J03WN1 | 10,31 | 6,71 | 9,75 | 6,15 |
| J03WOH | 9,64 | 6,88 | 8,96 | 5,86 |
| J03WOY | 10,48 | 6,71 | 9,42 | 6,12 |
| J03WPY | 10,09 | 6,92 | 9,54 | 6,07 |
| J03WQQ | 12,81 | 7,14 | 12,00 | 6,47 |
| J03WR9 | 10,49 | 6,93 | 9,08 | 5,98 |

**Baseline'lar, şablonla** (`outputs/sonuclar/baseline_sablon_idsse.csv`):

| Model | ADE eski | ADE şablon | Kat başına ADE (şablon) |
|---|---|---|---|
| Rol ortalaması | 16,79 ± 1,23 | 14,97 ± 0,95 | 13,87–16,67 |
| Topa göre rol ort. | 12,33 ± 0,68 | **9,85 ± 0,32** | 9,23–10,24 (J03WQQ 13,88 → 9,73) |
| Sabit hız | 1,80 ± 0,08 | 1,80 ± 0,08 | yuva sırasından bağımsız (beklenen) |

Şablonla yeni A çıtası: topa göre rol ortalaması **9,85 m** (eski LSTM-A'nın 9,94'ü bu çıtanın üstünde kalıyor).

## LSTM, şablon yuvalarıyla — 2026-11-03 (güncel karşılaştırma)

Modeller `outputs/modeller/lstm_sablon/`, sonuçlar `outputs/sonuclar/lstm_sablon_idsse.csv`.
B: sabit hız tabanı, en çok 60 epoch (onaylı sapma, LSTM planına bakın).

| Model | Kurulum | ADE | FDE |
|---|---|---|---|
| Topa göre rol ort. (şablon) — çıta | A | 9,85 ± 0,32 | 9,81 ± 0,31 |
| LSTM, eski sıra | A | 9,94 ± 2,00 | 11,19 ± 1,49 |
| **LSTM, şablon** | **A** | **5,84 ± 0,38** | **6,03 ± 0,37** |
| Sabit hız — çıta | B | 1,80 ± 0,08 | 4,50 ± 0,22 |
| LSTM ilk sürüm (konum tabanı, 40 epoch), eski sıra | B | 1,90 ± 0,12 | 3,45 ± 0,23 |
| LSTM (sabit hız tabanı, 60 epoch), eski sıra | B | 1,18 ± 0,04 | 2,75 ± 0,09 |
| **LSTM (sabit hız tabanı, 60 epoch), şablon** | **B** | **1,15 ± 0,05** | **2,68 ± 0,14** |

Kat başına ADE, LSTM-A şablon: J03WMX 5,69 · J03WN1 6,07 · J03WOH 5,27 · J03WOY 6,22 · J03WPY 5,77 ·
J03WQQ 6,42 · J03WR9 5,45 (3'lü defans maçları J03WOY/J03WQQ artık diğerleriyle aynı düzeyde).
Kat başına ADE, LSTM-B şablon: 1,09–1,25.

**Yorum:**
- Şablon planının başarı ölçütleri karşılandı: 3'lü defans katları 13,0/13,2 → 6,2/6,4 m (< 10 m); 4'lü defans
  katları kötüleşmedi, ≈3 m iyileşti; katlar arası std 2,00 → 0,38. A'da erken durma artık 8–21. epoch.
- B'de şablonun etkisi küçük (−0,03 m ADE): yuva kendi geçmişini gördüğü için yuva anlamı daha az önemli.
- B'de en iyi epoch'lar hâlâ 48–59/60 → daha uzun eğitim biraz daha kazandırabilir (7. hafta ayarına not).
- **Varsayılan bundan sonra şablon yuvaları.** Transformer ve sonrası şablonla eğitilir; eski sıra yalnız
  karşılaştırma için.

## PFF–StatsBomb 360 karşılaştırması (P1) — 2026-11-05

Plan: `docs/plans/2026-11-05-metrica-statsbomb.md` · modül `ghostdef.data.pff_sb` · betik `scripts/pff_sb_karsilastir.py`
· sonuçlar `outputs/sonuclar/pff_sb360*.csv`, şekil `pff_sb360.png`. 64 maç, 200 bin 360 karesi, **2,78 M eşleşen
nokta**. Fark = iki yayın tabanlı ölçümün farkı (StatsBomb'un kendi hatası bilinmiyor), mutlak PFF hatası değil.

**Hizalama ve yön (sağlık kontrolleri):** zaman kayması δ (t_pff = t_sb + δ) maç/dönem başına veriden; medyan
−0,4 / −0,5 s (aralık −1,9…+0,5), eğri keskin (δ±2 s'deki medyan en iyinin 1,3–2,2 katı). Yön hipotez testi her
dönemde doğru dönüşümü seçiyor (doğru ≈3 m, 180° ≈35 m, ayna ≈15 m). Uzatma etiket hatası bu testle bulundu
(veri notları → PFF). Eşleşmeyen SB noktası (10 m eşik) maç medyanı %8.

| Grup | n | Medyan (m) | p90 (m) |
|---|---|---|---|
| VISIBLE | 2,59 M | **2,76** | 5,74 |
| ESTIMATED | 192 bin | **4,47** | 8,46 |
| VISIBLE, sabit kayma düzeltilmiş | | **2,50** | 5,08 |
| ESTIMATED, sabit kayma düzeltilmiş | | 4,34 | 8,27 |
| VISIBLE, PFF ham (yumuşatılmamış) konum | | 2,58 | 5,50 |
| Kaleci, kimlik kesin, VISIBLE | 54 bin | 2,37 | 5,07 |
| Kaleci, kimlik kesin, ESTIMATED | 3,9 bin | 3,33 | 7,32 |
| VISIBLE, PFF hızı < 2 / 2–5 / > 5 m/s | | 2,67 / 2,86 / 3,21 | |

**Bulgular:**
1. **Sabit kayma:** maç başına (SB − PFF) medyan vektörü x −0,23 m, **y +1,54 m** (maç aralığı 0,3–2,2 m); iki dönemde
   ve iki takımda aynı → kamera/anotasyon kuralı farkı (ör. konumun gövdeden mi ayaktan mı zemine izdüşürüldüğü),
   yön hatası değil. Çıkarılınca VISIBLE farkı 2,76 → 2,50 m.
2. **Kalan VISIBLE farkı ≈2,5 m ve hıza zayıf bağlı** (durağan 2,67 → hızlı 3,21 m): fark çoğunlukla uzamsal
   (iki sistemin konum gürültüsü), zamanlama payı küçük. Topa uzaklıktan bağımsız (2,75–2,76 m).
3. **ESTIMATED ≈1,7 m daha kötü** (4,47 vs 2,76; kimlik kesin kalecide 3,33 vs 2,37). Topa uzaklıktan bağımsız.
4. **Ham PFF konumu SB'ye yumuşatılmıştan yakın** (2,58 vs 2,76) → Kalman yumuşatması küçük bir gecikme/sapma
   ekliyor olabilir; eğitimde yumuşatılmış konum kararı (hız sıçramaları) değişmiyor, not.
5. **Önemli sınırlılık:** SB yalnız kadrajdaki oyuncuları verdiği için çiftlerin %93'ü PFF'de VISIBLE; ESTIMATED
   çiftler kadraj kenarındaki (iki sistemin kamerayı farklı yorumladığı) oyuncular. **Kadrajın tamamen dışındaki
   ESTIMATED konumların hatası 360 ile ölçülemiyor**; 4,5 m o grup için alt sınır olarak okunmalı.

**Kullanım:** (i) PFF ön eğitiminde ESTIMATED konumlar VISIBLE'dan belirgin kötü → maskeli kayıp / görünürlük eşiği
ablasyonu gerekçeli (6. hafta). (ii) AS3 gürültü büyüklüğü: yayın tabanlı konum gürültüsü ölçeği ≈2,5 m medyan
(VISIBLE, kayma düzeltilmiş), kadraj kenarı tahmininde ≈4,3 m; OU gürültüsünün varyansı buradan kalibre edilecek
(zaman bağıntısı 360'tan ölçülemiyor, kimlik yok).

## Kamera alanı kütüphanesi (P2) — 2026-11-05

Betik `scripts/kamera_alanlari.py` → `data/processed/statsbomb/kamera_alanlari.npz` (200 222 geçerli poligon,
64 maç, PFF mutlak koordinatı ve saati), `outputs/sonuclar/kamera_alanlari*.csv`, şekil `kamera_alanlari.png`.
- Alan medyan sahanın %28,5'i (p10 %18,9, p90 %41,1); top karelerin %94,8'inde poligon içinde; poligon merkezi
  topa göre medyan (+0,1; +1,1) m. Ardışık kareler (medyan 1 s arayla) arası merkez kayması medyan 3,3 m/s, p90 17 m/s.
- **Doğrulama:** savunan takımda "kadrajda olma – topa uzaklık" eğrisi iki kaynakta neredeyse üst üste
  (PFF VISIBLE / SB alanında: 0–5 m %92/%90, 20–25 m %72/%74, 30–35 m %51/%52, 45–50 m %22/%21, ≥60 m %0/%2).
  → 360 poligonları yayın kamerasının kapsamını sadık temsil ediyor; AS3'te IDSSE'ye uygulanacak maskeler için
  dayanak. Kapsama haritası kamera tarafı (y≈0 kenarı) yakınında daha dar.

**Çıkış kodu 127 — çözüldü 2026-11-04:** gerçek kod 0xC0000409 (Windows fail-fast; Git Bash 127 gösteriyor). Neden:
cuDNN'in katmanlar arası dropout'lu LSTM **eğitimi** (dropout=0 veya yalnız eval → sorun yok); Python kapanırken
cuDNN'in statik dropout durumu yok edilirken çöküyor (`os._exit` de çöküyor). Çare `ghostdef.egitim.betik_calistir(main)`:
CUDA kullanıldıysa akışları boşaltıp `TerminateProcess` ile çıkar; başarı 0, hata 1. GPU eğiten yeni betikler de
`__main__`'de bunu kullanmalı. Artık `&&` ile zincirlenebilir.
Arka plandaki iki koşu, oturum boştayken Claude Code'un bellek baskısı korumasıyla durduruldu; `--devam` ile sürdürüldü.

## Transformer (ayrışık dikkat, şablon yuvaları) — 2026-11-17

Plan `docs/plans/2026-11-05-transformer-onegitim.md` (Bölüm T). Model `ghostdef.modeller.transformer.HayaletTransformer`
(d 128, 4 başlık, 4 blok = zaman + sosyal katman, FF 256, Pre-LN, ≈1,05 M parametre), betik `scripts/transformer_egit.py`.
Eğitim: AdamW lr 3e-4, 2 epoch doğrusal ısınma + adım başına kosinüs, en çok 60 epoch, sabır 8, tek tohum.
**Plandan sapma:** batch 128 fp32 tepe bellek 8,3 GB (8 GB'yi aşıp Windows paylaşımlı belleğine taşıyor, epoch >10 dk)
→ **batch 64 + bf16 autocast** (2,9 GB, ~30 s/epoch); çıkış başlığı fp32 (bf16 metre çözünürlüğü ~0,25 m olurdu).
Kat başına A ~10 dk, B ~25 dk.

| Model (7 kat, son 3 s) | Kurulum | ADE | FDE |
|---|---|---|---|
| LSTM (şablon, ayarsız, 3 tohum, L4) | A | 5,80 ± 0,44 | 6,00 ± 0,43 |
| LSTM (şablon, tek tohum, yerel) | A | 5,84 ± 0,38 | 6,03 ± 0,37 |
| **Transformer** (ayarlı, 3 tohum, L4) | A | **5,63 ± 0,39** | **5,72 ± 0,39** |
| Transformer (ilk koşu, tek tohum, yerel) | A | 5,68 ± 0,34 | 5,77 ± 0,31 |
| Transformer, etkileşimsiz (a3 ayarı, 3 tohum, L4) | A | 5,60 ± 0,37 | 5,68 ± 0,37 |
| Transformer, etkileşimsiz (tek tohum, yerel) | A | 5,70 ± 0,37 | 5,79 ± 0,37 |
| Sabit hız | B | 1,80 ± 0,08 | 4,50 ± 0,22 |
| LSTM (şablon, ayarsız, 3 tohum, L4) | B | 1,15 ± 0,05 | 2,67 ± 0,14 |
| LSTM (şablon, tek tohum, yerel) | B | 1,15 ± 0,05 | 2,68 ± 0,14 |
| **Transformer** (varsayılan ayar, 3 tohum, L4) | B | **0,98 ± 0,02** | **2,20 ± 0,04** |
| Transformer (ilk koşu, tek tohum, yerel) | B | 0,99 ± 0,02 | 2,21 ± 0,05 |

**Güncelleme (2026-11-27, ayar turu):** ana satırlar artık Colab L4'te 3 tohumlu koşular (± = katlar arası std, kat değeri =
3 tohumun ortalaması; tohumlar arası std A 0,01, B 0,00 m). A: lr 1e-4; B: varsayılan lr 3e-4 (ayrıntı aşağıda "Transformer
ayar turu"). İlk koşu satırları tarihçe için duruyor. LSTM de L4'te 3 tohumla tekrarlandı (2026-11-28, plan
`docs/plans/2026-11-27-l4-lstm-metrica.md`; **Transformer ayarlandı, LSTM ayarlanmadı** — ilk koşunun ayarları, B en çok 60 epoch;
tohumlar arası std A 0,03, B 0,01 m). L4 LSTM yerel sonucu tekrarlıyor (A −0,04, B 0,00 m). Etkileşimsiz satırı yerel GPU'da
tek tohum. Transfer ve mini harita bölümleri ilk koşunun modellerini kullanıyor (yeniden koşulmadı); Metrica bölümüne L4 satırları
eklendi.

L4 kat başına A: LSTM 5,73 / 6,04 / 5,22 / 6,09 / 5,66 / 6,48 / 5,37 → Transformer 6/7 katta iyi (J03WR9'da +0,11). B: Transformer
7/7 katta iyi.

Kat başına A: Transformer 5,57 / 5,62 / 5,20 / 5,98 / 5,59 / 6,33 / 5,48 (LSTM'den 6/7 katta iyi; J03WR9'da +0,03).
B: 7/7 katta iyi (0,96–1,03).

**Bulgular:**
1. Başarı ölçütü iki kurulumda da geçildi. **B'de kazanç belirgin** (ADE −%14, FDE −%18, katlar arası std yarıya indi).
2. **A'da kazanç küçük (−0,16 m) ve savunmacı etkileşiminden gelmiyor:** etkileşimsiz ablasyon 5,70 ≈ tam model 5,68.
   Yani hayalet kurulumunda savunmacıların birbirini görmesi deterministik modelde işe yaramıyor; fark mimariden
   (hücum oyuncularının birbirine ve topa dikkati, ortak bağlam yerine jeton başına bağlam). Yorum: hedef ortalama
   olunca savunmacılar arası koordinasyon bilgisi kayba yansımıyor — ortalamaya çökme (AS1) beklentisiyle tutarlı;
   etkileşimin değeri üretken modelde (örnekler arası tutarlı diziliş) aranmalı.
3. Etkileşimsiz B koşulmadı (plan yalnız A); B'deki kazancın kaynağı açık soru.

**L4 ablasyonu (2026-12-01, plan `docs/plans/2026-11-29-etkilesimsiz-l4.md`, `ayar_turu.py --asama e`, 21 iş):** a3 ayarı (lr 1e-4),
A, tohum 0–2 × 7 kat. Etkileşimsiz − a3 test ADE (aynı kat × tohum, 21 çift): **−0,021 ± 0,075 m**, etkileşimli daha iyi
**8/21** (doğrulama −0,003, 11/21) → yorum kuralına göre (≥0,05 m ve ≥15/21) **anlamlı fark yok**. Tohum ortalamaları etkileşimsiz
5,61 / 5,62 / 5,59, a3 5,64 / 5,62 / 5,62. Kat başına etkileşimsiz 5,59 / 5,59 / 5,02 / 5,91 / 5,58 / 6,26 / 5,28 (MACLAR sırası).
Bulgu 2 ayarlı modelde ve 3 tohumla doğrulandı: A'da deterministik modelin kazancı savunmacılar arası etkileşimden gelmiyor.
Not: özet hücresinin çıktısı ablasyondan önce koşulmuştu; sayılar Drive'daki 21 iş CSV'sinden `ayar_turu.etk_farki` ile yerelde
hesaplandı.

## PFF ön eğitim hattı + görünürlük eşiği ablasyonu — 2026-11-18

Plan Bölüm Ö. Betik `scripts/onegitim.py`; PFF 64 maç → 56 eğitim / 8 doğrulama (sabit tohum 0, maça göre). Şablon PFF
eğitim maçlarından (kaleci artık `GK` kodunu da tanıyor), IDSSE testine de aynı şablon. Transformer-A, kayıp ve doğrulama
ADE'si yalnız VISIBLE savunma konumlarında (`EgitimAyari.kayip_gorunur`); jeton girdisinde "görünür" biti. Eğitim adım 10
(142 bin pencere; tek yığın GPU'ya sığmadığı için `TembelYigin` ile batch başına CPU'dan), batch 64 + bf16, 1 epoch ısınma,
en çok 20 epoch, sabır 4. Doğrulama kümesi tüm eşiklerde aynı (eşik 0). Tek tohum.

| Görünürlük eşiği | Eğitim penceresi | PFF doğrulama ADE (VISIBLE) | En iyi epoch | IDSSE ADE (ince ayarsız, 7 maç) | FDE | Süre |
|---|---|---|---|---|---|---|
| 0 | 125 295 | **5,11** | 13/18 | 6,01 ± 0,26 | 6,05 | 65 dk |
| 0,5 | 88 709 | 5,16 | 17/20 | 5,97 ± 0,27 | 6,04 | 51 dk |
| 0,7 | 52 317 | 5,31 | 8/13 | **5,89 ± 0,29** | 5,94 | 20 dk |

Karşılaştırma (IDSSE, A, son 3 s): topa göre rol ort. 9,85 · LSTM 5,84 · Transformer (IDSSE'de eğitilmiş, 5 maç) 5,68.

**Bulgular:**
1. **Sıfır atış transfer şimdiden güçlü:** hiç IDSSE görmeden 5,89–6,01 m; IDSSE'de eğitilen LSTM'e (5,84) yakın,
   Transformer'a 0,2–0,3 m uzak. Farklı lig, farklı tracking sistemi (yayın vs. çok kameralı), farklı şablon.
   → İnce ayar (8–9. hafta, koşul B/C) için iyi bir başlangıç; AS2'nin yanıtı olumlu çıkma ihtimali yüksek.
2. **Eşik seçimi (protokol: PFF doğrulaması) → eşik 0.** Ancak IDSSE'de eğilim ters (0,7 en iyi, fark 0,12 m,
   katlar arası std ~0,27 → anlamlı değil). Yorum: PFF doğrulaması ESTIMATED'ı çok olan pencereleri de içeriyor, eşik
   0,7 modeli bu "zor" pencerelerde görmediği için PFF'de kötü; IDSSE ise tam görünür. 8. haftada ince ayar
   koşulları için eşik 0 (protokol) ana koşu, 0,7 ablasyon olarak tutulmalı — IDSSE'ye bakarak eşik seçmek test sızıntısı olur.
3. Eşik 0,7 sabır 4 ile epoch 8'de durdu; daha az veriyle daha erken aşırı öğrenme.
4. Açık: P1'deki PFF y +1,5 m sabit kayma düzeltilmedi; ince ayarda bu sapma kısmen öğrenilecektir, ince ayarsız
   sayılar bu kaymayı içeriyor. Düzeltme ablasyonu transfer planına.

## Transfer deneyi (AS2, koşullar A–D) — 2026-11-20 (ilk yerel koşu; güncel tablo: "Transfer L4, 3 tohum" bölümü)

Plan `docs/plans/2026-11-19-transfer-hayalet-harita.md` · betik `scripts/transfer.py` → `outputs/sonuclar/transfer_idsse.csv`
· grafik `scripts/transfer_grafik.py` → `outputs/sonuclar/transfer_grafik.png`. Transformer, kurulum A, IDSSE 7 kat (her katta
1 test + 1 doğrulama maçı), tüm koşullarda aynı PFF şablonu (`onegitim/A_esik0.pt`). Eğitim maçı alt kümesi: katın eğitim listesi
kat indisi kadar döndürülmüş ilk n maç. Tek tohum. Ayarlar: A = Transformer ayarları (lr 3e-4, ısınma 2, ≤60 epoch, sabır 8);
C = ön eğitimli modelden lr 1e-4, ısınma yok, ≤30 epoch, sabır 6; D = PFF (adım 20, eşik 0, 56 maç) + IDSSE birlikte sıfırdan,
≤12 epoch, sabır 4, kayıp yalnız VISIBLE.

| Koşul | Eğitim maçı (IDSSE) | ADE (7 kat) | C − A eşleştirilmiş | C daha iyi |
|---|---|---|---|---|
| B · yalnız PFF | 0 | 6,01 ± 0,26 | | |
| A · yalnız IDSSE | 1 | 6,10 ± 0,36 | | |
| A | 3 | 5,83 ± 0,35 | | |
| A | 5 | 5,70 ± 0,34 | | |
| C · PFF ön eğitim + ince ayar | 1 | **5,76 ± 0,33** | −0,34 ± 0,11 | 7/7 |
| C | 3 | **5,57 ± 0,36** | −0,26 ± 0,06 | 7/7 |
| C | 5 | **5,54 ± 0,37** | −0,16 ± 0,07 | 7/7 |
| D · PFF + IDSSE birlikte | 5 | **5,47 ± 0,31** | (D − C: −0,07, 7/7; D − A: −0,23, 7/7) | |

FDE (5 maç): A 5,78 · C 5,60 · D 5,53. Süre: A kat başına 5–13 dk, C 1–5 dk (en iyi epoch çoğunlukla 0–1), D ~29 dk.

**Bulgular:**
1. **AS2 olumlu:** PFF ön eğitimi her veri miktarında ve her katta (21/21) IDSSE'de sıfırdan eğitimden iyi. **Fayda temiz veri
   azaldıkça artıyor** (−0,16 → −0,26 → −0,34 m); taslaktaki hipotezin tam öngördüğü biçim. Pratik okuma: 1 maçla ince ayar
   (5,76) ≈ 3 maçla sıfırdan (5,83); 3 maçla ince ayar (5,57) 5 maçla sıfırdan (5,70) iyi.
2. **En iyi koşul D** (5,47; C'den 7/7 katta iyi ama fark küçük, −0,07 m). Bedeli ~6× eğitim süresi ve her yeni temiz veri
   kümesinde PFF'yi baştan dolaşmak; C ön eğitimi bir kez yapıp ucuz uyarlıyor. Raporda ikisi birlikte verilmeli.
3. B (6,01) A-1 maçtan iyi, A-3 maçtan kötü: alan farkı (lig/turnuva, yayın/çok kamera, PFF y kayması) ≈ 2 temiz maçlık veri.
4. **Şablon kaynağının etkisi yok:** A-5 PFF şablonuyla 5,70 vs IDSSE şablonuyla 5,68 (önceki koşu; fark +0,02, 3/7) → koşullar
   arası karşılaştırma şablondan bağımsız.
5. C'de en iyi doğrulama çoğunlukla ince ayarın 0–1. epoch'unda → lr 1e-4 hâlâ yüksek olabilir / katmanları dondurma denenebilir
   (ayar turu adayı). Ayrıca A'nın 1 maçlık katlarında en iyi epoch 12–42 → az veride sıfırdan eğitim yavaş ve oynak.
6. Sınırlılık: tek tohum; katlar arası std (0,3–0,4) maç zorluğundan, eşleştirilmiş farkın std'si küçük (0,06–0,11) → sonuç
   tohumdan bağımsız görünüyor ama 1 maçlık koşulların 3 tohumla tekrarı önerilir.

## Mini harita hayalet katmanı — 2026-11-19

`scripts/hayalet_harita.py <maç> [--segment]` → `outputs/mini_harita/<maç>_seg<no>_hayalet.gif/.mp4`. Maçın test olduğu katın
Transformer-A modeli (sızıntı yok), 5 s pencere 1 s adım, kare başına kapsayan pencerelerin ortalaması. Gerçek savunma dolu,
hayalet açık turkuaz kesikli, aradaki fark çizgisi ve anlık ortalama sapma. Örnek J03WMX segment 107 (23 s atak): sapma 6,8–7,8 m.

## Metrica sıfır atış testi (P3) — 2026-11-20

Plan `docs/plans/2026-11-20-metrica-sifir-atis.md` · betik `scripts/sifir_atis.py` → `outputs/sonuclar/sifiratis_metrica.csv`,
`outputs/sonuclar/topz0_idsse.csv` · tablo `scripts/sonuc_tablosu.py metrica`. Kayıtlı modeller yeniden eğitilmeden; her IDSSE kat
modeli (kendi şablonuyla) Metrica'nın 3 maçının hepsinde. Metrica sütunu = kat modeli başına maçların pencere ağırlıklı ortalaması →
7 kat modelinin ortalaması ± std (std model farkı; aynı 3 maç). Son 3 s, metre.

| Model | Kurulum | IDSSE (7 kat) | Metrica (3 maç) | metrica_1 / 2 / 3 |
|---|---|---|---|---|
| Topa göre rol ort. (şablon) | A/B | 9,85 | 9,14 ± 0,05 | 9,62 / 8,70 / 9,14 |
| Sabit hız | B | 1,80 | 1,60 ± 0,00 | 1,56 / 1,55 / 1,68 |
| LSTM (şablon) | A | 5,84 | 5,53 ± 0,16 | 5,96 / 4,90 / 5,74 |
| LSTM (şablon) | B | 1,15 | 0,96 ± 0,02 | 0,94 / 0,91 / 1,03 |
| Transformer (şablon) | A | 5,68 | 5,39 ± 0,12 | 5,90 / 4,74 / 5,54 |
| Transformer (şablon) | B | 0,99 | 0,87 ± 0,00 | 0,84 / 0,83 / 0,92 |
| LSTM (şablon, 3 tohum, L4) | A | 5,80 | 5,48 ± 0,13 | 5,89 / 4,84 / 5,70 |
| LSTM (şablon, 3 tohum, L4) | B | 1,15 | 0,96 ± 0,01 | 0,94 / 0,91 / 1,03 |
| Transformer (şablon, lr 1e-4, 3 tohum, L4) | A | 5,63 | 5,33 ± 0,07 | 5,81 / 4,66 / 5,52 |
| Transformer (şablon, lr 3e-4, 3 tohum, L4) | B | 0,98 | 0,87 ± 0,01 | 0,84 / 0,83 / 0,93 |
| Transfer B · yalnız PFF (tek model) | A | 6,01 | 5,81 | 6,29 / 4,98 / 6,14 |
| Transfer C · 5 maç | A | 5,54 | 5,22 ± 0,07 | 5,73 / 4,51 / 5,42 |
| Transfer D · 5 maç | A | 5,47 | **5,14 ± 0,04** | 5,68 / 4,42 / 5,34 |
| Transfer B · yalnız PFF (3 tohum, L4) | A | 5,93 | 5,68 ± 0,14 (tohum) | 6,16 / 4,89 / 5,97 |
| Transfer C-og · 5 maç (3 tohum, L4) | A | 5,52 | 5,19 ± 0,05 | 5,70 / 4,49 / 5,38 |
| Transfer D · 5 maç (3 tohum, L4) | A | 5,49 | **5,14 ± 0,02** | 5,68 / 4,43 / 5,33 |

L4 satırları (2026-11-28, `sifiratis_metrica_l4.csv`): kat modeli değeri 3 tohumun ortalaması, ± = 7 kat modeli arası std
(tohumlar arası std ≤ 0,04 m). Önceki satırlar yerel GPU'da tek tohum; baseline'lar ve Transfer B/C/D satırları yerel GPU modelleri
(L4'te yeniden üretilmedi). Sonuç değişmedi: A'da Transformer < LSTM (−0,15 m), B'de Transformer < LSTM < sabit hız; ayarlı
Transformer-A Metrica'da da 0,06 m kazandı (5,39 → 5,33).

L4 transfer satırları (2026-12-03, plan `docs/plans/2026-12-03-metrica-harita-l4-transfer.md`): L4 modelleri yerelde
`outputs/modeller/ayar/transfer/` ve `ayar/onegitim/t{t}/` (yerel ilk koşunun `transfer/D5`'i ezilmesin diye ayrı). Tüm L4 satırları
(LSTM/Transformer dahil) **yerel GPU'da yeniden ölçüldü**; Colab ölçümüyle fark ≤0,001 m → değerlendirme cihazı etkisi yok.
Sıralama aynı: A'da D 5,14 < C 5,19 < Transformer 5,33 < LSTM 5,48 < yalnız PFF 5,68. Yalnız PFF'nin tohum farkı büyük
(t0/t1/t2 5,76/5,79/5,48; t2 ön eğitimi en iyi epoch 5'te durmuştu) — IDSSE'deki 0,06'dan büyük; ince ayar bu farkı siliyor
(C tohum std 0,01). Mini harita: `hayalet_harita.py J03WMX --segment 107 --model ayar/transfer/C-og5 --ek Cog5`
→ `outputs/mini_harita/J03WMX_seg107_hayalet_Cog5.gif/.mp4`.

**Top z = 0 kontrolü (IDSSE test katları):** Transformer A 5,68 → 5,68, B 0,99 → 0,99, yalnız PFF 6,01 → 6,02, C5 5,54 → 5,54,
D5 5,47 → 5,48. Modeller top yüksekliğini neredeyse hiç kullanmıyor → Metrica'da z olmaması sonucu etkilemiyor.

**Bulgular:**
1. **Alan dışında düşüş yok:** her model Metrica'da IDSSE'den 0,2–0,3 m (B'de 0,1–0,2 m) daha düşük hata veriyor. Baseline'lar da
   aynı ölçüde düşüyor (topa göre rol ort. −0,71, sabit hız −0,20) → bu, modellerin genellemesinden çok Metrica pencerelerinin daha
   kolay olmasından (olasılıkla daha uzun, olaydan çıkarılmış sahiplik segmentleri; bilinmeyen lig temposu). Baseline'a oran
   korunuyor: Transformer-A / topa göre rol ort. 0,577 (IDSSE) vs 0,590 (Metrica); Transformer-B / sabit hız 0,55 vs 0,54.
   → Metrica sayıları mutlak değil göreli okunmalı.
2. **Sıralama üç maçta da korunuyor:** A'da D < C < Transformer < LSTM < yalnız PFF; B'de Transformer < LSTM < sabit hız.
3. **PFF ön eğitiminin faydası alan dışına taşınıyor:** Metrica'da C5 − Transformer = −0,17 m, D5 − Transformer = −0,25 m
   (IDSSE'de −0,14 / −0,21). Dikkat: Transformer satırı kat başına IDSSE şablonuyla, C/D PFF şablonuyla (IDSSE'de şablon farkı
   +0,02 m, etkisiz bulunmuştu).
4. Sınırlılık: 3 anonim maç, lig bilinmiyor; maçlar arası fark (4,4–6,3 m) model farklarından büyük. "Üçüncü sağlayıcıda tutarlı"
   iddiası yapılabilir, "genelleme ölçüldü" iddiası temkinli.

## Transformer ayar turu (Colab L4) — 2026-11-27

Plan `docs/plans/2026-11-20-transformer-ayar-turu.md` · betik `scripts/ayar_turu.py` (iş başına CSV `outputs/sonuclar/ayar/`, Colab
Drive'da) → birleşik `outputs/sonuclar/ayar_turu.csv` (231 koşu, hepsi NVIDIA L4, torch 2.14.1+cu130) · defter
`notebooks/colab_ayar.ipynb`. **Seçim yalnız doğrulama ADE'siyle** (katın doğrulama maçı, son 3 s); benimseme eşiği varsayılandan
ortalama ≥0,05 m iyi **ve** ≥5/7 katta iyi (koşulardan önce sabitlendi). Test ADE yalnız raporlanır. T4'e düşen 3 B işi kıyastan
çıkarıldı (Drive `outputs/t4_atilan/`), L4'te yeniden koşuldu.

**Aşama 1–2 (kurulum A, tohum 0, 7 kat):**

| Aday | Doğrulama ADE | Fark (ref) | İyi kat | Geçer | Test ADE |
|---|---|---|---|---|---|
| a0 varsayılan (lr 3e-4, d 128, 4 blok, dropout 0,1, wd 1e-4) | 5,553 | — | — | | 5,667 |
| a1 dropout 0,2 | 5,596 | +0,042 | 0/7 | | 5,660 |
| a2 dropout 0,3 | 5,710 | +0,157 | 0/7 | | 5,819 |
| **a3 lr 1e-4** | **5,496** | **−0,057** | **6/7** | ✓ | 5,644 |
| a4 lr 6e-4 | 5,614 | +0,061 | 1/7 | | 5,697 |
| a5 wd 1e-2 | 5,552 | −0,001 | 5/7 | | 5,642 |
| a6 d 96 | 5,527 | −0,027 | 6/7 | | 5,639 |
| a7 d 192 | 5,577 | +0,024 | 2/7 | | 5,681 |
| a8 2 blok | 5,501 | −0,052 | 6/7 | ✓ | 5,636 |
| a9 batch 128 fp32 | 5,540 | −0,013 | 6/7 | | 5,688 |
| b1 lr 1e-4 + 2 blok (aşama 2) | 5,501 | −0,052 | 6/7 | ✓ | 5,614 |

Kazanan **a3 (lr 1e-4)**: geçenler arasında doğrulaması en iyi. b1 testte en iyisi (5,614) ama seçim doğrulamayla.

**Aşama 3 + B denetimi (3 tohum × 7 kat):**

| Kurulum | Ayar | Test ADE (tohum ort. ± std) | Test FDE | Doğrulama ADE | En iyi epoch |
|---|---|---|---|---|---|
| A | a3 lr 1e-4 | **5,63 ± 0,01** | 5,72 ± 0,02 | 5,50 ± 0,01 | 11–34 |
| B | a3 lr 1e-4 | 1,08 ± 0,00 | 2,47 ± 0,01 | 1,08 ± 0,00 | 53–59 / 60 |
| B | **varsayılan lr 3e-4** | **0,98 ± 0,00** | 2,20 ± 0,01 | 0,98 ± 0,01 | 21–54 |

**B denetimi (plandan sapma, kullanıcı onaylı):** plan kazananı A'da seçip B'ye de uyguluyordu. Aşama 3'te B'nin ilk koşudan
(0,99) kötü çıktığı **test sonuçlarına bakılarak fark edildi**; karar yine yalnız doğrulamayla verildi: varsayılan B tohum 0 ×
7 kat → varsayılan − a3 = **−0,089 m, 7/7 katta iyi** → B için varsayılan, ardından tohum 1–2. a3 ile B'de en iyi epoch 60'a
dayanıyor (eğitim sonunda hâlâ iniyor) → lr 1e-4 B için 60 epoch'ta yetersiz yakınsıyor.

**Transfer C varyantları (A, tohum 0, 7 kat; C-ref = lr 1e-4, ≤30 epoch):**

| Varyant | n = 1 / 3 / 5 test ADE | C-ref'e fark (test) | Doğrulamada (21 çift) |
|---|---|---|---|
| C-ref | 5,758 / 5,575 / 5,535 | — | — |
| C-lr3e-5 | 5,713 / 5,542 / 5,491 | −0,045 / −0,033 / −0,044 (6/7 her biri) | eşik altı |
| C-dondur | 5,715 / 5,575 / 5,524 | −0,043 / −0,001 / −0,011 | eşik altı |

Bölüm 2 kazananı yok → **C-ref korunur**. C-lr3e-5 her veri miktarında tutarlı biçimde biraz daha iyi ama eşiğin altında;
eşik sonradan oynatılmadı.

**Transfer tohum tekrarı (n = 1 maç, 7 kat):** C-ref − A-ref (test, eşleştirilmiş) tohum 0 / 1 / 2: **−0,29 ± 0,10 /
−0,38 ± 0,04 / −0,43 ± 0,08 m, her tohumda 7/7 katta C iyi**. A-ref 6,05 / 6,13 / 6,17 · C-ref 5,76 / 5,74 / 5,74
(ilk koşu, yerel: A 6,10, C 5,76, fark −0,34).

**Bulgular:**
1. **Ayar kazancı küçük ama gerçek:** A test 5,68 → 5,63 m (doğrulamada −0,057); tohumlar arası std 0,01 m, yani tohum
   gürültüsünün çok üstünde. Mimari/düzenlileştirme adaylarının hiçbiri eşiği geçmedi → varsayılan mimari yeterince iyi ayarlı.
2. **Ayar kuruluma özgü:** A'da en iyi lr B'de 0,09 m kötüleştiriyor. Bundan sonra B için ayrı seçim (doğrulamayla) yapılmalı.
3. **AS2 tohumdan bağımsız:** 1 maçlık ince ayarın faydası 3 tohumda 0,29–0,43 m, 21/21 eşleştirilmiş katta. Tek tohum sınırlılığı
   kapandı.
4. **Ön eğitimli modelde lr azaltmak / dondurmak anlamlı kazanç vermiyor** (≤0,045 m); C'de en iyi epoch'un 0–1 olması
   daha düşük lr ile ortadan kalkmadığı için aşırı büyük adımdan çok hızlı uyarlama olarak yorumlanabilir (yorum).
5. Sınırlılık: aynı-GPU kuralı için yalnız L4 koşuları kendi aralarında kıyaslandı; LSTM ve ilk Transformer satırları yerel
   GPU'da (farklı torch/CUDA) — ortam farkının büyüklüğü ölçülmedi.

## CVAE c1: β / KL eşiği seçimi (Colab L4) — 2026-11-29

Plan `docs/plans/2026-11-27-cvae.md` (iki onaylı sapmayla: epoch seçimi minSADE₅; çöken aday seçilmez) · `ayar_turu.py --asama c1`
· iş CSV'leri Drive `outputs/sonuclar/ayar/tr_cv_*` (28/28, hepsi NVIDIA L4, torch 2.14.1+cu130). Kurulum A, tohum 0, 7 kat, z 32,
K 20. İş başına ~1,5–3,1 saat (ort. ~2,1 sa); 28 iş paralel 3 ile ~20 saat. Değerler 7 kat ortalaması; doğrulama sütunları K=20.

| Aday (β, KL eşiği) | KL (nat) | Doğr. minSADE₂₀ | Doğr. ortADE | Test minSADE₂₀ | Test ortADE | Test ADE (örnek başına) | Test APD | Karar |
|---|---|---|---|---|---|---|---|---|
| b0.5_e0 (0,5; 0) | 0,04 | 5,33 | 5,49 | 5,45 | 5,63 | 5,64 | 0,59 | çökmüş |
| b1_e0 (1; 0) | 0,02 | 5,32 | 5,48 | 5,47 | 5,63 | 5,65 | 0,59 | çökmüş |
| b0.5_e2 (0,5; 2) | 1,74 | 5,12 | 5,55 | 5,20 | 5,63 | 5,94 | 2,51 | koşul ✗ |
| **b1_e2 (1; 2)** | 1,68 | **5,07** | **5,51** | **5,16** | 5,61 | 5,94 | 2,46 | **kazanan** |

Referans Transformer a3 (A, tohum 0): doğrulama ADE 5,50 → koşul sınırı 5,55; test ADE 5,64. `cvae_kazanani` çıktısı
`('cv_b1_e2', …, True)` → c3 (A tohum 1–2 + B tohum 0–2, 35 iş) bu adayla.

**Bulgular:**
1. **KL tabanı şart:** eşiksiz iki adayda sonsal 7/7 katta çöktü (KL ≤ 0,06 nat, APD ~0,6 m) → fiilen deterministik; ortADE ve
   minSADE₂₀ Transformer'a çok yakın. Eşik 2 nat ile KL ~1,7 nat, APD ~2,5 m.
2. **Çeşitlilik minSADE₂₀'yi düşürüyor, ortalamayı bozmuyor:** b1_e2 test minSADE₂₀ 5,16 m (Transformer ADE 5,64'ün 0,48 m altında);
   örnek ortalaması (ortADE) 5,61 ≈ Transformer → plan hipoteziyle uyumlu. Tek tek örneklerin ADE'si 5,94 (ortalamadan +0,3 m):
   örnekler dağınık; bunların *gerçekçi* olup olmadığı 9. hafta gerçekçilik ölçütlerinin işi.
3. **Koşul sınırda:** b0.5_e2, b1_e2'den 0,05 m daha iyi minSADE₂₀'ye yakın ama doğrulama ortADE'si 5,552 ile sınırı (5,546)
   0,006 m aşıyor; kural sonuçlardan önce sabitlendi, oynatılmadı. İki eşikli aday arasındaki fark tohum gürültüsü düzeyinde
   olabilir (tohum tekrarı yalnız kazanan için).
4. KL β'dan çok eşikle belirleniyor (β 0,5 → 1 KL'yi ~0,05 nat değiştiriyor): eşik serbest bit gibi çalışıyor.

## CVAE c3: kazanan (β 1, KL eşiği 2 nat) 3 tohum, A + B (Colab L4) — 2026-12-01

`ayar_turu.py --asama c3` · 35/35 iş (A tohum 1–2, B tohum 0–2; A tohum 0 c1'den), hepsi NVIDIA L4. İş başına ~1,9–4,3 saat
(ort. ~3 sa, paralel 3); bir oturum kopması (2026-11-30) → yarım kalan işler baştan koştu. Değerler tohum başına 7 kat
ortalaması → tohumlar üzerinden ortalama ± std; K = 20.

| Kurulum | Doğr. minSADE₂₀ | Doğr. ortADE | Test minSADE₂₀ | Test ortADE | Test ADE (örnek başına) | APD | KL (nat) | Transformer test ADE |
|---|---|---|---|---|---|---|---|---|
| A | 5,07 ± 0,02 | 5,52 ± 0,01 | **5,15 ± 0,04** | 5,62 ± 0,00 | 5,93 ± 0,01 | 2,39 ± 0,06 | 1,70 ± 0,05 | 5,63 ± 0,01 (a3) |
| B | 0,98 ± 0,02 | 1,01 ± 0,02 | 0,98 ± 0,02 | 1,01 ± 0,02 | 1,01 ± 0,02 | 0,09 ± 0,01 | 1,43 ± 0,21 | 0,98 ± 0,00 (a0) |

**Bulgular:**
1. **A'da c1 bulgusu 3 tohumda tutuyor:** minSADE₂₀ Transformer ADE'sinin 0,48 m altında, örnek ortalaması (ortADE) Transformer'la
   aynı (5,62 / 5,63), tek tek örnekler +0,3 m dağınık. Tohum oynaklığı küçük (minSADE std 0,04 m).
2. **B'de CVAE fiilen deterministik:** KL çökmüş değil (1,1–1,6 nat) ama APD 0,09 m; minSADE₂₀ = ortADE ≈ Transformer, ortADE
   Transformer'dan +0,03 m kötü (tohum std'si 0,02). Yorum: 2 s savunma geçmişi sonraki 3 s'yi büyük ölçüde belirliyor; çok
   kiplilik A'nın (saf hayalet) sorunu. Üretken modelin katkısı A'da aranmalı.
3. Süre: CVAE işi Transformer'ın ~3 katı (K=20 doğrulama/test örneklemesi); difüzyonun L4 bütçesinde hesaba katılmalı.

## Gerçekçilik ölçütleri (AS1, yerel GPU) — 2026-12-01

Plan `docs/plans/2026-11-30-gercekcilik-olcutleri.md` · `scripts/gercekcilik.py` → `outputs/sonuclar/gercekcilik.csv` · ölçütler
`ghostdef.gercekcilik`. L4'te eğitilen modeller (Transformer A a3 / B a0, LSTM, CVAE b1_e2; 3 tohum) hepsi yerel RTX 5070'te
değerlendirildi; katın IDSSE test maçı, son 3 s, 10 Hz. CVAE her örnek ayrı yörünge (K=20). Fiziksel eşikler IDSSE gerçek
savunmacılarının %99,9 yüzdeliği: hız 8,21 m/s, ivme 9,49 m/s². "(yerel)" satırları eski yerel modellerle geliştirme koşusu.

| A (hayalet) | ADE | Ort. hız (m/s) | Ort. ivme (m/s²) | İvme eşiği aşan % | Genişlik (m) | Derinlik (m) | hız / ivme / mesafe W1 |
|---|---|---|---|---|---|---|---|
| Gerçek | – | 2,53 | 1,89 | 0,07 | 37,6 | 32,4 | – |
| Topa göre rol ort. | 9,85 | 3,96 | 78,4 | 11,5 | 32,6 | 28,1 | 5,76 / 79,2 / 4,83 |
| LSTM | 5,80 | 2,59 | 6,0 | 8,6 | 34,4 | 28,9 | 0,33 / 4,4 / 0,57 |
| Transformer | 5,63 | 3,93 | 59,0 | 97,3 | 35,3 | 29,1 | 1,40 / 57,1 / 4,05 |
| CVAE (örnekler) | 5,93 | 4,43 | 68,2 | 98,0 | 35,5 | 29,5 | 1,90 / 66,4 / 5,49 |
| CVAE (örnek ort.) | 5,62 | 4,01 | 60,0 | 97,4 | 35,3 | 29,2 | 1,48 / 58,1 / 4,29 |

B'de bütün sinir ağları gerçeğe yakın (genişlik/derinlik W1 ≤ 0,16 m); Transformer/CVAE ivme eşiği aşımı %28–31 (LSTM %1,9).
Çarpışma (< 1 m) her yerde ≤ %0,02, saha dışı ≤ %0,12 (sabit hız %0,63) → bu iki ölçüt ayırt edici değil.

**AS1 kuralı (önceden sabit; CVAE örnekleri − Transformer, W1, 21 çift, ≥15/21):** A: hız / ivme / mesafe **Transformer daha
gerçekçi** (CVAE 2/21), genişlik / derinlik **fark yok** (13/21). B: ivme CVAE (18/21), hız ve mesafe Transformer (1/21),
şekil fark yok.

**Bulgular:**
1. **Transformer ve CVAE kareden kareye titriyor:** A'da ortalama ivme gerçeğin ~30 katı, karelerin %97–98'i fiziksel eşiğin
   üstünde; titreme hızı ve kat edilen mesafeyi de şişiriyor (3,9–4,4 m/s, gerçek 2,5). LSTM (özyinelemeli çözücü) pürüzsüz:
   ADE'de daha kötü, kinematikte çok daha gerçekçi. Kural sonucundaki "Transformer daha gerçekçi" CVAE örneklerinin titremeyi
   biraz artırmasından geliyor (her örnek ayrı gürültü); çok kiplilikle ilgili bir kanıt değil.
2. **Ortalamaya çökme takım şeklinde görülüyor ve CVAE örnekleri bunu düzeltmiyor:** A'da bütün modeller savunmayı daraltıyor
   ve kısaltıyor (Transformer −2,3 m genişlik, −3,3 m derinlik); CVAE örnekleri 35,5 / 29,5 ile Transformer'dan ayırt edilemiyor.
   APD 2,4 m olan dağınıklık takım şeklini gerçeğe yaklaştırmıyor.
3. **AS1 bu ölçütlerle CVAE için desteklenmedi** (çeşitlilik minSADE₂₀'yi 0,48 m düşürüyor ama gerçekçiliği artırmıyor).
   Difüzyon aynı ölçütlerle sınanacak; çözücünün titremesi (kare başına bağımsız konum çıktısı) difüzyon tasarımında ele
   alınmalı, yoksa kinematik ölçütler yine titremeyi ölçer.

### Metrica'da doğrulama (sıfır atış) — 2026-12-01

Plan `docs/plans/2026-12-01-gercekcilik-metrica.md` · `scripts/gercekcilik.py --veri metrica` → `outputs/sonuclar/gercekcilik_metrica.csv`.
Aynı L4 kat modelleri (7 kat × 3 tohum) Metrica'nın 3 maçında, kendi şablonlarıyla; kat değeri = 3 maç ortalaması → 21 çift.
Eşikler IDSSE'de sabit; Metrica gerçek verisi daha sakin (ort. ivme 1,42 m/s², eşik aşımı %0,25).

| A (hayalet) | ADE | Ort. ivme (m/s²) | İvme eşiği aşan % | Genişlik (m) | Derinlik (m) | genişlik / derinlik W1 |
|---|---|---|---|---|---|---|
| Gerçek | – | 1,42 | 0,25 | 37,0 | 30,5 | – |
| LSTM | 5,48 | 5,8 | 8,5 | 34,4 | 28,4 | 2,63 / 2,66 |
| Transformer | 5,33 | 58,3 | 97,3 | 35,7 | 28,8 | 1,41 / 2,18 |
| CVAE (örnekler) | 5,70 | 67,3 | 98,0 | 35,9 | 28,9 | 1,17 / 2,02 |
| CVAE (örnek ort.) | 5,36 | 58,9 | 97,4 | 35,7 | 28,6 | 1,33 / 2,61 |

AS1 kuralı A: hız / ivme / mesafe **Transformer** (CVAE 2/21), genişlik / derinlik **CVAE daha gerçekçi (16/21)**. B: ivme CVAE
(19/21), hız ve mesafe Transformer (4/21, 1/21), şekil fark yok (11/21) — IDSSE ile aynı.

**Önceden sabit doğrulama ölçütü (A):**
1. Titreme — **tuttu:** ivme eşiği aşımı Transformer %97,3, CVAE %98,0, LSTM %8,5 (≥5× ve >%50).
2. Büzülme — **tuttu:** bütün modellerde genişlik (34,4–35,9) ve derinlik (28,4–28,9) gerçekten (37,0 / 30,5) küçük.
3. AS1 hiçbir ölçütte CVAE lehine dönmüyor — **tutmadı:** genişlik ve derinlikte CVAE 16/21.

**Yorum:** Kinematik bulgular (titreme, Transformer'ın kinematikte daha gerçekçi çıkması) iki veri setinde aynı. Takım şeklinde
yön de aynı: IDSSE'de de CVAE örneklerinin genişlik/derinlik W1'i Transformer'dan küçüktü (2,22 / 3,15 vs 2,42 / 3,42) ama
13/21 ile eşik altında kaldı; Metrica'da 16/21 ile eşiği geçti. Ortalama genişlik/derinlik neredeyse aynı (+0,2 / +0,1 m) olduğuna
göre kazanç ortalamadan değil dağılımın yayılımından geliyor: örnek ortalaması (CVAE örnek ort.) bu avantajı kaybediyor
(derinlik W1 2,61). Yani IDSSE bölümündeki 2. bulgu düzeltilmeli: CVAE örnekleri büzülmeyi düzeltmiyor, ama takım şekli
dağılımını zayıf biçimde gerçeğe yaklaştırıyor (bir veri setinde eşik üstü). AS1 için zayıf, kısmi destek; kinematik aleyhte
sonuç titremeden geliyor.

**Metrica eşikleriyle (2026-12-01):** Metrica gerçek savunmacılarının %99,9'u hız 8,15 m/s, ivme 25,54 m/s² (ivme kuyruğu izleme
sıçramalarıyla kalın; medyan 1,2, %99 5,3 m/s²). Bu eşiklerle A'da ivme aşımı Transformer %82,6, CVAE %86,8, LSTM %4,6, gerçek
%0,08 → titreme bulgusu eşik seçiminden bağımsız (ölçüt 1 yine tutuyor: ≥5× LSTM, >%50). B'de Transformer %4,6, CVAE %3,2, LSTM
%0,1. Diğer ölçütler ve AS1 kuralı değişmedi (koşu sıfırdan tekrarlandı, sayılar aynı).

**B kurulumu (IDSSE + Metrica, aynı desen):** şekil sorunu yok (genişlik/derinlik W1 ≤ 0,16 m; çökme A'ya özgü). Titreme var ama
A'dan çok az (Transformer ivme 8,9 m/s², aşım %31) — B çıkışı "sabit hız tabanı + kayma" olduğundan; çıkış biçiminin titremenin
kaynağı olduğuna kanıt (plan `2026-12-01-titreme-cikis-bicimi.md`). Sabit hız ivmesiz ama takımı açıyor (genişlik 38,2 / 37,6 m),
saha dışı %0,63. LSTM biraz fazla pürüzsüz (ivme 1,63 / 1,89). CVAE fiilen deterministik (APD 0,09): ivmede 18–19/21 önde
(örnek ortalamasında da → çözücü farkı, çeşitlilik değil), hız/mesafede Transformer önde (CVAE az hareket ediyor). B AS1'i
sınamaya uygun değil; AS1 yalnız A'da.

## Titremeye karşı çıkış biçimi (A, a3, tohum 0; eğitim L4, ölçüm yerel) — 2026-12-02
Plan `docs/plans/2026-12-01-titreme-cikis-bicimi.md`. Karar doğrulama maçında (`gercekcilik.py --bolum dogrulama
--bicim-modelleri --sg`), kural önceden sabit: ADE ≤ `konum` + 0,05 m **ve** ivme eşiği (9,49 m/s²) aşımı < %10.

| Model (doğrulama, 7 kat) | ADE | hız W1 | ivme ort | ivme W1 | mesafe W1 | genişlik W1 | derinlik W1 | ivme aşımı % |
|---|---|---|---|---|---|---|---|---|
| Gerçek | — | 0 | 1,89 | 0 | 0 | 0 | 0 | 0,07 |
| LSTM | 5,68 | 0,36 | 6,27 | 4,67 | 0,71 | 3,30 | 3,92 | 8,97 |
| Transformer `konum` | 5,50 | 1,20 | 54,73 | 52,88 | 3,48 | 2,43 | 3,36 | 96,90 |
| `konum` + SG (9 kare, 2. derece) | 5,49 | 0,45 | 7,94 | 6,10 | 1,32 | 2,43 | 3,36 | 31,80 |
| `adim` | 5,68 | 0,38 | 15,83 | 13,99 | 1,27 | 2,43 | 3,12 | 71,83 |
| **`puruzsuz` (10 B-spline)** | **5,50** | **0,26** | 4,25 | **2,41** | 0,83 | 2,49 | 3,61 | **8,92** |

(Eğitim betiğinin doğrulama ADE'si, tüm pencereler: `konum` 5,496, `adim` 5,681, `puruzsuz` 5,497.)

**Karar: `puruzsuz` kazanır** (ADE +0,00 m, aşım %8,9 < %10); `adim` iki koşulu da geçemiyor (ADE +0,18 m, aşım %72 —
kümülatif adım hatası biriktiriyor, FDE de kötü). Test maçı (rapor): `puruzsuz` ADE 5,60 (`konum` t0 5,64), ivme W1 2,40, aşım
%8,9 — doğrulamayla aynı. `puruzsuz`, LSTM'den hem doğru (−0,18 m) hem kinematikte daha gerçekçi (hız/ivme W1); yalnız mesafe
W1'de LSTM biraz önde. Sonradan SG eğitimsiz alt sınır olarak yetmiyor (%32–36 aşım); `puruzsuz` + SG %5.
**Çözülmeyen:** takım büzülmesi (genişlik/derinlik W1 2,5/3,6 m) çıkış biçimiyle değişmiyor → ortalamaya çökmeden geliyor;
difüzyonun asıl sınavı bu. Difüzyon çözücüsü `puruzsuz` izdüşümüyle (B-spline tabanında) kurulacak.

## Transfer L4, 3 tohum, ön eğitim dahil (AS2, güncel tablo) — 2026-12-03

Plan `docs/plans/2026-12-01-transfer-l4-3-tohum.md` · `ayar_turu.py --asama o` → `t4` (126 iş, paralel 3) · özet
`ayar_turu.py --ozet` · grafik `scripts/transfer_grafik.py` (artık L4 satırlarından, 3 tohum ± bant). Tüm eğitimler Colab L4;
ön eğitim tohum başına L4'te (`ayar/onegitim/t{t}`), C tohum t'nin ince ayarı ön eğitim t'den (etiket `C-og`). Test ADE, kurulum A,
tohum başına 7 kat ortalaması → 3 tohumun ortalaması ± std; fark = aynı (kat, tohum) 21 çifti. Yerel ilk koşu (yukarıda) tarihçe.

| Koşul | IDSSE eğitim maçı | Test ADE | − A-ref | İyi çift | Karar (plan kuralı) |
|---|---|---|---|---|---|
| B · yalnız PFF | 0 | 5,93 ± 0,06 | | | rapor |
| A-ref · yalnız IDSSE | 1 / 3 / 5 | 6,12 ± 0,05 / 5,83 ± 0,04 / 5,73 ± 0,01 | | | |
| C-og · ön eğitim + ince ayar | 1 | **5,73 ± 0,01** | −0,39 ± 0,11 | 21/21 | transfer faydalı |
| C-og | 3 | **5,57 ± 0,01** | −0,26 ± 0,11 | 21/21 | transfer faydalı |
| C-og | 5 | **5,52 ± 0,02** | −0,22 ± 0,09 | 21/21 | transfer faydalı |
| D · PFF + IDSSE birlikte | 5 | **5,49 ± 0,01** | −0,24 ± 0,08 | 21/21 | transfer faydalı |

D − C-og (5 maç): −0,025 ± 0,064 m, 14/21 → **anlamlı fark yok** (eşik ≥0,05 m ve ≥15/21; sonradan hesaplandı, rapor).
PFF doğrulama ADE'si ön eğitim tohum 0/1/2: 5,10 / 5,15 / 5,15. Süre (L4): ön eğitim ~2,2–3 sa, D iş başına ~1,7 sa,
C-og 3–24 dk, A-ref 5 maç ~27–55 dk.

**Bulgular:**
1. **AS2 3 tohumla, ön eğitim dahil doğrulandı:** her veri miktarında 21/21 çiftte C iyi; fayda az veride büyük
   (−0,39 → −0,26 → −0,22 m). Yerel tek tohumla aynı biçim (−0,34 / −0,26 / −0,16); 5 maçta fark biraz büyüdü.
2. **Transfer varyansı da düşürüyor:** tohumlar arası std A-ref 1 maç 0,05 → C-og 0,01. Az temiz veride sıfırdan eğitim
   tohuma duyarlı, ön eğitimli başlangıç değil.
3. **D artık C'den ayrışmıyor** (yerelde −0,07, 7/7 idi): 3 tohumla −0,03, 14/21. C (ucuz, bir kez ön eğitim) önerilen
   yol; D ~7× pahalı ve eşdeğer.
4. B (5,93) A-ref 1 maçtan iyi, 3 maçtan kötü → alan farkı ≈ 1–2 temiz maç (yerel bulguyla aynı).
5. Pratik okuma: 1 maç ince ayar (5,73) ≈ 5 maç sıfırdan (5,73); 3 maç ince ayar (5,57) 5 maç sıfırdan iyi.

## AS3 sağlamlık: yayın kamerası maskesi + konum gürültüsü (yerel ölçüm, L4 modelleri) — 2026-12-05

Plan `docs/plans/2026-12-05-as3-saglamlik.md`; `ghostdef.saglamlik`, `scripts/saglamlik.py` → `outputs/sonuclar/saglamlik.csv`
(3447 satır), `saglamlik.png`. Yalnız giriş bozulur (hücum; B'de savunma geçmişi), hedef ve top temiz. Temiz koşul aynı koşuda
yeniden ölçüldü (Transformer A t0 J03WMX 5,532 = L4 CSV'si). Kamera: 360 poligonları (189 838, topu içeren), topa göre göreli,
topla taşınır; IDSSE kamera tarafı bilinmediği için pencere başına %50 180° döndürme (plandaki "döndürme bayrağı" bu yüzden
gereksiz kaldı). Hücumcuların %47,5'i kadrajda. OU σ = 2,5/1,177 ≈ 2,1 m (VISIBLE medyan 2,5 m), kadraj dışı tahmin σ ≈ 3,65 m
(4,3 m medyan), τ 1 s. Gürültü oyuncu kimliğine göre kanonik sırada üretilir → farklı şablonlu modeller birebir aynı girdiyi görür.

**A (hayalet), Δ = bozuk − temiz (m; 3 tohum × 7 kat ort.):**

| Model | temiz | G1 | G2 | G1+kayma | K_tahmin | KG | K_gizle |
|---|---|---|---|---|---|---|---|
| Transformer a3 | 5,63 | +0,04 | +0,16 | +0,12 | +0,07 | +0,09 | +5,10 |
| LSTM | 5,80 | +0,04 | +0,16 | +0,13 | +0,06 | +0,08 | +6,28 |
| CVAE (ortADE) | 5,62 | +0,04 | +0,17 | +0,11 | +0,07 | +0,09 | +5,21 |
| Pürüzsüz (t0) | 5,60 | +0,05 | +0,21 | +0,14 | +0,09 | +0,11 | +4,83 |
| B yalnız PFF | 5,93 | +0,04 | +0,16 | +0,13 | +0,07 | +0,09 | +4,41 |
| C-og 5 | 5,52 | +0,06 | +0,22 | +0,14 | +0,09 | +0,12 | +4,33 |
| D 5 | 5,49 | +0,06 | +0,21 | +0,14 | +0,09 | +0,11 | +5,37 |
| A-ref 5 | 5,73 | +0,04 | +0,15 | +0,11 | +0,06 | +0,08 | +4,47 |

1. **Gerçekçi yayın senaryosunda (KG) A sağlam:** +0,08–0,12 m (≈%2), sıralama korunur. Etki gürültüyle dışbükey (2,5 m
   medyana kadar ≤0,06 m).
2. **Kadraj dışını "yok" saymak (K_gizle) çökertir** (ADE ≈ 2×): modeller eğitimde eksik hücumcu görmedi. Tahminle doldurmak
   (K_tahmin) bunu tamamen giderir → yayın girişinde eksik oyuncular doldurulmalı (PFF'nin yaptığı gibi).
3. **AS3 transfer hipotezi desteklenmedi:** KG'de ΔA-ref − ΔC-og = −0,043 m, 0/21 (C-og her çiftte biraz daha çok bozuluyor,
   eşik altı) → "anlamlı fark yok"; PFF ön eğitimi doğruluk kazandırıyor, sağlamlık kazandırmıyor. Transformer–LSTM, CVAE–
   Transformer de anlamlı fark yok. Temizde en iyi üç model (C-og, D, pürüzsüz) biraz daha duyarlı (yorum, test edilmedi).

**B (2 s savunma geçmişi verili): gürültüde çöker.** Transformer B temiz 0,98 → G0,25 (medyan 0,6 m) 3,49, G0,5 6,70 (A'dan
kötü), G1 13,24, KG 18,61; öğrenilmiş modeller sabit hızla aynı eğride (medyan gürültünün metresi başına ≈5 m). τ 0,2 s'de
24,6, τ 5 s'de 6,7 → hız hatası uzatmada büyüyor. **Ek koşul (onaylı, aynı gün): Savitzky–Golay (11 kare, 2. derece; B'de
yalnız geçmiş)** düşüşü yalnız ≈%20 azaltıyor (KG 17,6 → 13,8; G0,5 5,7 → 4,4); temiz veride SG +0,09 m. → Çöküş OU'nun
yüksek frekans yapaylığı değil: konum hatası son kareden uzatmaya doğrudan taşınıyor. **Sonuç:** B'nin üstünlüğü ~1 m altı
geçmiş doğruluğuna bağlı (G0,25 hâlâ A'dan iyi, G0,5 değil); yayın kalitesinde izleme için hayalet (A) kurulumu doğru seçim.
K_gizle'de B 52 m (modeller "geçmişi görülmemiş savunmacı" görmedi) anlamsız, raporlanmaz.

**Sınırlılıklar:** OU zaman yapısı 360'tan ölçülemedi (τ duyarlılığı raporlandı); kamera tarafı rastgele; top bozulmadı;
difüzyon d3 bitince aynı betiğe eklenecek.

## Difüzyon d3 + ana deney sonuçları (AS1 hükmü, Metrica, AS3, maç/takım dökümü) — 2026-12-10

Plan `docs/plans/2026-12-07-ana-deney-sonuclari.md`. Difüzyon `d3_v` (v tahmini, DDIM S = 5, K = 20; A lr varsayılan, B lr 3e-4),
3 tohum × 7 kat, eğitim L4, tüm ölçüm yerel. Ana tablo `outputs/sonuclar/ana_tablo.md/.csv`, şekiller `ana_zincir.png`,
`ana_gercekcilik.png`, `ana_mac.png`, `saglamlik.png` (`scripts/ana_sonuclar.py`, yeni ölçüm yok). Mini harita
`outputs/mini_harita/J03WOH_seg101_hayalet_difuzyon.gif` (`hayalet_harita.py J03WOH --model ayar/d3_v/t0/A --difuzyon`).

**Doğruluk (ADE; üretkende ortADE / minSADE₂₀, m, 3 tohum):**

| | Transformer | CVAE | Difüzyon | Transfer D |
|---|---|---|---|---|
| IDSSE A | 5,63 | 5,62 / 5,15 | **5,59 / 5,05** | 5,49 |
| IDSSE B | 0,98 | 1,01 / 0,98 | **0,96 / 0,92** | — |
| Metrica A | **5,33** | 5,36 / — | 5,38 / 4,90 | 5,15 |
| Metrica B | **0,87** | 0,87 / — | 0,89 / 0,86 | — |

Metrica eşli (63 çift): difüzyon A Transformer'dan 0,050 m geride (14/63 önde), LSTM'den 0,10 önde (46/63), transfer C/D'den
0,19–0,23 geride (1/63); B'de Transformer'dan 0,023 geride (eşik altı). → Difüzyonun doğruluk avantajı IDSSE'ye özgü ve küçük;
sıfır atışta en iyi yol hâlâ PFF ön eğitimi.

**AS1 hükmü: destekleniyor** (önceden sabit kural: A, genişlik **ve** derinlik W1'inde hem Transformer hem CVAE'den ≥15/21).
IDSSE A: genişlik W1 difüzyon 1,29 m (Transformer 2,42, CVAE 2,22, pürüzsüz 2,32), derinlik 1,77 (3,42 / 3,15 / 3,48); çiftler
Transformer'a karşı 20/21 ve 21/21, CVAE'ye karşı 20/21 ve 20/21, pürüzsüze karşı 7/7 ve 7/7. Takım büzülmesi örneklerde
düzeldi (ortalama genişlik 36,6 m, derinlik 30,8 m; gerçeğe yakın); örnek ortalaması yine büzülür (genişlik W1 2,46) →
gerçekçilik örnekte, ortalamada değil. Titreme: ivme aşımı %12 (Transformer %97, pürüzsüz %9; hız/ivme W1'inde pürüzsüz 6/7
önde). Metrica'da aynı yön (genişlik 20/21 ve 19/21, derinlik 21/21 ve 20/21; ortalama genişlik 37,02 = gerçek).
B: hız/ivme/mesafede difüzyon çoğunlukla daha gerçekçi, genişlik/derinlikte fark yok ya da Transformer/CVAE biraz önde.

**AS3 (alt küme; A: temiz, G0.5, G1, G2, K_tahmin, KG; B: temiz, G1, KG):** A'da difüzyon biraz daha duyarlı — KG Δ +0,14
(Transformer/CVAE ~+0,09; fark −0,058/−0,057 m, 0/21 → Transformer ve CVAE "daha sağlam"), G1 ve K_tahmin'de anlamlı fark yok.
B'de difüzyon Transformer'dan çok daha sağlam (KG +1,94 m, G1 +1,29 m, 21/21) ama yine çöker (G1 11,9 m, KG 16,6 m) → yayın
girişinde A kararı değişmez.

**Maç ve takım dökümü (A):** maçlar arası fark (5,1–6,3 m; J03WQQ en zor, J03WOH en kolay) modeller arası farktan çok büyük;
sıralama maçtan maça değişiyor (`ana_mac.csv`). 5 Düsseldorf maçında "Düsseldorf savunurken / rakip savunurken" (3997 / 5473
pencere, `seg_hucum_takim`): hiçbir modelde anlamlı fark yok (Transformer/CVAE/difüzyon Düsseldorf'ta 0,08–0,12 m iyi ama yön
15 çiftin yalnız 6–9'unda); tek takım olduğu için takıma özel genelleme yapılmaz (`ana_takim.csv`, `scripts/ana_mac_takim.py`;
"hepsi" satırları saglamlik temiziyle birebir).

**Sınırlılıklar:** B derinlik W1'inde IDSSE'de difüzyon Transformer'dan +0,05 m (17/21), CVAE'den +0,04 m kötü; ortalama
derinlik −0,05 m (~32,4 m'nin %0,15'i), Metrica'da tekrarlanmıyor → pratik anlamı yok (muhtemelen örnek gürültüsü, ölçülmedi).
Metrica'da CVAE minSADE yok (L4 Metrica koşusunda CVAE yok). Pürüzsüz Transformer tek tohum (7 çift). AS3'te difüzyon koşul alt
kümesiyle; C2ST 15. haftada.

## Difüzyon pencere uçlarında hız sıçraması (3D sahne dışa aktarımı) — 2026-12-12

Difüzyon pencere çıktısının uç 1–3 karesinde kare arası hız 12–21 m/s'ye çıkıyor (J03WN1 seg46, r1_df_L4, tek pencere ilk/son
50 kare; iç kareler 6–12 m/s, gerçek oyuncu max ~8,6). Kaynak birleştirme ağırlığı değil, ham model çıktısı. Segment içinde
örtüşen pencerelerin Hann + ortak gürültü birleştirmesi bunu bastırıyor; segment kenarında bastıramıyor. Gerçekçilik ölçütlerinde
(ivme eşiği) pencere uçları ayrıca incelenmeli. 3D sahnede `sahne3d_aktar.py --kenar 5` ile 0,5 s kırpılıyor (yalnız gösterim).

## Tepki veren hücum, Kademe 1: E1–E5 (yerel 7 kat, tohum 0, K 20, DDIM S 5) — 2026-12-12

Betik `scripts/tepki_degerlendir.py` → `outputs/sonuclar/tepki_{kat,E1,E2,E3,E4_df,E4_tr,hukum}.csv`, `tepki_ozet.png`; E4 pencere
Δ'ları `outputs/tepki/E4_<kat>.npz`. Modeller: difüzyon `r1_df`, deterministik ortak Transformer `r1_tr_s16`, referans `r1_ref`
(aynı cihazda d3_v ayarı). Eşikler plandaki gibi, sonuçtan önce sabit. Hükümler 7 kat ortalamasıyla (kat sayıları yanda).

| Ölçüt | Değer | Eşik | Kat | Hüküm |
|---|---|---|---|---|
| E1 ortADE r1_df − r1_ref | −0,007 m | ≤ +0,05 | 5/7 | geçti |
| E1 genişlik W1 farkı | +0,349 m (1,49 / 1,14) | ≤ +0,25 | 2/7 | **kaldı** |
| E1 derinlik W1 farkı | +0,136 m | ≤ +0,25 | 3/7 | geçti |
| E2 (sav+hücum) − (yalnız hücum) hücum ortADE | +1,33 m (8,86 / 7,53) | ≥ 0,10 | 7/7 | geçti |
| E2 yalnız-hücum < hücum topa göre rol ort. | 7,53 < 12,10 | — | 7/7 | geçti |
| E3 ivme aşımı (üretilen hücum) | %20,09 (Transformer %7,3, gerçek %0,04) | ≤ %20 | 3/7 | **kaldı** (sınırda) |
| E3 çarpışma / gerçek | 1,02× | ≤ 1,5× | 7/7 | geçti |
| E3 saha dışı | %1,54 (Transformer %0,83, gerçek %0,14) | ≤ %0,5 | 0/7 | **kaldı** |
| AS1 karşılığı genişlik W1 df < Tr | 3,08 / 3,14 | ≥5/7 | 3/7 | kaldı |
| AS1 karşılığı derinlik W1 df < Tr | 1,46 / 2,49 | ≥5/7 | 6/7 | geçti → **kısmi** |
| E4 Δ_test medyanı (kontrol) | +0,31 m (+0,41) | ≤ −0,5; Δ<0 ≥5/7; test<kontrol ≥5/7 | 0/7; 5/7 | **kısmi** |

- **Kademe 1 hükmü: kaldı** (E1 genişlik W1, E3 ivme, E3 saha dışı). Plan gereği ortak model hayalet için kullanılmaz, d3_v kalır.
- E2: model savunmayı kullanıyor (savunma verilince hücum hatası 7/7 katta 1,0–1,7 m düşük). Sabit hız hücum 1,41 m, ama
  gerçek 2 s geçmişi görüyor (A'da model görmüyor) → kıyaslanamaz, yalnız bilgi. Transformer yalnız-hücum 7,58 / sav+hücum 8,85.
- E4: üretilen hücumcular açılan boşluğa yaklaşmıyor (Δ > 0 her katta); kaydırma kontrole göre uzaklaşmayı biraz az artırıyor.
  Transformer de aynı (+0,38 / +0,54, 0/7, 5/7). Kat başına 291–401 pencere; kaydırması sahadan çıkan 44–75/kat atıldı.
- E4 tanım netleştirmeleri (plan bırakmıştı, sonuçtan önce betikte sabitlendi): "top rakip yarısında" = tüm karelerde top
  x > 52,5; son hat = kaleci hariç son karede x'i en büyük 4 savunmacı; yön = savunmacı y − top y işareti, yani topun tersine (son kare, 0 ise +);
  kaydırma 8 m, tüm karelerde sabit; test ya da kontrol sahadan çıkarsa pencere iki koldan da atılır.
- Saha dışı ve ivme tek başına sonradan işlemeyle (sahaya kırpma, yumuşatma) düzeltilebilir görünüyor; bu sonradan bir tasarım
  değişikliği olur, hükmü değiştirmez. Difüzyon pencere uçlarındaki hız sıçraması (önceki not) ivme aşımına katkı veriyor olabilir.
- E5: `outputs/mini_harita/J03WOH_seg101_ortak.gif`, `J03WPY_seg77_ortak.gif`, `J03WQQ_seg71_ortak.gif` (difüzyon test ortADE ile
  en kolay/orta/en zor maç), boşluk örneği `J03WOH_bosluk_kaydirmasiz.gif` / `_kaydirmali.gif` (ilk uygun pencere).
- Süre: kat başına 11–17 dk, toplam ~95 dk (RTX 5070). Tek tohum; tohum duyarlılığı bakılmadı.

## Tepki veren hücum, Kademe 1b: sonradan iyileştirme (yerel 7 kat) — 2026-12-14

Plan `docs/plans/2026-12-12-kademe1b-iyilestirme.md`. Eşikler Kademe 1 ile aynı; seçim yalnız doğrulama maçlarında, test bir kez.
Kademe 1 hükmü (kaldı) olduğu gibi geçerli; bu sonuç "sonradan iyileştirme" olarak ayrı raporlanır.

- **Adım 1, eğitimsiz** (`saha_izdusum`: her DDIM adımında x0 yörüngesi sahaya kırpılıp B-spline'a geri izdüşülür; doğrulama, 7 kat ort.,
  `outputs/ayar_gunluk/tepki1b_dogrulama.log`): saha dışı %1,54 → %0,00, ADE değişmiyor. İvme S5/S10/S20 %19,9/%27,6/%34,8; savunma
  genişlik W1 1,64/1,27/1,19 (r1_ref 1,25) → daha çok adım genişliği düzeltip ivmeyi bozuyor (az adım yörüngeyi ortalayıp yumuşatıyor
  ve takımı büzüyor). Hiçbir aday kuralı (ivme ≤ %18) sağlamadı → test koşulmadı.
- **Adım 2, ince ayar** `r1b_df_l0.04` (r1_df'ten; yalnız savunma maskesi %30 → %50; ivme cezası = gerçek hücum p99,9'u 9,06 m/s²'yi aşan
  kısma menteşe, yalnız üretilen ajanlar; lr 1e-4, en az 10 / en çok 30 epoch, sabır 8). λ J03WMX doğrulamasıyla: 0,04 (ivme %15,9)
  > 0,4 (%17,0). 7 kat doğrulama izdüşüm S5: ivme %14,9, saha dışı 0, ortADE −0,077 → kural sağlandı.
- **Test** (`outputs/sonuclar/tepki1b_*`, `tepki1b_hukum.csv`, `tepki1b_ozet.png`; Transformer `r1_tr_s16` aynı izdüşümle):

| Ölçüt | Kademe 1 | Kademe 1b | Eşik | Kat (1b) | Hüküm (1b) |
|---|---|---|---|---|---|
| E1 ortADE farkı | −0,007 | −0,049 | ≤ +0,05 | 5/7 | geçti |
| E1 genişlik W1 farkı | +0,349 | +0,163 | ≤ +0,25 | 5/7 | geçti |
| E1 derinlik W1 farkı | +0,136 | **+0,434** | ≤ +0,25 | 3/7 | **kaldı** |
| E2 savunmayı kullanma | +1,33 | +1,37 | ≥ 0,10 | 7/7 | geçti |
| E3 ivme aşımı | %20,1 | %14,9 | ≤ %20 | 7/7 | geçti |
| E3 çarpışma / gerçek | 1,02× | 1,02× | ≤ 1,5× | 7/7 | geçti |
| E3 saha dışı | %1,54 | %0,00 | ≤ %0,5 | 7/7 | geçti |
| AS1 genişlik / derinlik (df < Tr) | 3/7 · 6/7 | 4/7 · 6/7 | ≥5/7 | — | kısmi |
| E4 Δ_test (kontrol) | +0,31 (+0,41) | +0,33 (+0,47) | ≤ −0,5 | 0/7 · 6/7 | kısmi |

- **Hüküm:** E2 + E3 geçti → ortak üretim hücumu tutarlı ve gerçekçi üretiyor; E1 derinlikten kaldı → ortak modelin yalnız-savunma
  hayaleti d3_v'nin yerine geçmez (d3_v kalır). Ödünleşim: maske payı genişliği düzeltti, derinliği bozdu. E4 değişmedi (top yolu
  sabit → boşluğa koşu pasla tutarsız; Kademe 3'ün işi).
- J03WMX'te λ 0,04 en iyi epoch ince ayarın ilk epoch'u (karma doğrulama sonrası epoch'larda düzelmedi). Tek tohum.

## Tepki veren hücum, Kademe 2: kapalı döngü uzun üretim (yerel 7 kat, tohum 0, K 20, S 5) — 2026-12-17

Plan `docs/plans/2026-12-17-kademe2-kapali-dongu.md` (+ "Sapma"). `scripts/kapali_dongu.py`, `HayaletDifuzyon(yigin, bilinen=, sert=, artan=)` (yalnız ekleme;
`bilinen=None` eski çıktıyla bit düzeyinde aynı), `tests/test_kapali_dongu.py`. Uzun segment ≥20 s (test maçı başına 26–47; eşik sonuçtan önce 20 s), ilk 20 s,
6 pencere / adım 3 s; kollar ortak = `r1b_df_l0.04` + saha izdüşümü, hayalet = `d3_v`; açık döngü referansı = bağımsız pencereler (adım 1 s) + Hann.
Çıktılar `outputs/sonuclar/kademe2_{kat,E1,E2,E3,hukum,dogrulama,dogrulama_ozet}.csv`, `kademe2_ozet.png`, günlük `outputs/ayar_gunluk/kademe2_*.log`.

- **Duman (J03WOH, TEST katı; yöntem seçimi için kullanılmadı, yalnız sorunu gösterdi):** bilinen karelere sert yazımda dikiş ±0,2 s ivme aşımı kapalı 0,77 / 0,71
  (ortak / hayalet), açık ≤0,002; dikişte hız p99 28 m/s. Neden: pencere ucu artefaktı bilinen olarak taşınıyor, sert yazım spline kalıntısını dikişe büküyor
  (`kademe2_duman_sert_J03WOH.csv`). Plan 'Sapma' ile yumuşak yönteme geçildi; K2-E1 yeniden tanımlandı (dikiş ≤ 2 × dikiş dışı aşım ve kapalı < açık).
  Dikişler artık iki yandan ölçülür: yeni pencerenin başı ve önceki pencerenin işlenen sonu.
- **Yöntem seçimi (yalnız katın doğrulama maçı, ADE'ye bakılmadı; 7 kat):** A = x0'da yönlendirme + örtüşmede Hann çapraz sönüm; B2/B4 = A + pencere sonundaki
  2/4 kare taşınmaz; C = B2 + artan yönlendirme ağırlığı (A/B yetmediği için). Ort. dikiş aşımı (kapalı; dışı; açık), kol ortak / hayalet:

| Aday | ortak dikiş / dışı | hayalet dikiş / dışı | E1a (kapalı<açık) | E1b (≤2× dışı) | E2 ivme dilim kat sayıları ortak / hayalet |
|---|---|---|---|---|---|
| A | 0,441 / 0,264 | 0,296 / 0,188 | 0/7 | 7/7 | 7/0/0/0 · 7/0/0/0 |
| B2 | **0,145 / 0,246** | **0,084 / 0,178** | 0/7 | 7/7 | 7/0/0/1 · 7/7/6/6 |
| B4 | 0,340 / 0,320 | 0,229 / 0,229 | 0/7 | 7/7 | 5/0/0/0 · 7/0/0/0 |
| C | 0,167 / 0,269 | 0,095 / 0,191 | 0/7 | 7/7 | 5/0/0/0 · 7/6/6/6 |

  Hiçbiri tüm kuralı geçmedi (E1a her adayda 0/7); kural gereği ivme_genel en düşük **B2** seçildi (ortak 0,22 / hayalet 0,15).
- **Test, B2 (7 kat) — hüküm: kaldı (her iki kol; ince ayar yapılmadı, Kademe 2b ayrı onay):**

| Ölçüt | ortak | hayalet |
|---|---|---|
| K2-E1 dikiş aşımı kapalı < açık | 0,144 vs 0,0015 · 0/7 **kaldı** | 0,084 vs 0,0002 · 0/7 **kaldı** |
| K2-E1 dikiş ≤ 2 × dışı | 0,144 / dışı 0,245 · 7/7 geçti | 0,084 / dışı 0,178 · 7/7 geçti |
| K2-E2 ivme aşımı (≤ %20), dilim 0–5/5–10/10–15/15–20 s | %16,7 · 22,3 · 26,8 · 21,9 (kat 6/0/0/2) **kaldı** | %13,8 · 14,4 · 17,4 · 16,2 (7/7/6/7) geçti |
| K2-E2 saha dışı (≤ %0,5) | ≤ %0,003, 7/7 geçti | ≤ %0,16, 7/7 geçti |
| K2-E2 çarpışma / gerçek (≤ 1,5×) | 0,86 · 1,01 · 1,13 · 1,20×, 6/7 geçti | 1,07 · 1,26 · 1,33 · 1,41×; dilim 5–10 ve 15–20'de 4/7 **kaldı** |
| K2-E3 savunma genişlik / derinlik W1 son − ilk (≤ +0,25) | +0,78 (3/7) / +0,21 (4/7) **kaldı** | −1,17 (6/7) geçti / +0,29 (4/7) **kaldı** |
| K2-E3 takım alanı son/ilk (≥ 0,8) | 0,96 geçti (hücum 1,03) | 1,05 geçti |

  (E3 ortak hücum W1: −3,3 / −0,15 → geçti.) Rapor: ADE kapalı döngüde açıktan hep küçük (ortak 10,4 / 8,4 / 7,9 / 8,0 m, açık 10,5 / 9,2 / 8,7 / 8,6; hayalet
  7,40 / 6,31 / 5,93 / 6,00, açık 7,39 / 6,48 / 6,13 / 6,19) → ufukla büyümüyor (ilk 5 s en büyük; model tipik tepkiyi üretir, sapma hata sayılmaz). Dikişte hız p99 kapalı 17,0 / 14,1 m/s, açık 6,1 / 5,4.
- **Bulgu:** K2-E1'in "kapalı < açık" koşulu bu yapıda ulaşılamaz: açık döngü ~16 örtüşen pencerenin Hann ortalamasıdır (ivme aşımı iç dilimlerde ≈0; uç
  dilimlerde, tek pencere kaldığı için, %6–8), kapalı döngü ise tek pencerenin ham çıktısını zincirler (iç dilimlerde de %14–27). Yani kapalı döngünün ivme
  sorunu dikişten çok ham pencere çıktısının pürüzlülüğü; yumuşak yönlendirme + 2 karelik kenar payı dikişi dikiş dışı seviyeye indirdi (E1b 7/7) ama dışı
  seviye E2 eşiğinin (%20) üstünde kaldı (ortak). Hayalet kolu (yalnız savunma) ortakdan belirgin daha temiz (E2 ivme geçti), takım şekli genişlikte düzeliyor,
  derinlik W1 +0,3 m kayıyor.
- Kısıtlar: tek tohum; B4'ün B2'den kötü çıkması (kenar payı artınca yeniden üretilen kısım uzuyor) tek tohumda açıklanmadı; yöntem seçimi 7 kat doğrulamada
  bu kural + ivme_genel ile yapıldı (ADE'siz). Demo: `outputs/sahne3d/J03WOH_seg27_kademe2.json` (ortak model, B2, zincir 0, 317 kare; mevcut demolara dokunulmadı).
- **Kademe 2b kapatıldı (Faruk kararı 2026-12-20):** eğitimsiz çarpışma itmesi + şekil çekimi yapılmayacak. Gerekçe: ortak koldaki asıl sorun (tek pencere ivme pürüzlülüğü) bununla çözülmez; test sonucunu gördükten sonra yönlendirme eklemek ve E1 ölçütünü değiştirmek metodolojik risk. Raporda sınırlılık + gelecek çalışma olarak yer alır (adaylar: DDIM x0 adımında çarpışma itmesi, şekil çekimi, zamansal maskeli kısa ince ayar).

## Pas isabet modeli (Ek hedef 3: P1 + P2) — 2026-12-14

Plan `docs/plans/2026-12-14-pas-modeli.md` · `ghostdef.data.pas`, `ghostdef.modeller.pas`, `scripts/pas_egit.py`, `pas_tohum.py`,
`pas_gorunurluk.py`, `pas_grafik.py` · `outputs/sonuclar/pas_{kat,ozet,tohum,gorunurluk}.csv`, `pas_guvenilirlik.png`, `pas_gorunurluk.png`.

**Veri / bölme.** Açık oyun pasları (PFF 61 636, SB 360 54 307; PFF–SB eşleşen 52 189 çift, ayrıntı veri notları → "Pas verisi").
Etiket = takım arkadaşına ulaştı. Bölme: PFF maçlarına göre sabit 8 kat (8 test maçı; SB'de aynı maç aynı katta), seçim (HGB
hiperparametreleri, Transformer erken durdurma, sıcaklık T) yalnız eğitim maçlarından ayrılan 8 doğrulama maçıyla. Zincir: naif →
lojistik → HGB → oyuncu jetonlu Transformer (el yapımı özellikler: uzaklık, açı, koridor/en yakın rakip, yükseklik, gövde). Metrikler
8 kat dışarıda (OOF) birleşik; GA = maç bootstrap.

**Ana tablo (ölçekli, OOF, tohum 0).**

| Kaynak | Model | Log-loss | AUC | ECE |
|---|---|---|---|---|
| PFF (22 oyuncu) | lojistik / HGB / Transformer | 0,314 / 0,304 / **0,299** | 0,873 / 0,881 / **0,885** | 0,020 / 0,005 / 0,006 |
| SB hedefsiz | HGB / Transformer | 0,322 / **0,314** | 0,857 / **0,868** | 0,004 / 0,004 |
| SB hedefli (SIZINTILI) | HGB / Transformer | 0,224 / 0,224 | 0,939 / 0,939 | 0,005 / 0,003 |

SB hedefli: hedef = `end_location`, başarısız pasta kesilme yeri → etiket sızıntısı; yalnız üst sınır, kıyasa girmez. Tohum testi
(3 tohum): Transformer PFF 0,298 ± 0,002, SB hedefsiz 0,312 ± 0,001; HGB'den iyi (PFF 21/24, SB 24/24 kat×tohum). Sıcaklık
ölçekleme ECE'ye ~etkisiz (T 0,92–1,02). Lojistik belirgin kötü kalibre (ECE 0,02, güvenilirlik şeklinde).

**P2 görünürlük (yalnız eşleşen 51 870 pas, 64 maç, tüm koşullarda aynı satır/kat/PFF etiketi; ölçekli).**

| Koşul | HGB ll / AUC | Transformer ll (3 tohum) | AUC | ECE | pff_tam'a göre Δll (24 kat×tohum) |
|---|---|---|---|---|---|
| pff_tam | 0,2879 / 0,884 | 0,2824 ± 0,0011 | 0,889 | 0,0039 | — |
| pff_kadraj (360 poligonu içi) | 0,2912 / 0,880 | 0,2835 ± 0,0005 | 0,888 | 0,0043 | +0,0011 (14/24 kötü) |
| pff_gorunur (yalnız VISIBLE) | 0,2908 / 0,881 | 0,2844 ± 0,0005 | 0,887 | 0,0050 | +0,0020 (18/24 kötü) |
| sb_hedefsiz | 0,3135 / 0,852 | 0,3047 ± 0,0007 | 0,865 | 0,0039 | +0,0223 (24/24 kötü) |
| sb_pffhedef | 0,2794 / 0,892 | 0,2729 ± 0,0007 | 0,898 | 0,0043 | −0,0094 (0/24 kötü) |

HGB'de farklar aynı yönde (kadraj +0,0033 8/8 kötü, görünür +0,0030 7/8, SB hedefsiz +0,0257 8/8, SB+PFF hedef −0,0084 0/8).
Transformer GA (tohum 0) PFF koşullarında örtüşüyor (0,272–0,296).

**Poligon hizalama.** SB `visible_area` pasör takımı bakışında (hücum +x), PFF satırıyla aynı normalize çerçevede; ama P1'deki
y kayması (~1,5 m) mutlak çerçevede sabit → normalize çerçevede hücum yönüyle işaret değiştiriyor (266 maç×dönem×takım grubunda 133 +/133 −,
medyan |dy| 1,51 m). Bu yüzden PFF konumu, grup başına (VISIBLE pasörlerde SB − PFF medyanı) kaymayla SB çerçevesine taşınıp test
edildi (44 satır, küçük grup → kayma 0). Doğrulama: PFF VISIBLE oyuncuların poligon içi oranı %95,8 (kaymasız %95,1), ESTIMATED %15,8
(%14,9), SB'nin kendi oyuncuları kendi poligonunda %98,4, pasör %97,9 → hizalama doğru; ESTIMATED'ların çoğu zaten kadraj dışı.

**Seçim yanlılığı** (mevcut tohum-0 PFF OOF'u, ölçekli): eşleşen 51 870 pas: başarı %84,5, pasör VISIBLE %94,0, Transformer ll 0,284 /
AUC 0,888; eşleşmeyen 9 348 pas: başarı %75,9, VISIBLE %44,5, ll 0,383 / AUC 0,866 (HGB: eşleşen 0,287, eşleşmeyen 0,396). Eşleşmeyenler (çoğunlukla
kadraj dışı) daha zor → P2 mutlak sayıları tüm PFF'den ~0,015 iyimser; koşullar arası kıyas aynı satırlarda olduğundan etkilenmez.

**Yorum.** (i) Görünmeyen oyuncuların katkısı çok küçük: kadraj dışını atmak yalnız +0,001 ll (AUC −0,001), yalnız VISIBLE +0,002 →
ESTIMATED (tahminle doldurulmuş) konumlar pas zorluğuna neredeyse bilgi katmıyor (yön doğru ama etki ~tohum std'nin 1–2 katı).
(ii) SB'nin sızıntısız gerçek performansı: hedefsiz 0,305 (PFF tam 0,282'ye +0,022, 24/24); hedef bilgisi geri verilince (PFF hedefi)
0,273 → fark görünürlükten değil hedefe bağlı özelliklerin (uzaklık/açı/koridor) çıkarılmasından. (iii) sb_pffhedef pff_tam'dan iyi
(−0,009, 24/24): beklenmedikti; olası nedenler SB konumlarının daha az gürültülü olması (P1: VISIBLE ~2,5 m fark), SB yükseklik/gövde
sınıflarının farklılığı; nedensel ayrım yapılmadı. (iv) Kalibrasyon tüm koşullarda iyi (ECE ≤ 0,005, Transformer/HGB).

**Literatür (kaba, veri/etiket farklı, birebir değil):** Fernández 2021 log-loss 0,190 / ECE 0,0047; SoccerMap 0,217; xPass 360
0,205–0,274; Anzer AUC 0,934. Bizim PFF 0,298 / AUC 0,886 (hedefsiz SB 0,312 / 0,869) → hedefli SB'nin 0,224 / 0,939'u sızıntılı;
sızıntısız modellerimiz literatürün altında (hız yok, olay verisi tek an görüntü).

**Sınırlılıklar.** Anlık görüntüde hız yok (literatürde hız ağır basıyor); PFF konumlarının %39'u ESTIMATED; tek turnuva (WC 2022) ve
tek veri sağlayıcı çifti; PFF–SB etiket uyuşmazlığı %1,1 (P2'de PFF etiketi); 'U' kodu ve duran toplar dışarıda; Transformer–HGB farkı
küçük (~0,005 ll); P2 farkları kadraj koşullarında tohum gürültüsüne yakın (anlamlılık: yalnız SB hedefsiz ve sb_pffhedef net).

### P3: tipik savunmaya göre pas zorluğu (hayalet savunma) — 2026-12-14

`scripts/pas_hayalet.py`, `ghostdef.data.pas_hayalet` · `outputs/sonuclar/pas_hayalet{,_takim,_fark,_esleme}.csv`, `pas_hayalet.png`,
`pas_hayalet_ornek.png` (duyarlılık: `*_kat3.csv`). Pas başına sonuçlar `outputs/pas/hayalet*/` (git dışı).

**Soru ve çerçeve.** "Bu pas, gerçek savunmaya karşı TİPİK savunmaya göre daha mı zordu?" Hayalet ideal değil tipik savunmadır; Δ = p(gerçek)
− ort p(hayalet) "gerçek savunma tipikten ne kadar saptı"dır (savunma kalitesi değil). Hayalet = d3_v (difüzyon, kurulum A, K 20, IDSSE kat 0
modeli J03WMX, tohum 0), PFF'ye **alan dışı** uygulandı (PFF hiçbir IDSSE katında yok; Metrica sıfır atışı gibi; şablon IDSSE'den). PFF 64 maç
işlenmiş 10 Hz segmentlerinde kesintisiz hayalet (5 s pencere, 1 s adım, Hann birleştirme, pencere başına aynı gürültü; pencere yığını için
`HayaletDifuzyon.ortak_gurultu`, döngüyle aynı sonuç, testli). Deterministik karşılık: Transformer A (a3_lr1e-4 kat 0). Pas modeli: maçın test
katındaki PFF tam Transformer (8 kat yeniden eğitildi, tohum 0, test log-loss kat başına eski OOF'la birebir aynı; ölçekli, T 0,91–1,10);
`outputs/modeller/pas/kat{k}.pt`. Hayalet yuvası, aynı yuvadaki gerçek savunmacının maske ve görünürlüğünü taşır (yalnız konum değişir).

**Pas–kare eşlemesi** (filtreli 61 218 açık oyun pas; en yakın 10 Hz karesi ≤0,05 s): **52 198 (%85,3) eşlendi**; atılan 9 020: segment dışı
(ölü top/boşluk) 3 784, karenin segmentinin hücum takımı pasör değil 1 706, segment <5 s (pencere kurulamaz) 3 530. Maç başına
`pas_hayalet_esleme.csv`. Hayalet 5 saniyelik pencere gereksinimini hayalet_uret'in kendisiyle karşılar.

**Hizalama** (ham anlık görüntü ↔ işlenmiş segment, Macar eşleme, oyuncu başına; 64 maç): savunmacı medyan 0,66 m (VISIBLE 0,75, ESTIMATED
0,50), p90 2,29 m; hücum 0,61 m. Bu fark (yumuşatma + 30→10 Hz) adil kıyas için p_gerçek'i de işlenmiş savunmacılarla hesaplatır:
ham → işlenmiş log-loss +0,0077 [+0,0067, +0,0087].

**Sağlama (aynı 52 198 pas; log-loss, %95 maç-bootstrap GA; AUC; ECE).**

| Savunma girdisi | Log-loss | AUC | ECE | ort. p (gerçek başarı 0,878) |
|---|---|---|---|---|
| Gerçek, ham anlık görüntü | 0,2457 | 0,895 | 0,026 | 0,852 |
| Gerçek, işlenmiş (kıyas satırı) | **0,2533** | 0,887 | 0,028 | 0,850 |
| Hayalet, K=20 ortalaması p (difüzyon) | 0,2616 | 0,874 | 0,025 | 0,853 |
| Hayalet, deterministik Transformer | 0,2675 | 0,869 | 0,031 | 0,847 |
| Savunmasız (rakip yuvaları maskeli) | 0,2715 | 0,862 | 0,024 | 0,856 |

Sıralama beklenen gibi: gerçek < hayalet < savunmasız. Eşleştirilmiş farklar (maç-bootstrap): hayalet − gerçek(işl.) +0,0083 [+0,0066,
+0,0098]; deterministik − difüzyon hayalet +0,0059 [+0,0050, +0,0068]; savunmasız − hayalet +0,0099 [+0,0073, +0,0125]. Yani hayalet,
savunmasız → gerçek log-loss açığının (0,0182) yaklaşık %54'ünü (0,0099 / 0,0182) kapatıyor; kalan %46 (0,0083) gerçek savunmaya özgü
(düzeltme 2026-12-16: önceki sürüm kalan payı "%45 yeniden üretiyor" diye yanlış okumuştu); difüzyon
hayaleti deterministikten anlamlı iyi. **Büzülme (AS1 bağı):** deterministik hayalette ort. p 0,847 (difüzyon 0,853, gerçek 0,850); pasları
kolay göstermiyor, tersine hafif zor gösteriyor (sapma −0,031 vs −0,025); ayırıcılık (AUC) deterministikte daha düşük → büzülmüş
savunma pasa ilişkin bilgiyi daha az taşıyor. Tek örnek hayalet (K ortalamasız) log-loss 0,268: örnek başına kıyas deterministikle aynı düzeyde,
K ortalaması kazancı sağlıyor (hayalet "dağılım" olarak okunmalı).

**Δ dağılımı.** Δ ort −0,0026, medyan +0,0012, std 0,057. Başarılı pasta ort. +0,0002 (medyan +0,0016; gerçek p yüzdeliği 0,558),
başarısız pasta −0,0228 (medyan −0,0072; yüzdelik 0,399): gerçekte başarısız olan paslarda gerçek savunma tipikten daha zorlu
görünüyor (model bu savunma düzenini daha zor sayıyor) — tahminin etiketle ilişkisinin bir yansıması, nedensel "savunma etkisi" değil.
Gerçek p, hayalet örneklerinin yüzdelik sırasında ort. 0,538; %9,7'si %2,5 altında, %15,4'ü %97,5 üstünde (hayalet örnekleri gerçeği
tam kapsamıyor: tipik dağılım, gerçeklikten dar).

**Takım düzeyi (savunan takım; Δ ort., maç-bootstrap GA; `pas_hayalet_takim.csv`).** Takım başına 3–7 maç. En çok zorlaştıran 5:
Spain −0,0207, Saudi Arabia −0,0170, Germany −0,0126, Ecuador −0,0102, United States −0,0094; en çok kolaylaştıran 5: Netherlands +0,0068,
Uruguay +0,0062, Poland +0,0060, Tunisia +0,0027, Denmark +0,0023. GA'sı 0'ı içermeyen 16/32 takım; etkiler küçük (≤0,02 olasılık) ve 3–7 maçla
sağlam sıralama kurulamaz; bu **tipik savunmaya göre sapmadır, kalite sıralaması değil.**

**Duyarlılık (kat 3 modeli J03WOY, 6 maç, 4 157 ortak pas).** Δ korelasyonu Pearson 0,916 / Spearman 0,872, işaret uyumu %88,5, ort. |ΔΔ| 0,0139;
Δ ortalaması −0,0050 / −0,0003 (genel yön aynı, ortalama düzeyi hayalet modeline bağlı).

**Sınırlılıklar.** (i) Alan dışı: hayalet IDSSE'de eğitildi, PFF (yayın tracking, 10 Hz, kadraj dışı tahmin) farklı dağılım; Metrica sıfır atışında
doğruluk düşmemişti ama PFF'de doğrudan doğrulanmadı. (ii) Hayalet yalnız hücum + topa koşullu; hız bilgisi pas modelinde yok. (iii) %14,7 pas
(segment dışı, kısa segment, takım farkı) dışarıda → seçim yanlılığı (ölü top/duran an yakınındaki paslar eksik). (iv) Hayalet pencere
uçlarında hız sıçraması bilinen sorun (difüzyon bölümü); pas karelerinde etkisi ölçülmedi. (v) Δ nedensel değil.
Süre: hayalet üretimi ~4 dk/maç (RTX 5070, K 20) → 64 maç ≈ 4,2 saat; pas modeli 8 kat eğitimi ~2 dk.


## Video girişi V4 — hayalet(etiket) ↔ hayalet(video), yalnız dev klipleri 021/022/023 (2026-12-17; `scripts/video_degerlendir.py`)

Plan `docs/plans/2026-12-16-video-girisi.md` (V4). Kurulum A, difüzyon d3_v (K 20) + Transformer (lr 1e-4), 7 kat × 3 tohum, yalnız çıkarım; GSR
hiçbir katın eğitiminde yok. Üç kol: etiket girdisi, video (V3 süzgeçli), ham (süzgeçsiz, `data/processed/gsr/video_ham/`). Aynı gürültü
(`manual_seed(0)`, aynı yığın). Yuvalar etiket kolundan türetilen harita ile PFF şablonundan kat şablonuna çevrilir, üç kola aynı harita.
ADE son 3 s, yalnız etiket kolunda **görülen** savunmacı yuva-karelerinde (doldurulanlar gerçek değil); AS3'le aynı ana metrik ortADE.
Pencere grupları: video hücum girdisinin gözlenen oranı ≥0,5 → "gözlenen", altı "doldurulan" (A'da savunma girdi değil, anlamlı eksen hücum girdisi).
Sonuçlar (`outputs/sonuclar/video_{satirlar,ozet,pencere}.csv`, `video_ozet.png`; kat ort. ± kat std, 3 tohum ort.):
- 26/26 pencere iki/üç kolda da modele girdi (işlenebilir oran 1,0; V3'te elenen yok); hücum girdisinde gözlenen oran etiket 0,52–0,87, video 0,35–0,45.
- ΔADE (video − etiket girdisi, tüm pencereler): Difüzyon +1,71 ± 0,12 m (6,79 → 8,50), Transformer +1,53 ± 0,11 m (7,17 → 8,69). **AS3 simülasyonu (KG)
  +0,15 ± 0,01 / +0,09 ± 0,01 m → simülasyon gerçek video bozulmasını ~10× düşük tahmin ediyor** (kadraj dışı doldurma + iz kopması + sıçrama simüle edilmiyor).
- Gözlenen pencereler (n≈9/klip): Δ +0,37 (Difüzyon) / +0,97 m (Transformer); doldurulan (n≈17): +2,48 / +2,17 m → bozulmanın çoğu kadraj dışı doldurmadan.
  Klip farkı büyük: 023'te (hücum gözlenen %35) +4 m, 022'de ≈ 0.
- Ham (süzgeçsiz) ≈ süzgeçli: ΔADE farkı ≤0,02 m (difüzyon), Transformer gözlenen pencerede ham 0,32 m daha iyi → sıçrama süzgeci ADE'ye fayda
  getirmiyor (dev'de 3 klip, hüküm zayıf).
- Hayalet farkı (aynı gürültü, K örnek ortalaması): Difüzyon 4,6 m, Transformer 4,4 m; eşleşen örnek farkı ≈ aynı (+0,05). Bu fark tipik savunmadan sapmadır,
  kalite değil; AS3'te karşılığı yok (orada yalnız ADE ölçüldü).
- Gerçekçilik: ivme aşımı etiket → video Difüzyon %23 → %29, Transformer %98 → %98,5; saha dışı %2,4 → %2,9 / %0,8 → %1,0.
- Tohum yayılımı büyük (t1 etiket ADE 7,3/8,1 vs t0 6,4/6,9); kıyas hep aynı tohum içinde Δ ile.
Kısıtlar: top z = 0 (GSR'de z yok; Metrica'da etkisi ≤0,01 m), eşik/gruplama kararı yalnız dev'de, hüküm 3 klipten.

### V4b — kadraj dışı hücumu ortak modelle doldurma (`video_model` kolu, dev 021/022/023, 7 kat × 3 tohum; 2026-12-17)
`scripts/video_model_doldur.py` (`video_degerlendir.py --model-kol`): ortak model `r1b_df_l0.04` (yerel, yalnız tohum 0 eğitimi; tohum yalnız örnekleme/hayalet) + saha izdüşümü,
S 5, K 20; gözlenen hücum + top girer, video savunması girmez; gözlenen kareler `bilinen` ile birebir sabit, yuva bazında karışık (kare bazlı) maske destekli.
Her hayalet örneği k kendi hücum örneği k'yi alır. `hepsi` = yalnız gözlenen bilinen; `kisa` = gözlenen + (a) ara değer + (b) ekstrapolasyon bilinen, yalnız (c) şablon modele.
- ΔADE (ortADE, etikete göre, tüm pencereler, kat ort. ± std): Difüzyon video +1,71 → hepsi +1,53 → **kisa +1,43 ± 0,09**; Transformer +1,53 → +1,48 → **+1,29 ± 0,13**.
  Video − kisa (ort.): Difüzyon +0,27 (7/7 kat, 21/21 kat×tohum), Transformer +0,23 (7/7, 20/21). hepsi: 022 klibinde kötüleşiyor (−0,40/−0,71) → seçilen kisa.
- Doldurulan pencereler: Difüzyon +2,48 → +2,20, Transformer +2,17 → +2,06; gözlenen pencereler: +0,37 → +0,05 (Difüzyon).
- Doldurma konum hatası (etikette görünen hücumcuya uzaklık, video'da görülmeyen kareler): şablon 8,84 m; model kisa 8,83; hepsi 10,44 m. Yani model konumu daha doğru tahmin etmiyor
  (kisa ≈ şablon; modele bırakılan (c) karelerde 11,1 vs 10,4 m daha kötü) — ΔADE kazancının nedeni konum doğruluğu değil, hücumun daha tutarlı/tipik yapısı olabilir (doğrulanmadı).
- ivme aşımı Difüzyon %29,0 → %29,9 (kisa; hepsi %34,3), saha dışı %2,9 → %2,6; Transformer değişmedi.
Çıktılar: `outputs/sonuclar/video_model_{satirlar,ozet,doldurma}.csv`. Mevcut `video_*.csv` dokunulmadı; etiket/video satırları yeniden üretimde birebir aynı (756/756, fark 0).

### V4 test (54 klip, 7 kat × 3 tohum; 2026-12-18)
096'nın tahmini yok (Colab p5'ten çıkmadı) → test 54 klip. ΔADE (etikete göre, tüm pencereler): Difüzyon video +2,67 ± 0,09 / ham +2,52; Transformer +3,02 / ham +2,80
(dev'de +1,71 / +1,53 → test dev'den ~1 m kötü). Gözlenen pencereler +0,85 / +1,41, doldurulan +3,07 / +3,42. Süzgeç (12 m/s) testte ADE'yi ~0,15 m kötüleştiriyor
(dev'de etkisizdi). AS3 sim. KG−temiz +0,15 / +0,09 → gerçek video ~18–35× kötü.
- Model doldurma `kisa` (`video_model_*.csv`, dev+test birlikte yeniden üretildi): Difüzyon +2,41 ± 0,08 (video − kisa +0,27; 7/7 kat, 19/21 kat×tohum, 34/54 klip) → dev'deki
  kazanç (+0,27) testte tekrarlandı. Transformer +2,99 (video − kisa +0,05; 4/7 kat, 14/21) → testte anlamlı kazanç yok (dev +0,23). Gözlenen pencereler Difüzyon +0,73,
  doldurulan +2,84. Doldurma konum hatası testte modelde daha iyi: tüm 9,76 vs şablon 10,86 m; şablon (c) kareleri 11,0 vs 13,6 m (dev'de fark yoktu).

### SoccerTrack v2 panorama: GSR hattı genellenmiyor (2026-12-18) → değerlendirme dışı
M7 (128057) 1. devre, 10 × 30 s parça (SNGS-900..909, ~4,5 dk aralık), Colab 8b, aynı sn-gamestate hattı (yayın görüntüsüyle eğitilmiş). Etikette her karede 22 oyuncu
(panorama sahanın tamamını görür); hat kare başına yalnız 1,0–6,8 oyuncu tespit ediyor (parça ortalaması), tespitlerin saha içi oranı parçaya göre %28–100 (kalibrasyon bazı
parçalarda on binlerce metreye ıraksıyor), etiketle eşleşen tespit 12–139 / 16 500 (eşleşenlerde medyan hata 2,8–4,2 m). Neden: 4096×1080 sabit panoramada oyuncular küçük
(dedektör) ve kamera açısı yayından farklı (saha modeli). Karar (Faruk 2026-12-18): SoccerTrack video değerlendirmesinden çıkarıldı, raporda alan kayması sınırlılığı olarak
yazılır; panoramayı karolara bölme / veri setinin kendi kalibrasyonu ayrı veri hattı → kapsam dışı. TRT (yayın, 7655 kare): %94 karede tespit, ~8 oyuncu/kare, top 1844 karede,
saha içi %74 → V5'e girer (sahne seçici yakın plan/tekrarları ayıklar).

### V5 — etiketsiz yayın videosundan uçtan uca hayalet: TRT Euro 2024 finali (2026-12-18; `scripts/video_hayalet.py`, `ghostdef.data.video_giris`)
Girdi: `data/raw/video/trt_euro24_final.mp4` (720p, 25 fps, 5:06 / 7655 kare) + Colab 8b `sn-gamestate` ham çıktısı (`data/raw/gsr/trt-*.zip`, `SNGS-950`). Tüm modeller aynı IDSSE
katından (`J03WMX`, tohum 0): hücum doldurma `r1b_df_l0.04` (`kisa`, saha izdüşümü, S 5, K 20), hayalet `d3_v` (K 20) + Transformer (`a3_lr1e-4`), ardışık pencerelerde Hann birleştirme.
- **Sahne seçici ve geniş açı süzgeci:** `ffmpeg scdet` (eşik 10) → 41 sahne kesmesi. Geniş açı eşikleri yalnız GSR dev kliplerinden (021/022/023; test/TRT'ye bakılmadı): kalibrasyon
  var, kamera eğimi ≥45,9°, saha içi oyuncu ≥6, saha içi oran ≥0,8 (≤0,5 s kopukluklar kapatılır; kamera konumu ve odak ölçek belirsizliğinden süzülmez — TRT odak medyanı 6920 > dev p99 5351).
  Sonuç: **3500 kare (%45,7) geniş açı**; zaman çizelgesi 105 aralığa ayrıldı: **15 parça** (≥5 s kesintisiz geniş açı, toplam 120,4 s), **29 kısa** (<5 s geniş açı, 37,7 s), **61 atılan**
  (148,1 s: `az_oyuncu` 42 aralık / 117,8 s — yakın plan, tekrar, tribün; `kamera_egimi` 6 / 17,4 s; `kalibrasyon_yok` 7 / 9,7 s; `saha_disi_orani` 6 / 3,3 s).
- **Ana darboğaz — seyrek top tespiti:** GSR V1–V4'te top etiketten geliyordu; etiketsiz videoda TrackLab ham çıktısındaki `role == "ball"` tespitleri kullanıldı (geniş açı karelerde 791 ham
  tespit → 40 m/s hız süzgeci 84 izole sıçramayı attı → **707 kare, geniş açının %20,2'si**). 15 geniş açı parçasının **13'ünde** (`pencere_yok`, 102,4 s) geçerli 5 s pencere çıkmadı:
  9 parçada top neredeyse hiç bulunamadı (`top_tespit` 0–19, `elenen_topsuz`), 4 parçada top boşlukları ara değer sınırını aştı veya ≤1,5 m temasla top sahibi takım belirlenemedi
  (`elenen_sahipsiz` / `elenen_top_eksik`). Yalnız **parça 4** (109,8–118,1 s, 8,28 s, 148 top tespiti) ve **parça 10** (215,4–225,2 s, 9,72 s, 149 top tespiti) pencere üretti.
- **Katı koşu (önceden sabit V4b/V5 kuralı: `--top-bosluk-s 1.0`, `--hucum-esik 0.5`; `video_hayalet_trt_{parcalar,ozet}.csv`):** **0 bölüm üretildi.** Parça 4'teki 4 aday pencerenin 3'ü
  >1 s top boşluğundan elendi, kalan tek pencerenin hücum gözlenen oranı 0,480 ≤ 0,50; parça 10'daki 3 pencerenin medyan oranı 0,246 ≤ 0,50 (`hucum_gozlenen_orani_dusuk`).
- **Gevşek koşu (demo; `--top-bosluk-s 2.0`, `--hucum-esik < 0,47`; `video_hayalet_trt_gevsek_{parcalar,ozet}.csv`):** Top ara değer sınırı 2 s yapılınca parça 4'teki 4 pencerenin tamamı
  korundu (`top_kapsam` 0,84 → 1,00; pencere hücum gözlenen oranları 0,511 / 0,480 / 0,475 / 0,480, ort. **0,486**, medyan 0,480) ve tek bir **8,0 s bölüm (`video_trt_gevsek_p04_b1`)**
  üretildi → `outputs/sahne3d/video_trt_gevsek_p04_b1.json` (`--kenar 5` kırpmasıyla 7,0 s / 70 kare, hem Difüzyon hem Transformer hayaleti) ve `outputs/mini_harita/video_trt_gevsek_p04_b1.{gif,mp4}`.
  Parça 10 (oran 0,246) yine elendi.
- **Yorum ve sınırlılıklar:** Uçtan uca boru hattı (sahne kesmesi → geniş açı seçimi → iz birleştirme/süzgeç → ortak modelle hücum doldurma → hayalet + 3D/2D çıktı) ham yayın videosunda
  çalışıyor; ancak `sn-gamestate`'in zayıf top dedektörü ve tek kamera kadrajında hücumcuların yarısından fazlasının sıkça kadraj dışında kalması kullanılabilir süreyi ciddi kısıtlıyor
  (5 dk kurgulu özette ~2 dk geniş açıdan yalnız ~8 s sınırda bölüm). Etiket olmadığı için TRT çıktısı yalnız niteliksel sistem doğrulamasıdır; nicel sonuç GSR V4 testidir (54 klip).

## Korner ve ortalanan serbest vuruş hayalet savunması (Ek hedef 5; 2026-12-17, plan `2026-12-17-korner-duran-top.md`)
Tek an (vuruş anı), keşif amaçlı. Veri: PFF 567 korner (112 kısa) + 208 ortalanan serbest vuruş (olay anlık görüntüsü; savunmacıların %39'u kornerde VISIBLE, geri kalan ESTIMATED);
IDSSE test 50 korner + 12 serbest vuruş (DFL damgası vuruştan medyan 1,5 s önce → vuruş karesi izden: top ölüden canlıya geçtiği ilk kare; 57 kornerden 50'si bulundu). Hedef: 10 saha savunmacısı (küme, kaleci hariç),
metrik Macar eşleştirmeli. PFF 4 maç grubu katı (doğrulama = 16 maç), IDSSE test = 4 kat modelinin ortalaması. Ölçütler sonuçlardan önce plana yazıldı. Kodlar `scripts/korner_*.py`, `ghostdef.data.korner`; sonuçlar `outputs/sonuclar/korner_*.csv/png`.
- **Eşleştirilmiş ortalama hata (m), korner PFF doğrulama / IDSSE:** rol ortalaması 4,35 / 3,99 · adam adama 6,68 / 6,54 · Transformer **3,44 / 3,84** · difüzyon ortADE 4,22 / 5,45 (minK₂₀ 3,07 / 3,89).
  Serbest vuruş: 5,20 / 6,56 · 6,21 / 5,98 · **3,21 / 4,79** · 4,27 / 7,11 (minK 2,97 / 5,36).
- **Hükümler (plandaki kurallar):** Transformer rol ortalamasından PFF'de açık farkla iyi (korner −0,90 m, GA [−1,02, −0,80], 4/4 kat; serbest −2,00), IDSSE'de korner −0,15 m (GA 0'ı içeriyor; kat başı 3,15–4,90 m dalgalı) → **IDSSE'de yalnız serbest vuruşta (12 örnek) anlamlı; korner için tutarsız**. Adam adama (s=6 m kale yönünde, eğitimden seçildi) her yerde en kötü.
  **Difüzyon ortADE'de Transformer'dan her yerde kötü** (+0,78 m PFF korner, +1,61 IDSSE) ve gerçekçilik ölçütlerinde de üstün değil (daha gerçekçi: PFF korner 1/4 kat, IDSSE 0/4) → H1 (difüzyon daha gerçekçi) bu veri/kurulumda **desteklenmedi**; yalnız minK (çeşitlilik) avantajı: minK₂₀ Transformer'ın tek tahmin hatasından düşük (PFF korner 3,07 < 3,44; IDSSE 3,89 > 3,84 → eşit).
  Gerçekçilik: ceza sahası içi sayı W1 Transformer ≈ difüzyon (0,51 / 0,54 PFF korner); altı pas W1 Transformer daha düşük (0,72 / 0,96).
- **Direk tutma ölçütü bilgisiz:** gerçekte ≤1,5 m'de savunmacı oranı PFF'de %2 / %0,4, IDSSE'de %0 → tüm modellerde fark ≈0, karar dışı.
- Sınırlar: PFF hedefleri çoğunlukla ESTIMATED (VISIBLE-yalnız hata Transformer 2,84 / rol ort. 3,32 / difüzyon 3,77 m); IDSSE serbest vuruş n=12; IDSSE'de kat modelleri arası fark büyük (Transformer 3,15–4,90) → kat ortalaması bile gürültülü.

- **Difüzyon ayar turu (K3b, 2026-12-17; `scripts/korner_ayar.py`, `korner_ayar_*.csv`, `korner_*_ayarli.*`):** seçim yalnız PFF doğrulama korner ortADE. Adaylar (epoch 2500/sabır 400; referans 1500/300): `ref_uzun`, lr 2e-4, **lr 1e-3**, d128, k4. Kat 0 (ref 4,06): lr 1e-3 4,01 · d128 4,03 · lr 2e-4 4,07 · ref_uzun 4,12 → süre uzatmak yaramıyor. **Sapmalar (sonuç görüldükten sonra, bütçe/GPU paylaşımı):** kat 2 eleme eşiği 0,15 → 0,05 m (yalnız lr 1e-3 ve d128 kat 2'ye geçti), `k4` kat 0 epoch 962'de bırakıldı (ara doğrulama ~4,3 > diğerleri ~4,1; seçimde yok). Kat 0+2: lr 1e-3 4,19 · ref 4,27 · d128 4,31 → yalnız lr 1e-3 ilerledi; 4 kat: **lr 1e-3 4,15 vs ref 4,22 (−0,07 ≥ 0,05) → seçildi**. DDIM adımı (4 kat): lr 1e-3 S10/25/50 = 4,31/**4,16**/4,22 → 25 kaldı. Ayarlı (`difuzyon_ayarli`) korner PFF/IDSSE ortADE 4,15 / 5,71 (minK 3,04 / 4,29), serbest 4,07 / 7,55; ayarsız 4,22 / 5,45. **Hüküm değişmedi:** ayarlı vs Transformer +0,71 (PFF) / +1,87 (IDSSE) m, gerçekçilikte 0/4 kat; vs ayarsız difüzyon PFF −0,07 (eşik 0,10 altı → "iyi" değil), IDSSE +0,26 (kötü) → ayar IDSSE'ye genellenmiyor; H1 yok, en başarılı model Transformer (3D sahneler değişmedi). Ayar farkları kat gürültüsü içinde (≤0,1 m).
- **Uçuş anı 3D (K4c, 2026-12-17; eğitimsiz, yalnız görsel, ölçülmedi; `scripts/korner_sahne3d.py --model transformer --ucus ayar/d3_v/t0/A` → `outputs/sahne3d/korner_ucus_J03WMX_7.json`, `korner_ucus_J03WPY_10.json`):** gerçek iz vuruştan 1 s önce–5 s sonra (10 Hz, 61 kare); hayalet vuruş karesine kadar korner Transformer (kat 0), sonra smoothstep geçişle açık oyun d3_v (kurulum A, test maçı = sahnenin maçı olan kat, tohum 0, pencere vuruş karesinde başlar). Uçuş bölümü GENEL açık oyun davranışıdır (duran topa özel değil). **Dağılım:** ölü top ve top-sahibi-belirsiz (`sahip` −1) kareler eğitim segmentlerinde yok → vuruştan sonraki ilk 1,4–1,8 s (top havada, kimse kontrol etmiyor) eğitimde hiç görülmedi; J03WMX'te vuruş+1,8 s sonrası 62 karelik segmentte (eğitim penceresi var), J03WPY'de yalnız 40 karelik segment (5 s pencere yok) → uçuş hayaleti dağılım dışı, güvenilir değil. Pencere vuruş karesinde başlatıldığından ölü top geçmişe girmez (vuruş öncesi ölü top: izde top donuk, sahnede köşeye çekildi). **Sıçrama:** korner Transformer ile d3_v hayaleti vuruş karesinde ort. 4,3 (J03WMX) / 10,4 m (J03WPY), en çok 17,8 / 21,6 m ayrışıyor; 0,5 s geçişte hayalet hızı 50–58 m/s olur, bu yüzden geçiş hız ≤10 m/s olan en kısa süreye (5 kare adımı) ayarlandı: 2,5 s / 3,5 s → maks 8,0 / 8,9 m/s. d3_v pencere uçlarında hızlanıyor (13–24 m/s): sona 5 kare fazladan üretilip kırpıldı, başı geçiş ağırlığı ~0 olduğundan görünmez.


## C2ST — Ayırt Edici ile Bütünsel Gerçekçilik (AS1; 2026-12-19, plan `2026-12-19-c2st.md`)
`src/ghostdef/c2st.py`, `scripts/c2st.py`, `tests/test_c2st.py` (5/5 geçti); çıktılar `outputs/sonuclar/c2st_{kat,ozet,onem}.csv`, `c2st_ozet.png`. Yerel RTX 5070, saf `fp32` (52 dk: IDSSE 32 dk, Metrica 20 dk). Kurulum A, mevcut L4 ağırlıkları, son 3 s (`T=30`, 10 Hz, `adim=10`), yalnız katın test maçında 2 yönlü maç-yarısı bölmesi (`period 1 → 2` ve `2 → 1`; sıfır pencere çakışması). Onaylı plan sapması: ana `Difüzyon` (`K=1`) IDSSE 3 tohum + Metrica tohum 0; ek kontrol `Difüzyon (örnek ort., K=20)` yalnız IDSSE tohum 0 (7 kat). Üç ayırt edici: `HGB (tümü)` (12 kinematik + 34 şekil/bağlam özellik + permütasyon önemi), `HGB (şekil+bağlam)` (kinematiksiz), `1D-CNN` (ham normalize 30 kare `[savunma, hücum, top]`, kronolojik %80/4 boşluk/%20 erken durdurma). İdeal skor **ROC-AUC = 0,50** (düşük = daha gerçekçi).

**IDSSE (7 kat; 3 tohum ort. ± std, tek tohumlular tohum 0):**

| Model | HGB (tümü) AUC | HGB (şekil+bağlam) AUC | 1D-CNN AUC (ACC) | AS1 kuralı (Difüzyon vs. rakip: şekil / CNN) |
|---|---|---|---|---|
| LSTM | 1,000 ± 0,000 | 0,956 ± 0,005 | 0,811 ± 0,019 (%74,4) | −0,134 (21/21) · −0,162 (20/21) → **Difüzyon** |
| Transformer | 1,000 ± 0,000 | 0,943 ± 0,002 | 0,785 ± 0,021 (%73,0) | −0,122 (21/21) · −0,136 (19/21) → **Difüzyon** |
| Transformer (pürüzsüz) | 1,000 | 0,956 | 0,789 (%71,1) | −0,139 (7/7) · −0,122 (7/7) → **Difüzyon** |
| CVAE (`K=1`) | 1,000 ± 0,000 | 0,952 ± 0,005 | 0,743 ± 0,021 (%68,5) | −0,130 (21/21) · −0,095 (20/21) → **Difüzyon** |
| **Difüzyon (`K=1`)** | **0,999 ± 0,000** | **0,821 ± 0,005** | **0,648 ± 0,019 (%60,3)** | — |
| Difüzyon (örnek ort., `K=20`) | 0,999 | 0,912 | 0,706 (%65,6) | −0,095 (7/7) · −0,039 (6/7) → **tek örnek iyi** |
| Gerçek vs. Gerçek (kontrol) | 0,502 | 0,501 | 0,489 (%49,5) | akıl sağlığı geçti (sızıntı yok) |

**Metrica sıfır atış (3 maç, 7 kat, tohum 0):** LSTM `1,000 / 0,958 / 0,926` · Transformer `1,000 / 0,956 / 0,938` · Transformer (pürüzsüz) `1,000 / 0,968 / 0,926` · CVAE `1,000 / 0,962 / 0,912` · **Difüzyon `1,000 / 0,909 / 0,849`** · Gerçek vs. Gerçek `0,522 / 0,539 / 0,502`. Metrica'da da Difüzyon tüm rakipleri hem HGB (şekil+bağlam) (`Δ −0,047..−0,059`, **7/7**) hem 1D-CNN'de (`Δ −0,063..−0,089`, **7/7**) anlamlı biçimde geçiyor.

**Ana bulgular:**
1. **Kinematik sınır (`HGB tümü ≈ 1,000`):** B-spline pürüzsüz modeller dahil hiçbir model mikro-ivme düzeyinde gerçek optik izden ayırt edilemez değil. Permütasyon öneminde açık ara 1. özellik her modelde `ivme_asim` (`0,166–0,499` IDSSE; `0,099–0,501` Metrica) + 2. `ivme_p95` — gerçek pencerelerin ~%89'unda sıfır aşım varken modellerde %8–97 aşım bulunuyor (`HGB tümü`'de tüm çiftler "fark yok").
2. **Bütünsel şekil + uzay-zaman gerçekçiliği (AS1 kesin destek):** Kinematik gürültü çıkarılınca (`HGB şekil+bağlam`) ve ham 30 kare dizide (`1D-CNN`), **Difüzyon hem IDSSE'de (19–21/21, 7/7) hem Metrica sıfır atışta (7/7) tüm modelleri açık farkla geçiyor** (IDSSE 1D-CNN doğruluk yalnız %60,3).
3. **Neden kazanıyor? İki doğrudan kontrol kanıtı:** (a) `Transformer (pürüzsüz)` B-spline ile titremeyi çözse de `HGB şekil` (0,956) ve `1D-CNN`'de (0,789) hiç iyileşmiyor → kazanç B-spline'dan değil üretken dağılımdan. (b) `Difüzyon (örnek ort.)` `K=20` ortalaması alındığında AUC `0,816 → 0,912` (7/7) ve `0,668 → 0,706` (6/7) kötüleşiyor → gerçekçilik tek örnekte, ortalamaya çökmede kayboluyor.
4. **Sınırlılıklar:** `1D-CNN` küçük genlikli yüksek frekanslı (`0,8 m`) sentetik titremeye duyarsız (`AUC=0,506`, `BatchNorm1d`), dolayısıyla `1D-CNN` daha çok takım şekli ve makro-yörünge gerçekçiliğini ölçer; kinematik kusuru `HGB (tümü)` yakalar (iki ayırt edici birbirini tamamlar). Metrica'da yalnız tohum 0 koşuldu.


## Video Girişi V7 (Yerel RTX 5070 Ön Uç) + Yerel FastAPI Web Entegrasyonu — 2026-12-19 / 2026-12-20

Plan `docs/plans/2026-12-19-video-v7-fastapi.md` (V1–V6 bölümünün devamı). Kodlar `src/ghostdef/data/{video_onuc.py,yuva_hizala.py,gsr_on.py,video_giris.py}`, `src/ghostdef/data/pnlcalib/`, `scripts/{video_v7_indir,gsr_goruntu_aktar,video_v7_gsr,video_hayalet_v7,video_v7_grafik}.py`; çıktılar `outputs/sonuclar/video_v7_{dev,dev_konum,test_ozet,test_konum,trt_ozet}.csv` ve `outputs/sonuclar/video_v7_kiyas.png`.

### Yerel V7 ön uç mimarisi ve dondurulan kararlar
- **Model yığını (yerel RTX 5070, `torch 2.11+cu128`, 8 GB VRAM):** `martinjolif` YOLO11m (`player/goalkeeper/referee/ball`) + ayrı YOLO11n-ball (`imgsz=1280`), `boxmot` BoT-SORT takip, `mguti97/PnLCalib` (`SV_kp` + `SV_lines`, 57 nokta + 23 çizgi; WDDM 8 GB paging taşmasını önlemek için `fp32` + `kalib_batch≤2`, `line_esik=0,50`, `kalib_adim=5`, `param+pchip+sg=7` zamansal homografi yumuşatma) ve ağırlıklı iz-ortalamalı L2 `google/siglip-base-patch16-224` KMeans(2) + kaleci yarı-x kanonikleştirme.
- **V7.3 sağlamlaştırma:** `yuva_hizala` (Macar hizalaması ortak modülde), `top_suz` (hava/saha dışı/yalıtık top sıçrama süzgeci), `hucum_yonu_parca` (parça-boyu tutarlı yön kilidi) + geçerli toptan sahip kararı (`min_temas_kare=3`, `min_sahip_pay=0,65`).
- **Dev ablasyonu (`021/022/023`, dondurulan kararlar):** `kalib_adim=5` seçildi (`k10` ayarı `021` klibinde p90 konum hatasını `+0,121 m` kötüleştirdi); `suzgec=0.0` seçildi (12 m/s oyuncu hız süzgeci eşleşmeyi `−2,0` puan düşürdü).

### GSR Dev (3 klip `021/022/023`, 7 kat × 3 tohum, kurulum A; `video_v7_dev{,_konum}.csv`)
- **Ön uç:** süre ort. `88,8 s/klip` (`8,50 fps`, tepe VRAM `3,22 GB`), `kalib_ok %100`, eşleşme med. `%82,5` (ort. `%83,6`), konum medyan hatası `0,55 m` (p90 med. `1,88 m`), takım uyumu `%93,2`, 25 Hz top kapsaması ort. `%60,3`.
- **Hayalet ΔortADE (etikete göre, `tum`):** Difüzyon (`d3_v`, K 20) V4b `kisa` `+1,432 →` V7 `v7_model_kisa` **`+0,199 ± 0,053 m`** (`v7_sablon` `+0,349 m`; gözlenen `+0,112 m`, doldurulan `+0,188 m`); Transformer (`a3_lr1e-4`) V4b `kisa` `+1,294 →` V7 `v7_model_kisa` **`+0,135 ± 0,062 m`** (`v7_sablon` `+0,307 m`).

### GSR Test (54 klip, V4 ile birebir aynı bölme ve protokol, 7 kat × 3 tohum, kurulum A)
- **Ön uç (`video_v7_test_konum.csv`):** süre ort. `89,6 s/klip` (`8,40 fps`, toplam 54 klip `80,6 dk`; V4 Colab L4 `~17 dk/klip` → **~11,4× hızlanma**; tepe VRAM `3,22 GB`). `kalib_ok` med. `%100,0` (ort. `%98,6`), eşleşme medyanı `%44,7 → %80,5` (`+35,8` puan), oyuncu konum medyan hatası `0,81 → 0,60 m` (p90 med. `1,58 m`), takım uyumu med. `%90,7`, 25 Hz top kapsaması ort. `%51,2` (10 Hz `top_suz` med. `0,95 m`, p90 `3,99 m`), parça yön kilidi doğruluğu `47/54 (%87,0)`.
- **Hayalet modeli ΔortADE (`video_v7_test_ozet.csv`; kat ort. ± kat std, 3 tohum ort.):**

| Model / Grup | V4 şablon | V4 `r1b kisa` | V7 şablon (`v7_sablon`) | V7 `r1b kisa` (`v7_model_kisa`) | V7 / V4 (`r1b kisa`) |
|---|---|---|---|---|---|
| Difüzyon (`tum`, 54 klip) | `+2,673` | `+2,414` | `+0,974 ± 0,067` | **`+0,701 ± 0,084 m`** | **3,44× düşüş** |
| — gözlenen (`gozlenen`, 53 klip) | `+0,85` | `+0,731` | `+0,726` | **`+0,519 m`** | `−0,212 m` |
| — doldurulan (`doldurulan`, 47 klip) | `+3,07` | `+2,844` | `+1,300` | **`+0,909 m`** | `−1,935 m` |
| Transformer (`tum`, 54 klip) | `+3,02` | `+2,988` | `+1,237` | **`+0,900 ± 0,064 m`** | **3,32× düşüş** |

V7'de `r1b kisa` doldurma Transformer'a da `−0,337 m` kazanç sağladı (`+1,237 → +0,900 m`; V4'te anlamlı kazanç yoktu). Gerçekçilikte (Difüzyon `tum`) V4 → V7: `fark_ort` `6,17 → 3,93 m`, `ivme_asim` `0,321 → 0,269` (`etiket 0,228`), `saha_disi` `0,033 → 0,024` (`etiket 0,022`).
- **Sıfır-etiket tam-video (`v7_tam_kisa`, 35/54 klip, 212 pencere; sınırlılık):** genel ΔortADE `+13,40 m` (Dif.) / `+13,07 m` (Tr.). Sahip seçimi doğru `15/35` klipte hata `+0,47 m` (Dif.) / `+0,49 m` (Tr.) iken, kalan `15/35` yüksek hatalı klipte (`+28,65 m`) kararsız sahip seçimine bağlı 180° ters dönme oluşuyor. Grafik: `outputs/sonuclar/video_v7_kiyas.png`.

### TRT Kesiksiz Tam-Maç Kesiti (`trt_tam_mac_kesit.mp4`; `video_v7_trt_ozet.csv`)
- **Girdi:** `UEFA Gençlik Ligi Final | Trabzonspor U19 - Barcelona U19`, `00:30:00–00:31:15` (1080p, 25 fps, `75 s`).
- **Sonuçlar:** işlem süresi `235,2 s` (`7,97 fps`, tepe VRAM `3,22 GB`), `kalib_ok %100`, 25 Hz top kapsaması `%72,1` (10 Hz dold. `%81,9`; V5 `%20,2`). Katı kuralda (`min_sahip_pay=0,65`, `top_bosluk_s=1,0`, `hucum_esik=0,5`) **`4` bölüm / `32,0 s` / `20` pencere** üretildi (V5'te `0` bölüm). En iyi bölüm `b3`: `14,0 s`, hücum gözlenen `%85,8`, hayalet saha dışı `%0`, `hay_ivme=0,006`. Tüm bölümler (`4/4`) `web3d dogrula()` denetiminden geçti (`outputs/sahne3d/video_v7_trt_p01_b{1..4}.json`, mini harita `b3–b4` MP4).
- **Kalan küçük sınırlılık:** `b1–b3`'te reklam panosuna kilitlenen 3–5 karelik sahte top koşuları (`top_max=107–173 m/s`).

### Yerel FastAPI + Tarayıcı Entegrasyonu (Aşama 2)
- **Saf Python servis katmanı (`src/ghostdef/servis/video_servis.py`):** Hiçbir web kütüphanesi import etmez; GPU kilidi (`ServisMesgulHatasi`) ve aşama bazlı `ilerleme_cb` ile ileride Streamlit'e doğrudan taşınabilir (V7.4 dondurulan varsayılanlarını kullanır).
- **Yerel FastAPI/SSE sunucusu (`src/ghostdef/web/app.py`, `scripts/web_sunucu.py`, `127.0.0.1:8000`):** `POST /api/videolar`, `GET /api/isler/{id}`, SSE `/api/isler/{id}/olaylar`, `GET /api/sahneler`, statik `/web3d` ve `/outputs/sahne3d`.
- **Tarayıcı arayüzü (`src/ghostdef/web/static/{index.html,app.js,style.css}`):** Mevcut `web3d/index.html` ve `web3d/main.js` dosyalarına dokunmadan yüklenen videodan üretilen `sahne3d` hayalet sahnelerini gömülü/tam ekran 3D olarak oynatır.

