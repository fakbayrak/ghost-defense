# Tepki veren hücum — Ek hedef 1, Kademe 1: ortak üretim (2026-12-10, onaylı)

Takvim satır 38 (11. hafta, model) ve 41 (12. hafta, değerlendirme). Taslak 6.6.

## Amaç
Difüzyon (`HayaletDifuzyon`, d3_v A ayarları) savunmayı **ve** top dışındaki hücum oyuncularını birlikte üretsin; top yolu ve
topa sahip hücumcular gerçek veriden sabit, pas kararları değişmez. Maskeli üretim (Capellera vd. 2025/2026): eğitimde
rastgele maskeler; çıkarımda "yalnız savunma" maskesi bugünkü A hayaletini verir (mevcut sonuçlarla kıyaslanabilir).
Model ideal değil **tipik** tepkiyi öğrenir; karşı-olgusal senaryonun gerçek karşılığı yok → doğruluk değil tutarlılık + gerçekçilik.

## Kararlar (2026-12-10, Faruk)
- **Topa sahip = izden temas:** pencerede, karede topa en yakın hücumcu olup ≤1,5 m'de ≥3 ardışık kare (0,3 s) kalan her
  hücumcu pencere boyunca sabit (pasçı ve alıcı dahil). Ölçüm (IDSSE ilk 3 maç, PFF ilk 3 maç): pencere başına ort. 1,6–1,9
  sabit hücumcu, %1–2 pencerede hiç yok (bu pencereler dahil; yalnız top verilir). Aynı kural IDSSE/PFF/Metrica.
  **Sapma (2026-12-11, onaylı): K 3 → 1** (R 1,5 m, tek kare yeter). J03WMX olay kontrolü: DFL ham olay damgaları temastan
  medyan ~1,1 s geç (dağınık, −2,7…+0,2 s) → katı oran düşük; K 1 katı %84,8 / temas karesine düzeltilmiş %97,5 (K 3: %77,5 /
  %90,1), pencere başına 2,07 sabit, %0,3 boş. Betik `scripts/top_sahibi_olay_kontrol.py`.
- **Kurulum yalnız A** (5 s'nin tamamı üretilir).
- **1 tohum × 7 kat** (L4). Kurallar ≥5/7 kat. Sonuç iyiyse 2 tohum sonradan eklenebilir.
- **Epoch seçimi (2026-12-11, inceleme sonrası):** ortak modellerde doğrulama sabit "savunma + tüm top dışı hücum" maskesiyle,
  üretilen tüm oyuncuların hatası (d3_v/a3 seçim metriğinin ortak karşılığı); yalnız-savunma seçimi hücumu yarım bırakabilirdi.
- **Sapma (2026-12-11, onaylı): r1 cihazlara bölündü** (hız). L4: J03WN1, J03WOY, J03WQQ, J03WR9 (`--asama r1 --kat …`, 8 iş,
  E1 referansı mevcut L4 d3_v). Yerel RTX 5070: J03WOH, J03WPY, J03WMX (`--asama r1y`, 9 iş: r1_df + r1_tr + aynı cihazda d3_v
  referansı `r1_ref`). Kurallar kat başına eşli → her kat kendi cihazında; 7 kat ortalaması iki cihazı karıştırır (notlarda belirtilir).
- **Kıyas:** maske kıyası + **deterministik ortak Transformer** (aynı maskeler, `puruzsuz` çıkış, Transformer A ayarları lr 1e-4).

## Tasarım
1. **Üretim maskesi** `uret` [B,22] (0–10 hücum, 11–21 savunma). Verilen ajan: gerçek yörünge (mevcut jeton özellikleri).
   Üretilen ajan: gürültülü yörünge, yeni "üretilen" biti; gerçek konumu hiçbir yoldan girmez. Top ve topa sahipler hep verilir.
2. **Eğitim maskeleri** (örnek başına): yalnız savunma %30 · savunma + tüm top dışı hücum %30 · yalnız top dışı hücum (savunma
   verilir) %20 · savunma + top dışı hücumun rastgele alt kümesi (her biri p = 0,5) %20. Kayıp yalnız üretilen ajanlarda.
3. **Difüzyon:** hücum artıkları da B-spline katsayı uzayında, taban saha ortası, ÖLÇEK 0,2 (A ile aynı). DDIM S = 5, K = 20.
4. **Deterministik ortak Transformer:** aynı maskeler, üretilen ajanlara `puruzsuz` çıkış; kayıp aynı.
5. Mevcut modeller ve CSV'ler değişmez (yeni seçenek `ortak=True`, varsayılan kapalı; eski d3_v ağırlıkları yüklenebilir kalır).

## Değerlendirme ölçütleri (12. hafta; sonuçlardan önce sabit, test kümesi, 7 kat, tümü yerel GPU)
- **E1 Hayalet eşitliği** (yalnız savunma maskesi vs d3_v tohum 0): ortADE farkı ≤ +0,05 m (7 kat ort.) **ve** genişlik ile
  derinlik W1'i d3_v değeri + 0,25 m'yi aşmaz. Aşarsa ortak model hayalet için kullanılmaz (d3_v kalır), Kademe 1 yine raporlanır.
- **E2 Savunmayı kullanma (tutarlılık):** yalnız top dışı hücum maskesinde (gerçek savunma verili) hücum ortADE'si, savunma da
  üretilince olan hücum ortADE'sinden ≥0,10 m düşük, ≥5/7 katta; ve hücuma uyarlanmış topa göre rol ortalamasından ≥5/7 katta
  düşük. Deterministik ortak Transformer'ın ADE'si raporlanır (deterministik ADE'de beklenen önde; hükme girmez).
- **E3 Gerçekçilik** (savunma + top dışı hücum maskesi, üretilen hücumcular; eşikler gerçek hücumun p99,9'u, `gercekcilik.esik`):
  ivme aşımı ≤ %20; çarpışma oranı (CARPISMA_M 1,0 m, üretilen ↔ tüm oyuncular) ≤ 1,5 × gerçek oran; saha dışı ≤ %0,5.
  AS1 karşılığı: hücum genişlik **ve** derinlik W1'inde difüzyon deterministik ortak Transformer'dan ≥5/7 katta iyi →
  "ortak üretimde de üretken daha gerçekçi" (destekleniyor / biri tutarsa kısmi / desteklenmiyor).
- **E4 Boşluk testi** (yalnız top dışı hücum maskesi; top rakip yarısında, x > 52,5 m olan test pencereleri): son hattaki
  (en geride 4 savunmacı) topa en yakın savunmacı pencere boyunca 8 m yana, topun tersine kaydırılır; boşluk noktası = onun
  gerçek son-kare konumu. Aynı gürültü tohumuyla kaydırmasız ve kaydırmalı üretim; Δ = boşluk noktasına en yakın üretilen
  hücumcunun son-kare uzaklığı (K = 20 ortalaması), kaydırmalı − kaydırmasız. Kontrol: aynı kaydırma topa en uzak savunmacıya.
  **Destekleniyor:** Δ medyanı ≤ −0,5 m ve Δ < 0 ≥5/7 katta **ve** Δ_test < Δ_kontrol ≥5/7 katta; biri tutarsa kısmi.
  Deterministik ortak Transformer da aynı testten geçer (rapor).
- **E5 Nitel:** 3 seçilmiş pozisyon (en kolay/orta/en zor maçtan birer) + 1 boşluk testi örneği mini harita GIF'i
  (`hayalet_harita.py --ortak`): gerçek hücum soluk, üretilen hücum ve hayalet savunma ayrı renk.
- **Kademe 1 hükmü:** E1 + E2 + E3 (ivme, çarpışma, saha dışı) geçerse "ortak üretim çalışıyor"; E4 ve AS1 karşılığı ayrı hüküm.

## Adımlar
1. **Temas kuralı** `ghostdef.data.pencere` (`top_sahibi` [22] bool, pencere yığınına) + test. IDSSE 1 maçta (J03WMX) DFL
   olay tutarlılığı: oyunculu sahiplik olaylarının (pas, şut, top kazanma) oyuncusu o anı içeren pencerenin sabit kümesinde mi;
   hedef ≥%85. Altındaysa sayıyı getiririm, R/K'yi birlikte seçeriz (olay–iz eşlemesi yalnız bu kontrol için, hatta girmez).
2. **Model:** `HayaletDifuzyon(ortak=True)` + `HayaletTransformer(ortak=True)` + maske örnekleyici; testler (yalnız savunma
   maskesinde eski davranışla aynı şekil/kayıp, üretilen ajanın gerçek konumu sızmıyor, topa sahip hep verili, tohumla tekrar).
3. **Yerel duman testi:** 1 kat (J03WMX), ortak difüzyon 3 epoch + ortak Transformer 3 epoch; epoch süresi ve bellek → L4
   tahmini. Arka planda, günlük `outputs/ayar_gunluk/`, `--devam` ile durdurulabilir; yerelde aynı anda tek GPU koşusu.
4. **L4:** `ayar_turu.py --asama r1` (ortak difüzyon + ortak Transformer, A, tohum 0, 7 kat = 14 iş; epoch/sabır d3_v ve
   a3-`puruzsuz` ile aynı), defter `notebooks/colab_ortak.ipynb` (`colab_difuzyon.ipynb` örüntüsü). Kıyaslanan koşular L4.
   Tahmin: d3_v A kat başına 3,9 L4 saati × 1,3–1,5 → ortak difüzyon ~35–40 saat + Transformer ~10 saat (duman testi kesinleştirir).
5. **12. hafta:** `scripts/tepki_degerlendir.py` (E1–E4, CSV + şekil `outputs/sonuclar/tepki_*`), `hayalet_harita.py --ortak` (E5).
6. Notlar (`docs/deney_notlari.md`), takvim satır 38/41, `CLAUDE.md`; her adım sonunda bu planın durumu.

## Durum
- [x] 1 Temas kuralı + olay tutarlılığı (2026-12-11; K 1, kayma tanısı veri notlarında)
- [x] 2 Model + testler (2026-12-11; tests/test_ortak.py, 129 test geçti)
- [x] 3 Yerel duman + süre (2026-12-11; epoch süresi ≈ d3_v → L4 r1 tahmini 34–49 saat)
- [x] 4 r1 eğitimi (2026-12-12): L4 4 kat (J03WN1, J03WOY, J03WQQ, J03WR9) bitti; yerel 3 kat (J03WOH, J03WPY, J03WMX) bitti; yerelde 4 katın tekrarı + `r1_ref` sürüyor (12 işten 8). E1 ön bakış (ortADE r1_df − aynı cihaz ref, eşik ≤ +0,05): L4 +0,14/−0,05/−0,06/+0,20; yerel +0,08/−0,06/−0,08; 7 kat ort. ≈ +0,02, 4/7 kat eşikte; erken epoch seçimi inceleniyor
- [x] 5 Değerlendirme (12. hafta, 2026-12-12). Onaylı sıra (2026-12-12, yerel r1 12/12 bitince): (a) 7 kat kesin E1 tablosu, iki cihaz
  ayrı (L4: r1_df_L4 − d3_v L4; yerel: r1_df − r1_ref) + J03WN1 cihazlar arası fark (+0,14 / +0,02 → kat başı gürültü ~0,1 m;
  hüküm kat ortalamasıyla); (b) sabır sınaması: r1_tr J03WPY, J03WQQ yerelde sabır 16 + en az 40 epoch (adil kıyas için aynı
  kuralla referans Transformer da, ya da farkı E1 notunda belirt); düzelme varsa kural tüm ortak modellere; (c) E2–E5
  (`tepki_degerlendir.py`, `hayalet_harita.py --ortak`), hücumcu kalitesi referansla (sabit hız vb.). Yerelde tek GPU koşusu;
  arada 3D fps ölçümü (GPU boşken).
  - (a) bitti 2026-12-12: `outputs/sonuclar/r1_E1.csv` — yerel 7 kat r1_df − r1_ref ort. −0,01 (5/7 eşikte); L4 4 kat +0,06
    (2/4); aynı katta cihazlar arası fark −0,27…+0,13 → hüküm yerel 7 kat ortalamasıyla (E1 geçti).
  - (b) bitti 2026-12-12: `en_az_epoch` (egitim.py) + `ayar_turu.py --asama r1s`; r1_tr_s16 (sabır 16, en az 40) vs ref_s16
    (ortak olmayan `puruzsuz`, aynı kural), 7 kat yerel: r1_tr ort. −0,20 m iyileşti; E1 Transformer ort. +0,03 (3/7 eşikte,
    3 kat +0,05–0,06 sınırda) → `outputs/sonuclar/r1_E1_transformer_s16.csv`. Karar (Faruk, 2026-12-12): r1_df YENİDEN
    EĞİTİLMEZ (E1 geçiyor; erken seçim yalnız L4 J03WN1); raporda "yeni sabır kuralı yalnız Transformer'a" notu.
  - 3D fps bitti (GPU boşken ~144 fps vsync tavanı, kod değişmedi; bkz. 3D v2 planı adım 5).
  - (c) bitti 2026-12-12: `scripts/tepki_degerlendir.py` → `outputs/sonuclar/tepki_*.csv`, `tepki_hukum.csv`, `tepki_ozet.png`;
    E5 `hayalet_harita.py --ortak [--bosluk]` → `outputs/mini_harita/*_ortak.gif`, `J03WOH_bosluk_*.gif`. **Kademe 1 KALDI**
    (E1 genişlik W1 +0,35 m, E3 ivme %20,1, saha dışı %1,54) → hayalet için d3_v kalır. E2 geçti, E4 kısmi, AS1 karşılığı kısmi.
    Ayrıntı ve E4 tanım netleştirmeleri `docs/deney_notlari.md`.
- [x] 6 Notlar, takvim, CLAUDE.md (2026-12-12)

## Kapsam dışı
B kurulumu, Kademe 2 (kapalı döngü), Kademe 3 (pas kararlarının değişmesi), PFF ön eğitimli ortak model, Metrica'da ortak
üretim (zaman kalırsa E1–E3 sıfır atış), 3 tohum (sonuç iyiyse ek).
