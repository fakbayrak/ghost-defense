# Metrica ve StatsBomb 360 entegrasyonu planı

Tarih: 2026-11-05 · Durum: onaylandı (2026-11-05)
Dayanak: `docs/veri_notlari.md` → "Metrica örnek verisi" ve "StatsBomb Open Data 360" (2026-11-04 ölçümleri).

## Amaç
Üç bağımsız iş paketi; hiçbiri eğitim verisini değiştirmez:
- **P1 — PFF–StatsBomb 360 konum karşılaştırması (ZORUNLU).** Aynı 64 WC 2022 maçında PFF konumlarını
  bağımsız bir ölçümle karşılaştırmak; özellikle PFF'nin ESTIMATED (tahminle doldurulmuş) konumlarının
  hatasını ölçmek.
- **P2 — Gerçek yayın kamerası alanı kütüphanesi.** 360 `visible_area` poligonları → AS3'te (3. araştırma
  sorusu) IDSSE'ye uygulanacak gerçekçi kamera maskeleri.
- **P3 — Metrica sıfır atış testi.** IDSSE (ve sonra PFF→IDSSE) modellerini, hiç eğitimde görmedikleri üçüncü
  bir sağlayıcı/ligde ince ayarsız test etmek.

## Takvim
Takvime göre 1 hafta öndeyiz (Transformer 6. haftada). Yerleşim:
- **5–6. hafta:** StatsBomb indirme + okuyucu, P1, P2'nin kütüphane kısmı. P1, PFF ön eğitimindeki
  görünürlük eşiği ve maskeli kayıp kararlarına veri sağlar → ön eğitim hattından (6. hafta) önce bitmeli.
- **7–8. hafta:** Metrica okuyucusu + P3 (Transformer'ın ilk karşılaştırma tablosuna Metrica sütunu).
- **10. hafta:** P2 kütüphanesinin AS3'te kullanımı (AS3'ün kendi planında).
- `docs/Proje_Takvimi.xlsx`: eski "Metrica ve StatsBomb (360) okuyucuları" satırı bu üç satıra bölünür
  (eski satır notla kapatılır); AS3 satırının görev metnine "gerçek 360 kamera alanları" eklenir.

## Kararlar
1. **StatsBomb'u kloppy ile oku** (`kloppy.statsbomb.load(event, lineup, three_sixty)`). StatsBomb'un
   120×80 koordinatları doğrusal değil (ceza sahası çizgileri sabitlenmiş standart saha) → doğrusal
   ölçekleme yerine kloppy'nin dönüşümüyle 105×68 m'ye. Ham JSON yalnız denetim için.
2. **360 kareleri olay takımının bakışında** (hücum soldan sağa). PFF mutlak koordinatta → kare başına olay
   takımı + PFF'nin dönem yönünden mutlak koordinata çevir. Karşılaştırma mutlak koordinatta.
3. **Maç eşleme:** tarih + ev/deplasman takımı (PFF meta ↔ SB `matches/43/106.json`); 64/64 eşleşme
   beklenir, eşleşmeyen varsa durur.
4. **Zaman hizalama veriden:** PFF ve SB saatleri farklı başlangıçlı olabilir. Her maç/dönem için kayma
   δ ∈ [−10, +10] s (0,1 s adım) taranır; ölçüt = SB noktaları ile aynı takımdan PFF oyuncuları arasında
   Macar eşleşmesinin medyan uzaklığı, yalnız PFF'de VISIBLE oyuncular üzerinden (döngüsel olmasın diye
   ESTIMATED'ler hizalamaya girmez). Seçilen δ ve eğri keskinliği rapora; δ belirsizse (düz eğri) maç işaretlenir.
5. **Kimlik:** 360'ta kimlik yok → her karede SB noktaları, `teammate` bayrağına göre ilgili takımın PFF
   oyuncularına Macar ile atanır (uzaklık maliyeti, eşik 10 m; eşik üstü = eşleşmedi, ayrıca sayılır).
   Aktör (`actor`) ve kaleci (`keeper`) bayrakları ayrıca kontrol: aktör PFF'de topa en yakın oyuncu mu?
6. **Ölçütler (P1):** eşleşen her (SB, PFF) çifti için uzaklık; PFF görünürlüğüne göre (VISIBLE / ESTIMATED),
   topa uzaklık kovalarına göre (<15, 15–30, >30 m), maça göre. Ayrıca:
   (a) PFF VISIBLE olup SB `visible_area` dışında kalan oran, (b) SB karesinde olup PFF'de ESTIMATED olan oran
   (iki sağlayıcının kamera tutarlılığı). PFF'nin yumuşatılmış konumu esas; ham konum ek sütun.
   **Not:** SB de yayından çıkarılmış ölçüm → sonuç "iki gürültülü ölçümün farkı"; VISIBLE farkı alt sınır
   (iki kaynağın ortak gürültü tabanı), ESTIMATED farkının bunun üstündeki kısmı PFF tahmin hatası.
7. **P1 çıktısının kullanımı:** ESTIMATED hata dağılımı → (i) ön eğitimde görünürlük eşiği / maskeli kayıp
   kararına gerekçe, (ii) AS3'teki zaman bağıntılı (OU) gürültünün büyüklüğünü uydurmak yerine buradan kalibre etmek.
8. **Kamera alanı kütüphanesi (P2):** WC 2022'nin tüm 360 karelerinden metrik poligonlar + bağlam (maç,
   dönem, zaman, olay türü, top konumu, olay takımı). Mutlak koordinatta saklanır. Kütüphane özet istatistikleri:
   alan dağılımı, topun poligon içinde olma oranı, ardışık kareler arası değişim. Kontrol: SB'de savunmacının
   kadrajda olma olasılığı – topa uzaklık eğrisi PFF'nin görünürlük eğrisiyle (<15 m %79–94, >30 m %16–43)
   karşılaştırılır. Diğer 360 turnuvaları (Euro 2020/2024, Bundesliga 23/24…) şimdilik alınmaz; gerekirse ek.
9. **Metrica okuyucusu (P3):** `ghostdef.data.metrica.yukle(mac_id) -> HamMac`, maç kimlikleri
   `metrica_1..3`. Oyun 1–2 kloppy `load_tracking_csv`, Oyun 3 `load_tracking_epts`. Koordinat: (0,0) sol üst
   → y ters çevrilir; 105×68 m.
   - **Top z yok → 0** (IDSSE/PFF'de medyan 0,06–0,14 m). Kontrol deneyi: aynı modeller IDSSE testinde
     top z = 0 ile de koşulur → Metrica'daki düşüşün ne kadarının z eksikliğinden geldiği ayrılır.
   - **Ölü top:** olaylardan (BALL OUT → bir sonraki SET PIECE başlangıcına kadar ölü) + top NaN ise ölü.
     İki kuralın uyumu raporlanır. **Sahiplik:** topla yapılan son olayın takımı (PASS, CARRY, SHOT,
     RECOVERY, SET PIECE); BALL LOST / CHALLENGE sahipliği değiştirmez, sonraki olay belirler.
   - Pozisyon kodu yok → `rol` = "?"; şablon yuvaları kaleciyi konumdan bulur (mevcut davranış).
   - Kadraj dışı oyuncular tahminle mi dolduruluyor, belgede yok → `gorunur` = None (IDSSE gibi); açık soru
     olarak notlara.
10. **Sıfır atış protokolü (P3):** Metrica hiçbir eğitim/doğrulama/şablon öğrenmesine girmez. IDSSE'nin 7 kat
    modelinin her biri (kendi kat şablonuyla) 3 Metrica maçında test edilir → 7 modelin ortalaması ± std.
    Baseline'lar da aynı (topa göre rol ort., sabit hız). Sonuç `outputs/sonuclar/*_metrica.csv`;
    `sonuc_tablosu.py`'ye Metrica sütunu.

## Adımlar
1. `scripts/veri_statsbomb_indir.py`: WC 2022 için `events/`, `lineups/`, `three-sixty/` (64 maç) →
   `data/raw/statsbomb/`. Var olan dosya atlanır.
2. `src/ghostdef/data/statsbomb.py`: kloppy ile yükleme; 360 karelerini tabloya çevirme (kare kimliği, zaman,
   olay türü, olay takımı, nokta konumları + bayraklar, poligon), mutlak koordinata çevirme.
3. `src/ghostdef/data/pff_sb.py`: maç eşleme, zaman kayması tarama, Macar
   eşleme, ölçütler. `scripts/pff_sb_karsilastir.py` → `outputs/sonuclar/pff_sb360.csv` (maç başına) +
   `outputs/sonuclar/pff_sb360_ozet.csv` + şekil (hata – topa uzaklık, VISIBLE/ESTIMATED).
4. `scripts/kamera_alanlari.py` → `data/processed/statsbomb/kamera_alanlari.npz` + özet istatistik ve şekil.
5. `src/ghostdef/data/metrica.py` + `veri_isle.py --kaynak metrica` → `data/processed/metrica/*.npz`
   (kontrol raporu dahil); mini harita bir Metrica maçı.
6. Sıfır atış: `baseline_degerlendir.py` ve `lstm_egit.py`'ye (ya da ortak bir değerlendirme betiğine)
   `--test-kaynak metrica`; kaydedilmiş kat modelleri yeniden eğitilmeden yüklenir. IDSSE top z = 0 kontrolü.
7. Testler: `tests/test_statsbomb.py` (sentetik 360 karesi: yön çevirme, poligon alanı), `tests/test_pff_sb.py`
   (bilinen kaymayla üretilmiş sentetik veri → δ geri bulunur; Macar eşleşme), `tests/test_metrica.py`
   (koordinat ters çevirme, ölü top / sahiplik kuralları). Mevcut testler geçmeli.
8. Kapanış: `docs/veri_notlari.md` (StatsBomb + Metrica işlenmiş veri), `docs/deney_notlari.md` (P1 ve P3
   sonuçları), `CLAUDE.md`, takvim satırları.

## Başarı ölçütleri
- P1: 64/64 maç eşleşti; δ maçların ≥%90'ında keskin; VISIBLE medyan farkı birkaç metreyi geçmiyor
  (geçerse hizalama/koordinat hatası aranır, sonuç yorumlanmaz). Çıktı: ESTIMATED – VISIBLE fark dağılımı.
- P2: kütüphane ≥150 bin poligon (64 maç × ~2,5–3 bin kare), topun poligon içinde olma oranı raporlandı.
- P3: Metrica 3 maç işlendi, akıl sağlığı IDSSE düzeyinde (hız p99,9 ≈8 m/s); en az baseline'lar + LSTM
  için Metrica sütunu. Transformer ve sonrası Metrica'da otomatik raporlanır.

## Kapsam dışı
360 ile model eğitimi; StatsBomb olay verisinin pas modeli için işlenmesi (11. hafta); diğer 360 turnuvaları;
AS3 maskeleme deneyinin kendisi (10. hafta planı); Metrica olaylarıyla pas modeli.

## Uygulama notları (2026-11-05: P1 ve P2 bitti)
- **Sapma (karar 1):** 360 dosyaları kloppy'nin olay okuyucusuyla değil ham JSON'dan okundu; kloppy `visible_area`'yı
  dönüştürmüyor. Koordinat dönüşümü yine kloppy'nin (bölge eşlemesi, kloppy ile fark 1e-14 m).
- **Ek (P1):** kimliği kesin kaleci alt ölçütü (Macar yanlılığından bağımsız); maç başına sabit kayma vektörü
  ve kayma düzeltilmiş fark (y'de +1,5 m sistematik fark çıktı); PFF hızı ve ham konum sütunları; PFF görünür ×
  SB alanında sayaçları (P2 doğrulaması için, ayrı koşu gerekmesin diye P1'e eklendi).
- **Bulunan veri hatası (plan dışı düzeltme):** PFF 10506 ve 10517 uzatmalarında takım listeleri ters → bu dönemler
  PFF okuyucusunda dışlandı, iki maç yeniden işlendi (−33 dk). Ayrıntı `docs/veri_notlari.md`.
- **Sınırlılık (karar 7'yi daraltıyor):** SB yalnız kadrajdaki oyuncuları içerdiğinden kadraj dışı ESTIMATED hatası
  ölçülemiyor; ölçülen ESTIMATED farkı (4,5 m) kadraj kenarı için. OU gürültüsünün zaman bağıntısı da 360'tan
  ölçülemiyor (kimlik yok); yalnız büyüklük kalibre edilir.
- Başarı ölçütleri: P1 64/64 maç, δ tüm dönemlerde keskin (≥1,33), VISIBLE medyan 2,8 m ✓; P2 200 bin poligon ✓.
- Sonuçlar `docs/deney_notlari.md`. P3 (Metrica) 7–8. haftada.

## Riskler
- **Zaman hizalama:** PFF ve SB saatleri arasında sabit olmayan kayma (yayın kesintisi, VAR) olabilir →
  dönem başına tek δ yetmezse 5 dakikalık dilimlerde δ; yine olmazsa olay eşleşmesiyle (pas anları) hizalama.
- **SB'nin kendi hatası bilinmiyor** → mutlak "PFF hatası" iddia edilmez; yalnız fark ve VISIBLE/ESTIMATED
  karşıtlığı raporlanır.
- **StatsBomb lisansı:** yayında StatsBomb logosu ve atıf; P1/P2 şekillerine logo eklenmesi unutulmamalı.
- **Metrica:** 3 maç, anonim; lig/sezon bilinmiyor → genelleme iddiası temkinli ("üçüncü sağlayıcı").
  Top z = 0 dağılım kayması; kontrol deneyi bunu ayırmak için.
- **Disk/zaman:** WC 2022 360 + olaylar ≈0,5 GB tahmini; Metrica işleme dakikalar.
