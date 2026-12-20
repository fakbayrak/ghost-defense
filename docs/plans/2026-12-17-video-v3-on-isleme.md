# Video girişi V3 — GSR klip ön işleme (plan)

Üst plan: `docs/plans/2026-12-16-video-girisi.md` (V3). Onay: Faruk, 2026-12-17.

## Amaç
GSR kliplerini (etiket ve sn-gamestate tahmini, iki kol AYNI işlemden geçer) kurulum A girdisine çevirmek:
5 s pencere, 10 Hz, hücum soldan sağa, 11 hücum yuvası + top, `gorunur` maskesi. V4 bu çıktıyla hayalet(etiket) ↔ hayalet(video)
kıyaslar. GPU yok.

## Geliştirme / test ayrımı (kalite kuralı)
- Geliştirme klipleri: **021, 022, 023** (Colab 3 klip koşusu). Tüm eşik/yöntem kararları yalnız bunlarda verilir ve V4 öncesi
  dondurulur; diğer 55 klip (Colab hücre 7) yalnız test. Raporda 3 klip ayrı gösterilir veya çıkarılır.

## Adımlar
| # | İş | Durum |
|---|---|---|
| V3.0 | **Eksen doğrulama:** bir klipte etiket konumları + saha çizgisi anotasyonu (kategori 5) mini haritada; y yönü (`34 − y`) ve takım tarafı gözle teyit | bitti 2026-12-17 |
| V3.1 | **İz birleştirme (yalnız tahmin kolu):** kopan `track_id` parçaları aynı takım + rol içinde zaman örtüşmesi yoksa ve uç noktalar arası hız ≤ 8 m/s ise açgözlü birleştirilir (Hungarian, uçtan uca maliyet). Ölçüt: etikete göre iz sayısı (tahmin/etiket 3–4× → hedef ≤1,5×) ve IDF1 benzeri saf oran; eşleşme medyan hatası bozulmamalı | bitti 2026-12-17 |
| V3.2 | **Hücum yönü ve top sahibi:** top yalnız etiketten (sn-gamestate top üretmez → iki kolda da etiket topu, plandaki "yarı video" kolu). Sahip takım: `pencere.top_sahibi_hesapla` mantığıyla (R 1,5 m) etiket konumlarından, pencere çoğunluğu; iki kola aynı sahip/yön verilir (karşılaştırma yalnız oyuncu konum gürültüsünü ölçsün). Yön: kalecilerin x'i (`ev_saga_hucum` mantığı), kaleci görünmüyorsa takım ağırlık merkezi; gerekirse `dondur_180` | bitti 2026-12-17 |
| V3.3 | **Kadraj dışı doldurma:** GSR'de yalnız kadrajdakiler var (karede ~10–15 / 22). Sıra: (a) kısa boşluk ≤1 s doğrusal ara değer, (b) son görülen konum + hız sönümlü öteleme ≤2 s, (c) kalan yuvalar şablon rol ortalaması (PFF şablonu, topa göre kaydırılmış — "topa göre rol ort." baseline'ının mantığı). Doldurulanlar `gorunur=False`. AS3'teki "tahminle doldurma" (PFF ESTIMATED) burada yok; en yakın karşılığı bu. Eşikler yalnız dev kliplerinde | bitti 2026-12-17 |
| V3.4 | **Yuva ataması + pencere:** mevki yok (GSR rolü yalnız oyuncu/kaleci) → mevcut şablon eşleştirmesi (`ghostdef.data.sablon.yuva_haritasi`, PFF şablonu) ile 11 yuva; 30 s klip → 5 s pencereler (adım 1 s), npz ortak formatı (`ortak_formata` alanlarıyla uyumlu) → `data/processed/gsr/{etiket,video}/*.npz` | bitti 2026-12-17 |
| V3.5 | Testler (sentetik: birleştirme, doldurma, yön) + 3 dev klipte özet: görünür oran, doldurulan oran, birleştirme öncesi/sonrası iz sayısı → veri notlarına | bitti 2026-12-17 |
| V3.6 | **Sıçrama süzgeci (video kolu; Faruk onayı 2026-12-17):** gözlenen noktada komşulara göre fiziksel olarak olanaksız hız → nokta atılır, (a) ara değerle doldurulur; eşik yalnız dev kliplerinde. V4'te süzgeçsiz ham satır da raporlanır | bitti 2026-12-17: eşik 12 m/s (25 Hz, çift komşu); aşım %4,1/3,1/5,4 → %0,9/1,7/1,2 (etiket %0,9/0,7/0,3), atılan %14/9/13, eşleşen medyan hata iyileşti; 10 Hz denemesi: aşım yalnız %2,5/2,1/3,0, atılan %3–4 → 25 Hz kaldı (varsayılan) |

## Kabul ölçütleri
- İki kol aynı pencere sayısını ve aynı sahip/yönü üretir; `kontrol()` hız sınırlarını geçer (doldurulan kareler dahil).
- İz birleştirme dev kliplerinde iz sayısını düşürür, eşleşen konum hatasını kötüleştirmez.
- Doldurma oranı raporlanır (eşik yok); V4 sonuçları görünür/doldurulan yuva için ayrı verilir.

## Kapsam dışı
Ayrı top tespiti (sn-gamestate'e eklenmez), video modeli eğitimi, kimlik için forma numarası OCR'ı (ilk sürümde yalnız takım+rol+hareket;
sonuç kötüyse sonra).

## Sahiplik
Kod `deney` agent'ı (`src/ghostdef/data/gsr.py` genişler, yeni `src/ghostdef/data/gsr_on.py`, `scripts/gsr_isle.py`, `tests/test_gsr*.py`).
Kademe 2 ile paralel yürür; ortak dosya yok (Kademe 2 model/üretim tarafı).

## Sonuç (2026-12-17, dev klipleri 021/022/023)
- V3.0 eksen doğru (homografi ile çizgi izdüşümü: y=−34 çizgisine ~10 px; çevrilmiş 900–1240 px). 26/26 pencere iki kolda.
- İz birleştirme: 80/84/59 → 33/35/30 iz (etiket 21); IDF1 0,55/0,62/0,40 → 0,69/0,75/0,43; ≤1,5× hedefi yalnız 023'te.
  Parametreler: pay 2 m, boşluk ≤10 s, vmax 8 m/s.
- Kabul sapması: `kontrol()` hız sınırı video kolunda AŞILIYOR (>12 m/s %3–5; tracker sıçramaları, doldurmadan değil).
- Plan dışı eklenenler (gerekçeli): saha dışı satır temizliği (>10 m), şablon referansı hız sınırı 6 m/s, kalecisiz takıma sentetik
  kaleci, top boşluğu ≤1 s ara değer, pencerede 11'i aşan izlerin kırpılması (en az geçerli kareli). Ayrıntı veri notlarında.
- Karar (Faruk, 2026-12-17): süzgeç 25 Hz / 12 m/s varsayılan kalır (10 Hz aşımı yeterince düşürmedi).
