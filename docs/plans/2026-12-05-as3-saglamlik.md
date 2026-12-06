# AS3 — Sağlamlık: yayın kamerası maskesi ve konum gürültüsü (10. hafta)

Durum: ONAYLANDI (2026-12-05); BİTTİ (2026-12-05) + ek koşul Savitzky–Golay (B geçmişi, onaylı). Yalnız değerlendirme, eğitim yok; tüm modeller yerelde RTX 5070'te, temiz ve
bozuk koşullar aynı koşuda (cihaz etkisi ölçülü ≤0,001 m; "değerlendirme tek cihazda" kuralı).

## Soru
Videodan çıkarılan gibi eksik (kadraj dışı) ve gürültülü konumlarla hayalet savunma ne kadar kötüleşiyor; hangi
model daha sağlam; PFF ön eğitimi (gürültülü yayın verisi) sağlamlık kazandırıyor mu?

## Bozulmalar (yalnız GİRİŞ; hedef = temiz IDSSE savunması)
Girişte bozulanlar: hücum oyuncuları (A ve B), B'de ayrıca savunmanın 2 s geçmişi. Top bozulmaz (360'ta top
karelerin %95'inde kadrajda; top gürültüsü ayrı soru, kapsam dışı).
1. **Kamera maskesi (K):** `kamera_alanlari.npz` (200 bin gerçek 360 poligonu). Pencere başına kütüphaneden bir
   poligon çekilir (topu içerenlerden), topa göre göreli biçimi saklanır ve her karede topla birlikte taşınır
   (kamera topu izler; kütüphanede poligon merkezi topa göre medyan +0,1/+1,1 m). Kamera tarafı (PFF'de y≈0)
   pencerenin mutlak yönüne göre ayarlanır: pencere 180° döndürülmüşse poligon da döndürülür (bilgi npz'de
   yoksa veri hattına bayrak eklenir). Kadraj dışındaki oyuncu iki biçimde:
   - **K-gizle:** maske kanalı 0 (model "oyuncu yok" görür; değişken oyuncu sayısı yolu).
   - **K-tahmin:** konum kalır ama ESTIMATED düzeyi gürültü (aşağıdaki OU, σ 4,3 m ölçeği) eklenir — PFF'nin
     kadraj dışı tahmin doldurmasının taklidi; maske kanalı 1.
2. **Konum gürültüsü (G):** zamana bağlı Ornstein–Uhlenbeck, eksen başına, durağan std σ.
   Kalibrasyon PFF–360'tan: VISIBLE medyan 2,5 m (kayma düzeltilmiş) → σ = 2,5 / 1,177 ≈ 2,1 m.
   Şiddet basamakları σ × {0,25; 0,5; 1; 2}. Zaman sabiti τ 360'tan ölçülemiyor → ana τ = 1 s, duyarlılık
   τ ∈ {0,2; 5} s yalnız σ×1'de. Ek: +1,5 m y sabit kayması (PFF–360 bulgusu) σ×1 ile birlikte bir koşul.
3. **K + G:** gerçekçi yayın senaryosu (K-tahmin + G σ×1, τ 1 s) — ana sonuç satırı.

Gürültü ve maske CPU'da sabit tohumla, pencere başına bir kez üretilir → her model birebir aynı bozuk girdiyi
görür. Üretken modellerde örnekleme tohumu temiz ve bozuk koşulda aynı.

## Modeller (L4'te eğitilmiş, `outputs/modeller/ayar/`; IDSSE 7 kat, kendi test maçı)
Baseline: topa göre rol ortalaması (A), sabit hız (B). LSTM (A/B, 3 tohum), Transformer a3 (A) / a0 (B)
(3 tohum), pürüzsüz Transformer (A, tohum 0), CVAE (A/B, 3 tohum), transfer A-ref 5 / C-og 5 / D 5 (A, 3 tohum).
Difüzyon (d3) gelince aynı betiğe bir satırla eklenir. `sifir_atis.py`'nin model listesi ve döngüsü yeniden
kullanılır (yeni bir değerlendirme yolu yazılmaz).

## Metrikler ve yorum kuralı (sonuçtan önce sabit)
- Deterministik: ADE (son 3 s). Üretken: minSADE₂₀, ortADE, APD. Düşüş Δ = bozuk − temiz, aynı (tohum, kat).
- "X, Y'den daha sağlam": Δ_Y − Δ_X ≥ 0,05 m ve ≥15/21 (tohum × kat) çiftte aynı yön. Tek tohumlu modellerde
  ≥5/7 kat.
- Transfer sorusu (ana hipotez): C-og 5 vs A-ref 5, K + G'de. Olumluysa "PFF ön eğitimi sağlamlık da kazandırıyor".
- Bozulma eğrisi: Δ'nın σ'ya göre eğrisi model başına (şekil `outputs/sonuclar/saglamlik.png`).

## Adımlar
1. `ghostdef.saglamlik`: OU üreteci, poligondan kare başına maske, `boz(yigin, kosul, tohum)`; testler (OU durağan
   std ve oto-korelasyon, maske topu içerir, aynı tohum → aynı çıktı, hedef değişmez).
2. Döndürme bayrağı npz'de yok (denetlendi): segment başına `period` + `seg_hucum_takim` + `ev_saga_hucum` (ham
   meta) ile yan tabloya hesaplanır, npz yeniden üretilmez. IDSSE'nin ana kamera tarafı (y=0 mı 68 mi) belgelerden
   doğrulanamazsa poligon pencere başına %50 y'de yansıtılır (sınırlılık olarak raporlanır).
3. `scripts/saglamlik.py` (sifir_atis döngüsü + koşul ekseni, `--devam`) → `outputs/sonuclar/saglamlik.csv`.
4. Duman testi (1 kat, 1 model), süre ölçümü; sonra tam koşu (yerelde, arka planda).
5. Özet tablo + şekil; notlar, takvim (satır 36), CLAUDE.md.

## Kapsam dışı (sonraki işler)
Gürültüyle eğitim (augmentation) — sonuç "ciddi kötüleşme" çıkarsa ayrı plan. Top gürültüsü. Gerçek video girişi
(Ek hedef 4, 14. hafta; bu deney onun simülasyonu).
