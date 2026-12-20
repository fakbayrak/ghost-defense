# Tepki veren hücum — Kademe 2: kapalı döngü uzun üretim (plan)

Üst: Ek hedef 1 (öncelik 1, karar 2026-12-16). Kademe 1/1b: `docs/plans/2026-12-10-tepki-veren-hucum.md`,
`docs/plans/2026-12-12-kademe1b-iyilestirme.md`. Onay: Faruk, 2026-12-17.

## Amaç
Bugün her 5 s pencere bağımsız üretiliyor; uzun sahnede pencereler Hann ağırlıklı ortalamayla birleştiriliyor (açık döngü).
Kademe 2'de üretim zamanda **ardışık** ilerler: her yeni pencerenin ilk kısmı bir önceki pencerede *üretilen* oyunculardır
(gerçek değil), top yolu ve topa sahip hücumcular hep gerçek. Böylece üretilen hücum ve hayalet savunma birbirine 5 s'den uzun
süre tepki verir. Sorular: (1) uzun ufukta gerçekçilik korunuyor mu, takım şekli çöküyor/sürükleniyor mu? (2) pencere dikişleri
Hann birleştirmesinden daha mı düzgün? Model tipik tepkiyi öğrenir; gerçekle uzaklık "hata" değil sapma olarak raporlanır.

## Yöntem (önce yeniden eğitim YOK)
- **Zamansal doldurma (inpainting), çıkarımda:** DDIM her adımında x0 katsayı tahmini → yörüngeye çevrilir → örtüşen karelerde
  bir önceki üretimin konumları yazılır → B⁺ ile katsayıya geri izdüşülür (mevcut `saha_kirp` örüntüsünün aynısı; saha izdüşümü
  de aynı döngüde). Yeni seçenek `bilinen=(konum, kare_maskesi)`, varsayılan kapalı → eski sonuçlar birebir aynı kalır.
- **Pencere adımı:** 5 s pencere, adım 3 s (örtüşme 2 s; kurulum B'nin 2 s geçmiş + 3 s gelecek bölmesiyle aynı).
- **Model kolları** (hepsi mevcut ağırlık, kat başına test maçı, tohum 0):
  - **K2-ortak:** `r1b_df_l0.04` (+ saha izdüşümü), maske "savunma + top dışı hücum" → hücum ve savunma birlikte kapalı döngü.
  - **K2-hayalet:** `d3_v`, yalnız savunma kapalı döngü (hücum gerçek) → 3D/Blender'daki uzun hayalet sahnesinin Hann'sız sürümü.
  - **Açık döngü referansı:** aynı modeller, bağımsız pencereler + mevcut Hann birleştirme (`sahne3d_aktar` mantığı).
- **Uzun sahne kümesi:** test maçlarında kesintisiz top-oyunda ≥20 s segmentler, ilk 20 s (Kademe 1 testiyle aynı 7 kat, yerel GPU).
  Sayı az çıkarsa eşik 15 s (sonuçtan önce, segment sayısına bakarak sabitlenir).

## Ölçütler (sonuçlardan önce sabit; ≥5/7 kat kuralı; eşikler gerçek verinin p99,9'u, `gercekcilik.esik`)
- **K2-E1 Dikiş:** pencere sınırı ±0,2 s'deki ivme aşımı oranı kapalı döngüde açık döngüden düşük (≥5/7 kat) ve gerçek
  verideki genel orandan en fazla 2 kat.
- **K2-E2 Ufukta gerçekçilik** (0–5, 5–10, 10–15, 15–20 s dilimleri, üretilen ajanlar): her dilimde ivme aşımı ≤ %20, saha dışı
  ≤ %0,5, çarpışma ≤ 1,5 × gerçek oran.
- **K2-E3 Kararlılık:** takım genişlik/derinlik W1'i (gerçeğe karşı) son dilimde ilk dilimden en fazla +0,25 m kötü; ortalama
  takım alanı çökmez (son dilim / ilk dilim ≥ 0,8).
- **Rapor (hükme girmez):** gerçekten sapma (ADE) dilim dilim — büyümesi beklenir; K2-ortak ile K2-hayalet farkı; Kademe 1b'deki
  pencere ucu hız sıçramasının kapalı döngüde ne olduğu.
- **Hüküm:** E1 + E2 + E3 geçerse "kapalı döngü çalışıyor". E2/E3 kalırsa **Kademe 2b** önerisi (zamansal maskeyle kısa ince ayar,
  `r1b` örüntüsü) — ayrı onayla; bu plana dahil değil.

## Adımlar
| # | İş | GPU | Durum |
|---|---|---|---|
| K2.1 | `HayaletDifuzyon.ornekle(..., bilinen=)` zamansal doldurma + testler (bilinen kareler korunur, `bilinen=None` eski çıktıyla birebir, tohumla tekrar) | yok | bitti 2026-12-17 (`bilinen=None` eskiyle bit düzeyinde aynı, 4 kombinasyon) |
| K2.2 | `scripts/kapali_dongu.py`: uzun segment seçimi, ardışık üretim (iki kol + açık döngü referansı), K=20 örnek | — | bitti 2026-12-17 (eşik 20 s: test maçı başına 26–47 segment) |
| K2.3 | Duman testi 1 kat (J03WOH): süre/bellek, dikişte görsel kontrol (mini harita GIF) | evet | DURDU 2026-12-17: dikiş ±0,2 s ivme aşımı kapalı 0,77/0,71 (ortak/hayalet), açık ≤0,002; genel aşım zamanla %14→%42. Neden: bilinen karelere sert yazım + pencere ucu artefaktının taşınması. Yöntem kararı bitti (sert yazım: dikiş bozuk → Sapma) |
| K2.4 | 7 kat değerlendirme → `outputs/sonuclar/kademe2_*.csv/png`, hüküm | evet | bitti (B2, hüküm: kaldı) |
| K2.5 | Demo: bir uzun sahne `sahne3d` JSON'u (yeni dosya; mevcut demolar yalnız eklemeli değişir) + mini harita GIF | yok | bitti (`J03WOH_seg27_kademe2.json`; GIF yok) |
| K2.6 | Notlar (`deney_notlari.md`), takvim, CLAUDE.md, bu planın durumu | yok | bitti 2026-12-17. **Kademe 2 kapandı (kaldı); 2b (eğitimsiz çarpışma itmesi + şekil çekimi) yapılmayacak, gelecek çalışma — Faruk kararı 2026-12-20 (önceki: 2026-12-17 erteleme)** |

## Kaynak ve süre
Yalnız çıkarım, yerel RTX 5070 (aynı anda tek GPU işi; V3 CPU'da, Colab ayrı makine → çakışma yok). Tahmin: K2.4 birkaç saat
(segment sayısı × pencere × K 20 × S 5); K2.3 kesinleştirir. Colab/ücretli çağrı yok.

## Sahiplik
`deney` agent'ı: `src/ghostdef/modeller/difuzyon.py` (yalnız ekleme), `scripts/kapali_dongu.py`, `tests/test_kapali_dongu.py`.
V3 ile ortak dosya yok.

## Kapsam dışı
Yeniden eğitim (Kademe 2b ayrı onay), B kurulumu, Kademe 3 (pas kararlarının değişmesi), Metrica, çoklu tohum.

## Sapma (Faruk onayı 2026-12-17, K2.3 duman sonrası)
- **Yöntem:** bilinen karelere sert yazım bırakılır. Adaylar (doğrulama maçlarında seçilir, test maçları yalnız son ölçüm):
  bilinen konum DDIM x0 adımında yalnız yönlendirme (çıktıya yapıştırılmaz) + örtüşmede eski/yeni üretim yumuşak geçişle
  karıştırılır; pencere ucundaki bozuk kareler sonraki pencereye taşınmaz. Tutmazsa Kademe 2b (ayrı onay).
- **K2-E1 düzeltmesi:** "gerçek verideki genel orandan en fazla 2 kat" tanımı hatalıydı (eşik gerçek p99,9 → gerçek oran ~%0,1).
  Yeni: dikiş ±0,2 s ivme aşımı ≤ 2 × aynı koşunun dikiş dışı aşımı, **ve** kapalı döngü açık döngüden düşük (≥5/7 kat).
  Not: duman koşusu bir test katında (J03WOH) yapıldı; raporda belirtilir.
- GSR süzgeci 25 Hz / 12 m/s varsayılan (Faruk, 2026-12-17).

- **Sonuç (2026-12-17):** seçim doğrulamada B2 (E1a hiçbir adayda sağlanmadı); test hükmü kaldı (E1 kapalı<açık 0/7, ortak E2 ivme/E3 genişlik-derinlik, hayalet E2 çarpışma/E3 derinlik). Ayrıntı `docs/deney_notlari.md` → Kademe 2. Kademe 2b ayrı onay.
