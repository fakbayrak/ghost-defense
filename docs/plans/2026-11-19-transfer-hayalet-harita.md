# Transfer deneyi (A–D) + mini haritaya hayalet katmanı — hafta 7–8

Tarih: 2026-11-19 · Durum: tamamlandı (2026-11-20); plandan sapma yok
Takvim satırları: "Transfer koşulları A–D kurulumu" (8), "İnce ayar 1/3/6 maç" (9–10, öne alındı),
"Mini haritaya hayalet katmanı" (7). Dayanak: taslak 6.4, `2026-11-05-transformer-onegitim.md` (Bölüm Ö, karar 5).

## Bölüm 1 — Transfer deneyi (AS2), kurulum A (hayalet)
Test her koşulda IDSSE 7 kat (bir-maçı-dışarıda-bırak; önceki sonuçlarla aynı katlar). Tüm koşullarda **aynı PFF
şablonu** (`outputs/modeller/onegitim/A_esik0.pt` içindeki) → koşullar arasında tek fark veri.

| Koşul | Eğitim | Not |
|---|---|---|
| A | Yalnız IDSSE | PFF şablonuyla yeniden koşulur (eski: kat başına IDSSE şablonu, 5,68) |
| B | Yalnız PFF (eşik 0) | Mevcut `A_esik0.pt`, yalnız değerlendirme |
| C | PFF ön eğitim + IDSSE ince ayar | `A_esik0.pt`'den; lr 1e-4, ısınma yok, ≤30 epoch, sabır 6 |
| D | PFF + IDSSE birlikte | PFF adım 20 (~63 bin pencere) + katın IDSSE eğitim maçları; ≤12 epoch, sabır 4 |

**Veri miktarı ekseni:** kat başına 1 test + 1 doğrulama maçı → eğitim maçı sayısı **1 / 3 / 5** (temiz maç toplamı
2 / 4 / 6). Hem C hem A için koşulur (fayda = aynı miktarda C − A). Alt küme: katın eğitim listesinden kat indisi
kadar döndürülmüş ilk n maç (her katta farklı maçlar). D yalnız 5 maçla.

Çıktılar: `scripts/transfer.py` → `outputs/sonuclar/transfer_idsse.csv`; veri miktarı–ADE grafiği (A, C eğrileri;
B, D yatay çizgi); deney notları, takvim. Tahmini GPU ~6–7 saat, kat başına CSV yazımı, `--devam`.

Kapsam dışı: kurulum B transferi, PFF y +1,5 m kayma düzeltmesi, gizli gömme/KL analizi, çoklu tohum (fark küçükse
önce 1 maçlık koşulara 3 tohum).

## Bölüm 2 — Mini haritaya hayalet katmanı
`scripts/hayalet_harita.py <maç> [--segment]`: maçın test olduğu katın Transformer-A modeli (sızıntı yok); segment
boyunca 5 s pencere, 1 s adım; kare başına kapsayan pencerelerin ortalaması. Gerçek savunma dolu, hayalet içi boş,
arada fark çizgisi, köşede anlık ortalama sapma. Çıktı `outputs/mini_harita/<maç>_seg<no>_hayalet.gif`.
