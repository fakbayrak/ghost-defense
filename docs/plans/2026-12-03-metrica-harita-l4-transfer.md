# Metrica sıfır atış ve mini harita L4 transfer modelleriyle (2026-12-03, onaylı)

## Amaç
Metrica sıfır atış testi ve mini harita hâlâ ilk yerel transfer modellerini kullanıyor. L4'te 3 tohumla eğitilen transfer
modellerine (plan `2026-12-01-transfer-l4-3-tohum.md`) geçirmek.

## Adımlar
1. Drive'dan yerele: `outputs/modeller/transfer/C-og5`, `transfer/D5` (tohum 0 kökte, 1–2 `t1/`, `t2/`), `ayar/onegitim/t0–t2`.
   Tohum 0 dosyalarının t4 koşusundan geldiği tarihle doğrulanır.
2. `scripts/sifir_atis.py` `L4_AGLARI`'na tohum başına: B (yalnız PFF, `onegitim/t{t}`, tek model), C-og (5 maç), D (5 maç).
3. Aynı cihaz kuralı: tüm L4 modelleri (LSTM, Transformer, B, C, D) Metrica'da **yerelde** yeniden ölçülür →
   `sifiratis_metrica_l4.csv` (eski Colab ölçümü git geçmişinde; eski/yeni fark = cihaz etkisi, rapor).
4. `sonuc_tablosu.py metrica` L4 B/C/D satırları; notlar, `CLAUDE.md`.
5. Mini harita: `hayalet_harita.py J03WMX --segment 107 --model transfer/C-og5 --ek _Cog5` (kod değişikliği yok).

## Kapsam dışı
A-ref ve 1/3 maçlık modeller Metrica'da; B mini haritada (kat modeli yok).
