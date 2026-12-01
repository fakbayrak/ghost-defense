# Transfer tablosu L4'te 3 tohumla, ön eğitim dahil (2026-12-01, onaylı)

## Amaç
AS2 tablosunu (koşullar A–D × IDSSE eğitim maçı 1/3/5) **tamamen Colab L4'te** ve 3 tohumla tamamlamak. Aynı GPU kuralı:
bugünkü PFF ön eğitim checkpoint'i (`outputs/modeller/onegitim/A_esik0.pt`) yerel GPU'da eğitildi → B koşulu (yalnız PFF)
yerel model, C koşulu yerel checkpoint'ten başlıyor. Ön eğitim L4'te tohum başına yeniden yapılır; C ve B bu checkpoint'lerle.

## Değişmeyenler (önceki planlarla aynı)
- Koşul ayarları `transfer.py ayar_sec` (A lr 3e-4 / 60 epoch; C lr 1e-4 / 30; D 12 epoch, PFF adım 20 + IDSSE); n maç alt
  kümesi kat indisiyle döndürülmüş; kurulum A; test katın IDSSE test maçı, son 3 s.
- Ön eğitim `onegitim.py` ayarları: PFF 56/8 maç bölmesi (bölme tohumu 0, sabit), görünürlük eşiği 0 (seçilen), 20 epoch,
  sabır 4, adım 10, lr 3e-4, batch 64 + bf16, kayıp yalnız VISIBLE.
- Bölüm 2 kararı (C-ref korunur; C-lr3e-5 / C-dondur eşik altı) yeniden açılmaz.
- Şablon: tüm koşullarda ön eğitimdeki PFF şablonu. Şablon PFF eğitim maçlarından deterministik öğrenilir → GPU'dan
  bağımsız; yeni checkpoint'lerin şablonu eskisiyle aynı olmalı (iş içinde assert; farklıysa durur).

## Koşular (Colab L4, `ayar_turu.py`, defter `notebooks/colab_transfer.ipynb`)
| Aşama | İş | Adet | Not |
|---|---|---|---|
| `o` | Ön eğitim, tohum 0–2 | 3 | `--test-idsse` → B satırları (7 maç) aynı işte; checkpoint `ayar/onegitim/t{t}/A_esik0.pt` |
| `t4` | A-ref n 3, 5 × tohum 0–2 | 42 | n 1 × 3 tohum L4'te var (`A-ref`), yeniden koşulmaz |
| `t4` | C n 1, 3, 5 × tohum 0–2 | 63 | etiket `C-og`; tohum t'nin ince ayarı ön eğitim t'den başlar; önkoşul o işi |
| `t4` | D n 5 × tohum 0–2 | 21 | ön eğitime bağlı değil (sıfırdan, PFF + IDSSE) |
Toplam 129 iş. `o` paralel 3 (RAM 53 GB; sığmazsa `--paralel 2`). Eski `C-ref` (yerel checkpoint'li) satırları tarihçe.

Tahmin (L4 ölçümleri; yoksa yerel × 3,5; paralel 3; 2,33 birim/sa): ön eğitim ~3,8 sa, `t4` ~23 sa → **~26 sa, ~62 birim**.

## Kod
1. `scripts/onegitim.py`: `--tohum` (model başlatma; PFF bölmesi sabit), `--model-klasor`, `--cikti` (CSV).
2. `scripts/transfer.py`: `--onegitim <yol>` (varsayılan bugünkü dosya); şablon eşitliği assert'i.
3. `scripts/ayar_turu.py`: `onegitim_isi`, aşama `o` ve `t4` (C işleri tohumun ön eğitimi bitmeden listelenmez), özet:
   koşul × n tablosu (3 tohum ortalama ± std) + yorum kuralı.
4. `tests/test_ayar_turu.py`: iş sayıları (3 / 126), C işinin `--onegitim` yolu tohumla eşleşir, önkoşul.
5. `notebooks/colab_transfer.ipynb`: hücre 1–4 + `o` + `t4` + özet (`colab_bicim` kopyası).

## Yorum kuralı (sonuçlardan önce sabit; rapor, seçim değil)
Her n için C − A ve D − A (n 5), aynı (kat, tohum) çiftleri (21), test ADE: koşul ortalamada **≥0,05 m** iyi **ve** **≥15/21**
çiftte iyi → "transfer faydalı"; tersi → "zararlı"; değilse "anlamlı fark yok". B (n 0) yalnız rapor (yatay çizgi).

## Sonrası
`transfer_grafik.py` 3 tohum (± bant), `docs/deney_notlari.md` transfer bölümü (yerel sonuçlar tarihçe), takvim, `CLAUDE.md`.

## Kapsam dışı
Metrica sıfır atışta transfer modelleri (B/C/D) ve mini harita eski yerel modelleri kullanıyor; gerekirse sonra yerelde
yeniden değerlendirme. Ön eğitim eşik ablasyonu (0 / 0,5 / 0,7) yeniden koşulmaz.
