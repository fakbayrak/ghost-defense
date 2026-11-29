# Etkileşimsiz ablasyon, Colab L4 (2026-11-29, onaylı)

## Amaç
Yerel tek tohum bulgusu "A'daki kazanç savunmacılar arası etkileşimden gelmiyor" (etkileşimsiz 5,70 / Transformer 5,68) L4'te,
ayarlı modelle (a3) ve 3 tohumla sınanır. Referans a3 A tohum 0–2 L4'te zaten var (`ayar_turu.csv`, etiket `a3_lr1e-4`).

## Koşu
- 21 iş: `transformer_egit.py --etkilesimsiz`, a3 ayarı (lr 1e-4, diğerleri varsayılan), kurulum A, tohum 0–2 × 7 kat.
- Etiket `a3_etk` → iş kimliği `tr_a3_etk_A_t{tohum}_{kat}`, model klasörü `ayar/a3_etk/t{tohum}` (c3'ün `tr_cv_*` işleriyle çakışmaz).
- Süre: iş başına ~3 500 s (a3 A ölçümü) → paralel 3 ile ~7 sa, ~35 birim.

## Kod
1. `scripts/ayar_turu.py`: `--asama e` (choices'a ekle). a3'ün ayarı `ADAYLAR_1`'den + `etkilesimsiz: True`; 21 iş
   (`transformer_isi`). Önkoşul a3'ün 21 işi (bitmiş).
2. `--ozet`: **etkileşimsiz − a3** test ADE, aynı (kat, tohum) çiftleri (21): ortalama ± std, "etkileşimli daha iyi: x/21";
   doğrulama farkı yanında.
3. `tests/test_ayar_turu.py`: `isler("e")` 21 iş; her komutta `--etkilesimsiz` ve `--lr 1e-4`.
4. Ayrı defter `notebooks/colab_etkilesimsiz.ipynb` (kurulum hücreleri 1–4 + `--asama e --paralel 3` + özet). Sapma
   (2026-11-29, kullanıcı isteği): aynı defter iki Colab oturumunda açılamıyor; hücre `colab_ayar.ipynb`'den çıkarıldı.

## Yorum kuralı (sonuçlardan önce sabit)
Seçim değil rapor → test ADE. Ayar turu eşiği: etkileşimli ortalamada **≥0,05 m** iyi **ve** **≥15/21** çiftte iyi → "etkileşim
faydalı"; değilse "anlamlı fark yok". Etkileşimsiz aynı ölçütle iyiyse ayrıca raporlanır.

## Çalıştırma
Öneri: c3'ü beklemeden **ikinci Colab oturumunda** (yeni sekme, L4, hücre 1–4, sonra `e` hücresi). İki oturum aynı Drive
klasörüne farklı iş kimlikleriyle yazar; hücre 2a yalnız kendi VM'indeki repo kopyasını etkiler. İkinci L4 verilmezse c3 sonrası.

## Sonrası
`docs/deney_notlari.md` Transformer bölümüne L4 ablasyon satırları (yerel satırlar tarihçe), takvim, `CLAUDE.md`.

## Kapsam dışı
B kurulumunda etkileşimsiz, CVAE/difüzyon etkileşimsiz (15. hafta ablasyonları).
