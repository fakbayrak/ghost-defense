# Titremeye karşı çıkış biçimleri (2026-12-01, onaylı)

## Amaç
Gerçekçilik ölçümü (IDSSE + Metrica): Transformer/CVAE kareden kareye titriyor (A'da ivme eşiği aşımı %97–98, LSTM %9). B'de
çıkış "sabit hız tabanı + kayma" olduğu için titreme az (%31) → çıkış biçimi titremenin kaynağı. Önce hızlı deterministik
Transformer'da denenir, kazanan biçim difüzyona taşınır.

## Deneyler (A, a3 ayarı lr 1e-4, tohum 0, 7 kat)
1. **Eğitimsiz pürüzsüzleştirme:** mevcut L4 Transformer ve CVAE (A) çıktılarına zamanda Savitzky–Golay (pencere 9 kare = 0,9 s,
   derece 2; önceden sabit), tüm pencereye uygulanır, son 3 s ölçülür. Ayrı satır ("… (SG)").
2. **Eğitimli çıkış biçimleri** (`transformer_egit.py --bicim`):
   - `konum`: bugünkü biçim (referans, yerelde yeniden eğitilir).
   - `adim`: ilk kare konumu (mevcut başlık) + sonraki karelerde ayrı, sıfır başlatılmış başlıktan metre cinsinden adım;
     kümülatif toplam → konum. Kayıp konum üzerinde.
   - `puruzsuz`: çıktı zamanda 10 boyutlu bir düşük geçiren tabana izdüşürülür; kayıp izdüşümde. **Sapma (2026-12-01,
     kodlarken):** DCT yerine 10 kübik B-spline (kıskaçlı, eşit düğüm) — DCT uçlarda halka yapıp sabit hızlı yolda
     10 m/s² ivme üretiyordu (eşik 9,49); B-spline doğrusal/2. derece yolu tam korur.
   **Sapma (2026-12-01, kullanıcı isteği — yerel GPU gerekiyor):** eğitim Colab L4'te, `ayar_turu.py --asama p`
   (defter `notebooks/colab_bicim.ipynb`, 14 iş, model klasörü `ayar/a3_<biçim>/t0`). `konum` referansı yeniden eğitilmez:
   L4'teki `a3_lr1e-4` tohum 0 aynı ayar. Değerlendirme (doğrulama/test gerçekçiliği) yine yerelde, tek GPU'da.

## Karar kuralı (sonuçlardan önce sabit)
Ölçüm katın **doğrulama maçında** (`gercekcilik.py --bolum dogrulama`; test maçı difüzyonda raporlanacak). Bir biçim kabul:
doğrulama ADE'si `konum`dan en çok 0,05 m kötü **ve** ivme eşiği (IDSSE 9,49 m/s²) aşımı < %10 (LSTM düzeyi). Birden çok
geçerse ivme W1'i en küçük olan. Test sonuçları yalnız rapor. SG satırı karşılaştırma içindir (eğitimsiz alt sınır).

## Kod
- `ghostdef.modeller.transformer`: `bicim` parametresi (A; B'de yalnız `konum`), ayar sözlüğünde → kayıtlı modelle yüklenir.
- `scripts/transformer_egit.py`: `--bicim`.
- `scripts/gercekcilik.py`: `--bolum dogrulama`, `--bicim-modelleri` (yerel_bicim), `--sg` (SG satırları).
- Testler: çıkış şekli; sabit hızlı hedefi iki biçim de ivmesiz temsil edebilir (DCT izdüşümü doğrusal yolu korur; adım
  biçiminde sabit adım).

## Sonrası
Kazanan biçimle difüzyon planı. B kurulumu ve 3 tohum sonra. Notlar, takvim, `CLAUDE.md`.
