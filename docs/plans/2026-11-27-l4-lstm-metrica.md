# LSTM ve Metrica'nın Colab L4'te yeniden koşulması + `colab` izleme agent'ı (2026-11-27)

## Amaç
Ana tablo ve Metrica tablosundaki öğrenen model satırları aynı ortamdan gelsin (Colab L4, 3 tohum). Ayar turu
Transformer'ı L4'te 3 tohumla verdi; LSTM ve Metrica sütunu hâlâ yerel GPU'da tek tohum.

## 1. LSTM, L4
- A ve B × tohum 0–2 × 7 kat, şablon açık = 42 iş. Ayarlar ilk koşuyla aynı (`EgitimAyari` varsayılanları; ayar turu
  yapılmaz — notlarda "Transformer ayarlandı, LSTM ayarlanmadı" diye yazılır).
- `scripts/lstm_egit.py`: `--tohum --etiket --cikti --model-klasor`; CSV'ye `dogrulama_ADE`, `tohum`, `etiket`, `gpu`, `torch`.
  Varsayılan çağrı (seçeneksiz) eskisiyle aynı davranır.
- `scripts/ayar_turu.py --asama l`: aynı iş altyapısı (iş başına CSV, kaldığı yerden, `--paralel`); modeller
  `outputs/modeller/ayar/lstm/t<tohum>/<kurulum>/`; özet aşama 3 tablosuna LSTM satırları.

## 2. Metrica, L4 modelleriyle (yalnız çıkarım)
- Modeller: Transformer A (a3, lr 1e-4), Transformer B (varsayılan), LSTM A/B; her biri 3 tohum × 7 kat model.
- `scripts/sifir_atis.py --veri metrica --l4`: ayar turu model klasörlerinden, model adına tohum; çıktı
  `outputs/sonuclar/sifiratis_metrica_l4.csv`. Baseline'lar ve Transfer B/C/D eski haliyle kalır (GPU'ya bağlı değil / yeniden
  koşulmuyor; notlarda "yerel GPU" diye işaretlenir).
- Metrica işlenmiş verisi `outputs/colab/metrica_veri.zip` → kullanıcı Drive `MyDrive/ghost-defense/`'a yükler; defter
  hücre 3 varsa açar.

## 3. Defter, kapanış
- `notebooks/colab_ayar.ipynb`: LSTM hücresi + Metrica hücresi (sonucu Drive'a kopyalar).
- Bitince: deney notları ana tablo + Metrica tablosu L4 satırları (eskiler tarihçe), takvim notu, `CLAUDE.md`, commit + push.
- Test: duman testi (1 kat, 1 epoch) + `pytest`.

## 4. `colab` agent'ı (yalnız izleme)
- `.claude/agents/colab.md`, Sonnet low. Drive'ı salt okur: aşama başına biten/bekleyen iş, kalan süre tahmini, GPU ≠ L4
  uyarısı, yarım iş (günlük var CSV yok) ve uzun sessizlik → "çalışma zamanı ölmüş olabilir", günlüklerde Traceback/HATA.
- Kod/repo/Drive'da değişiklik yapmaz; hücreleri çalıştırmaz (çalışma zamanı türü ve compute kullanıcıda).
- Uzun koşuda `/loop` ile çağrılır.

## Kapsam dışı
Transfer C/D'nin L4'te yeniden üretilmesi, LSTM ayar turu, etkileşimsiz ablasyonun L4'te tekrarı.
