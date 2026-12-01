# Gerçekçilik ölçütleri (2026-11-30, onaylı)

## Amaç
AS1'e ADE dışından yanıt: üretilen hayaletler hareket ve takım şekli bakımından gerçek savunma gibi mi? Transformer'ın
ortalamaya çökmesi ile CVAE örneklerinin dağınıklığı bu açıdan ölçülür (taslak 6.3 ve 8: "çarpışma ve fiziksel olmayan hız
oranı"; CVAE planındaki aday: Zhan vd. 2019 ortalama hız, kat edilen mesafe, saha dışı kare yüzdesi).

## Ölçütler
Tahmin ve gerçek aynı aralıkta: son 3 s (`bas = gecmis`), 10 Hz, metre, yalnız geçerli (maskeli) oyuncu-kare.

| Ölçüt | Rapor |
|---|---|
| Hız ve ivme dağılımı | ortalama, gerçekle W1 |
| Fiziksel olmayan hız / ivme oranı | eşik üstü kare yüzdesi; eşik = IDSSE gerçek savunmacılarının %99,9 yüzdeliği (bir kez hesaplanır, sabitlenir) |
| Kat edilen mesafe (oyuncu başına) | ortalama, W1 |
| Çarpışma oranı (iki savunmacı < 1 m) | model ve gerçek oran |
| Saha dışı oran (105×68 dışı) | yüzde |
| Takım genişliği (y aralığı) ve derinliği (x aralığı) | ortalama, W1 |
| Çeşitlilik | APD (mevcut) |

## Modeller
Kurulum A (ana) ve B: gerçek (referans), topa göre rol ortalaması, sabit hız (B), LSTM, Transformer, CVAE. CVAE iki biçimde:
her örnek ayrı yörünge (K=20) ve örnek ortalaması (ortalamanın çökme etkisi). Difüzyon gelince aynı betiğe eklenir.

## Yorum kuralı (sonuçlardan önce sabit; seçim değil rapor)
W1 içeren her ölçütte CVAE örneği ile Transformer aynı (kat, tohum) çiftlerinde (21) karşılaştırılır; gerçeğe yakın olan
≥15/21 çiftte kazanırsa o ölçüt AS1 lehine / aleyhine sayılır, değilse "fark yok". 1 m çarpışma eşiği ve 15/21 bizim
seçimimiz, literatür değeri değil.

## Kod
1. `src/ghostdef/gercekcilik.py`: ölçüt fonksiyonları; girdi `metrikler` ile aynı (`[B,K,T,N,2]` + maske); W1
   `scipy.stats.wasserstein_distance`.
2. `scripts/gercekcilik.py`: modeller `sifir_atis.py` gibi yüklenir (`yukle`, kayıtlı şablon, katın test maçı) →
   `outputs/sonuclar/gercekcilik.csv`; `--devam`, `--ozet` (3 tohum ortalama ± std + 21 çift karşılaştırması).
3. `tests/test_gercekcilik.py`: sentetik veriyle bilinen hız, çarpışma sayısı, saha dışı oran; aynı dağılımda W1 = 0.

## Çalıştırma
- Geliştirme: yereldeki eski modeller (`outputs/modeller/transformer/`, `lstm_sablon/`).
- Son koşu: L4 modelleri, hepsi yerel GPU'da değerlendirilir. c3 bitince Drive `outputs/modeller/ayar/` altından
  `a3_lr1e-4`, `a0_varsayilan`, `lstm`, `cv_b1_e2` yerele indirilir.

## Sonrası
`docs/deney_notlari.md` gerçekçilik bölümü, takvim, `CLAUDE.md`.

## Kapsam dışı
- **Ayırt edici skoru (C2ST):** 15. hafta, difüzyondan sonra, dört üretici (LSTM, Transformer, CVAE, difüzyon) tek seferde;
  ayırt edici yalnız katın test maçında, maç-yarısı bölmesiyle (ilk yarı eğitim, ikinci yarı ölçüm; pencere çakışması
  sızdırmasın). Gerekçe: veri yalnız test maçı, sonucun ayırt edici kapasitesine bağlı olması, nedeni göstermemesi, zaman.
- Hücum–savunma etkileşim ölçütleri (adam takibi vb.; tepki veren hücumda), difüzyon (gelince eklenir).
