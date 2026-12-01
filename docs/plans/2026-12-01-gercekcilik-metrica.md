# Gerçekçilik bulgularını Metrica'da doğrulama (2026-12-01, onaylı)

## Amaç
IDSSE'de bulunan üç gerçekçilik bulgusunun (plan `2026-11-30-gercekcilik-olcutleri.md`) veri setine özgü olup olmadığını
sıfır atış Metrica'da (3 maç) sınamak: Transformer/CVAE titremesi, takım büzülmesi, AS1'in CVAE için desteklenmemesi.
Difüzyon tasarım kararı bundan sonra verilir.

## Kod
`scripts/gercekcilik.py --veri metrica` (`sifir_atis.py` düzeni):
- Her kat modeli (LSTM, Transformer, CVAE; A ve B; 3 tohum) Metrica'nın 3 maçında, kendi kayıtlı şablonuyla.
- Gerçek dağılım her Metrica maçının kendisinden. Baseline'lar katın IDSSE eğitim maçlarına uydurulur.
- Metrica hiçbir eğitim, şablon ya da seçimde kullanılmaz.
- Hız/ivme eşikleri IDSSE değerinde sabit; Metrica gerçek verisindeki eşik aşımı ayrıca raporlanır.
- Çıktı `outputs/sonuclar/gercekcilik_metrica.csv`; anahtara `kat_modeli` eklenir (IDSSE'de = test maçı).
- Özet: (kat, tohum) başına 3 maç ortalaması → 21 çift, aynı AS1 kuralı.
- Test: ölçüt kodu değişmiyor, mevcut testler yeterli. Koşu yerel GPU (~1 sa).

## Doğrulama ölçütü (sonuçlardan önce sabit; A kurulumu)
1. Titreme: Transformer ve CVAE ivme eşiği aşımı ≥ 5 × LSTM ve > %50.
2. Büzülme: tüm modellerde ortalama takım genişliği ve derinliği < gerçek.
3. AS1: hız, ivme, mesafe, genişlik, derinlik ölçütlerinin hiçbirinde kural CVAE lehine dönmüyor (CVAE ≥15/21 değil).
Üçü tutarsa bulgular Metrica'da doğrulandı; tutmayan madde ayrıca raporlanır.

## Sonrası
`docs/deney_notlari.md` gerçekçilik bölümüne Metrica alt bölümü, takvim, `CLAUDE.md`.
