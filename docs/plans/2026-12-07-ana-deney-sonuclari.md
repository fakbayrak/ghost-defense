# Ana deney sonuçları (10. hafta, takvim satır 37)

Durum: ONAYLANDI (2026-12-07); BİTTİ (2026-12-10).

## Amaç
Model zincirinin (rol ortalaması / sabit hız → LSTM → Transformer → CVAE → difüzyon) tüm sonuçlarını tek yerde
toplamak: AS1 hükmü (difüzyon planında önceden sabit), Metrica sıfır atış, AS3'e difüzyon, ana tablo + grafikler,
maç/takım bazında döküm. Yeni eğitim yok; hepsi yerel RTX 5070'te değerlendirme ("değerlendirme tek cihazda").

## Girdi
- d3 bitti (2026-12-07): A `d3_v` t0–2, B `d3_v_lr0.0003` t0 (`--ozet`: B lr 3e-4, −0,060 m, 7/7).
- d3b koşuyor (B t1–2, ~9 Aralık akşamı). **d3b beklenmez:** A satırları kesin; B difüzyon satırları t0 ile "ön"
  işaretlenir, d3b bitince betikler `--devam` ile yalnız eksik satırları ekler, tablo/grafik yeniden üretilir.
- Modeller Drive'dan (G: eşitleme) `outputs/modeller/ayar/d3_v/`, `ayar/d3_v_lr0.0003/` altına kopyalanır.

## Adımlar
1. **Model kopyası + duman:** d3 modelleri yerele; 1 kat, 1 model ile `gercekcilik.py` / `sifir_atis.py` /
   `saglamlik.py` süre ölçümü (difüzyon K = 20, S = d3'te seçilen 5). Mevcut model listelerine birer satır eklenir
   (yeni değerlendirme yolu yazılmaz; CVAE gibi "örnek" ve "örnek ort." iki biçimde).
2. **AS1 hükmü (IDSSE, A, 3 tohum):** `gercekcilik.py` difüzyon. Hüküm planda sabit: takım genişliği **ve** derinliği
   W1'inde difüzyon hem Transformer-`puruzsuz` hem CVAE'den ≥15/21 çiftte iyiyse "destekleniyor", biri tutarsa
   "kısmi", değilse "desteklenmiyor". Titreme (ivme aşımı), çarpışma, saha dışı, APD rapor, hükme girmez.
   Not: `puruzsuz` Transformer yalnız t0 → o karşılaştırma 7 çift (≥5/7); planda 21 yazıyordu, bu bir sapma.
   Aynı ölçütler Metrica'da (`--veri metrica`) tekrarlanır (yön tutarlılığı, hüküm IDSSE'den).
3. **Metrica sıfır atış:** `sifir_atis.py --l4` difüzyon A (3 tohum) + B (t0, sonra t1–2) → `sifiratis_metrica_l4.csv`.
4. **AS3'e difüzyon:** `saglamlik.py --devam` difüzyon satırları. Duman süresi tüm koşullar × 21 model-kat için
   >10 sa çıkarsa koşul alt kümesi (önceden sabit): A temiz, G0.5, G1, G2, K_tahmin, KG; B temiz, G1, KG.
   Yorum kuralı AS3 planındaki gibi (≥0,05 m ve ≥15/21).
5. **Maç / takım bazında döküm:** kat = test maçı, model başına maç ADE (A ana model satırları). IDSSE'nin 5 maçı
   Düsseldorf: segment meta'sındaki hücum takımı (`seg_hucum_takim`) ile "Düsseldorf savunurken / rakip savunurken"
   ayrımı; meta bu ayrımı vermezse yalnız maç bazında döküm (sınırlılık olarak yazılır).
6. **Ana tablo + grafikler** (`scripts/ana_sonuclar.py`, mevcut CSV'lerden; yeni ölçüm yok):
   - Tablo: model × kurulum (A/B) × ölçüt (ADE/ortADE, minSADE₂₀, APD, ivme aşımı, genişlik/derinlik W1), ortalama ± std,
     IDSSE + Metrica → `outputs/sonuclar/ana_tablo.csv` + Markdown.
   - Şekiller: (a) model zinciri ADE/minSADE çubuk + hata çubuğu, A ve B; (b) AS1 gerçekçilik (genişlik/derinlik W1,
     ivme aşımı); (c) AS3 bozulma eğrisi difüzyonla, SG koşulları ve grup renkleriyle (`saglamlik.png` düzeltmesi);
     (d) maç bazında ADE. Transfer grafiği mevcut (`transfer_grafik.py`), değişmez.
   - Mini harita: `hayalet_harita.py --model ayar/d3_v/t0 --ek difuzyon` (birkaç örnek yörüngeyle) — rapor/sunum için.
7. `docs/deney_notlari.md`, takvim (satır 33 difüzyon ve 37), `CLAUDE.md`.

## Kapsam dışı
C2ST (15. hafta, dört üretici birlikte), tepki veren hücum (Ek hedef 1), d3b'nin kendisi (Colab'de koşuyor).

## Risk
Difüzyon değerlendirmesi yavaş (yerelde d1'de ~7 dk/kat, S seçimi dahil): adım 1'deki ölçümle toplam süre bildirilir;
uzun koşular arka planda, sırayla (yerelde paralel GPU koşusu yok).

## İlerleme
- 2026-12-09: Adım 3 (Metrica, difüzyon A + B 3 tohum) bitti. Adım 4 (AS3 difüzyon) plandaki koşul alt kümesiyle bitti
  (`saglamlik.py --kurulum` eklendi; günlükler `ana_3d`, `ana_4a`, `ana_4a2`, `ana_4b`). A: KG'de difüzyon Transformer ve
  CVAE'den ~0,06 m daha az sağlam (0/21), G1/K_tahmin'de anlamlı fark yok. B: difüzyon Transformer'dan çok daha sağlam
  (KG +1,94 m, G1 +1,29 m, 21/21) ama yine çöküyor (G1'de 11,9 m). Sırada adım 5–7.
- 2026-12-10: Difüzyon B t1–t2 gerçekçilik satırları eklendi (`gercekcilik.py --devam`, IDSSE + Metrica; günlükler `ana_1b`,
  `ana_2b`, `ana_2c`). Difüzyon artık CVAE ile aynı kapsamda (IDSSE 21/kurulum, Metrica 63/kurulum). Tüm GPU değerlendirmeleri bitti.
- 2026-12-10: B derinlik W1 farkı incelendi: IDSSE'de difüzyon Transformer'dan +0,05 m (17/21), CVAE'den +0,04 m (15/21) kötü,
  ortalama derinlik sapması −0,05 m (~32,4 m'nin %0,15'i); Metrica'da tekrarlanmıyor (+0,02 m, 39/63, sapma +0,02 m).
  Pratik anlamı yok; deney notlarına sınırlılık olarak tek cümle.
- 2026-12-10: Adım 5–6 (`deney` agent; `scripts/ana_sonuclar.py`, `scripts/ana_mac_takim.py`, `saglamlik.py` şekli, `hayalet_harita.py
  --difuzyon`; 116 test). Takım ayrımı yerel GPU'da 49 dk; anlamlı fark yok. Takım kararı eşiği agent'ın: ≥0,05 m ve ≥%70 çift.
  Adım 7: deney notları, takvim (satır 33, 37 tamamlandı), CLAUDE.md.
