# Pas isabet modeli (Ek hedef 3, 11. hafta) — 2026-12-14, onaylı

Aday literatür: `docs/literatur_aday_pas.md` (11'i kayıtta, grup `6-pas-modeli`).

## Kararlar (Faruk, 2026-12-14)
- Ana kaynak **PFF olay dosyasındaki anlık görüntü** (her olayda 22 oyuncu `x, y, speed, visibility, confidence` + top xyz);
  **StatsBomb 360** aynı maçlarda kısmi görünürlük koşulu. Okuyucular: `statsbomb.yukle_360`/`metreye`, `pff_sb` (maç eşleme,
  dönem yönü, y +1,5 m kayma); `pff.TAKIM_TERS_DONEMLER` dışlanır.
- **Yalnız açık oyun** (SB Open play / Recovery / Interception; PFF duran top olmayan). Duran top sonra ablasyon.
- **Etiket:** başarı = takım arkadaşına ulaştı (PFF C, SB Complete); başarısız = PFF D/B/O, SB Incomplete/Out/Pass Offside;
  belirsizler (PFF S, SB Unknown, Injury Clearance) dışarıda. PFF kodlarının anlamı olay şartnamesinden (v2.5) doğrulanır.
- **Koşul (pas zorluğu):** pasör + hedef + oyuncular + top yüksekliği + gövde. PFF hedef = `targetPlayerId`'nin pas anı konumu;
  SB hedef = `end_location` (başarısızda kesilme yeri → **etiket sızıntısı**, sınırlılık olarak raporlanır).
- Hücum yönü soldan sağa, 105×68 m.
- **Bölme:** maç bazlı 8 kat (kat başına 8 test maçı, sabit tohum), iki kaynakta aynı maç aynı katta. Hiperparametre + sıcaklık
  ölçekleme yalnız eğitim maçlarından ayrılan iç doğrulama maçlarıyla.
- **Bağımlılık:** `scikit-learn` (.venv'e) — LR, HistGradientBoosting. Metrikler kendimiz.
- Eşleme zaman tabanlı (Faruk, 2026-12-14): |dt| ≤ 0,5 s, mesafe eşiği yok, `eslesme_uzaklik` saklanır; 'U' dışlanır.
- Hepsi yerel; Colab yok.

## Model zinciri
1. Naif (eğitim başarı oranı) 2. Lojistik regresyon (el yapımı özellikler: uzaklık, açı, pasöre/hedefe en yakın rakip, pas
konisindeki rakip sayısı, yükseklik) 3. Gradient boosting (aynı özellikler) 4. Oyuncu token'ları üzerinde küçük Transformer
kodlayıcı (pasör/hedef bayrağı, maske) 5. Hepsine sıcaklık ölçekleme.

## Metrikler
Log-loss, Brier, ROC-AUC, ECE (15 eşit kutu) + güvenilirlik diyagramı; kat başına + maç düzeyinde bootstrap %95 GA.
Literatür (bilgi amaçlı): Fernández 2021 log-loss 0,190 / ECE 0,0047; SoccerMap 0,217; xPass 360 0,205–0,274; Anzer AUC 0,934.

## Deneyler
- **P1:** zincir PFF-tam ve SB-360'ta ayrı ayrı.
- **P2 (görünürlük):** eşleşen paslarda PFF tam / PFF yalnız 360 `visible_area` içi / PFF yalnız VISIBLE.
- **P3 (isteğe bağlı, zaman kalırsa):** gerçek savunmacılar yerine d3_v hayaletleri → "tipik savunmaya göre pas zorluğu".
  Ayrıntı (onay 2026-12-14): `hayalet_uret` ile PFF segmentlerinde (10 Hz) d3_v (A, şablon, IDSSE eğitimli → alan dışı, Metrica
  gibi) kesintisiz hayalet izleri; pas anındaki karede 11 savunmacı yerine hayalet → PFF tam Transformer (maçın test katının
  modeli, 8 kat yeniden eğitilir) ile p_gerçek ve K=20 örnekten p_hayalet; Δ = p_gerçek − ort(p_hayalet). Sağlama: log-loss
  gerçek / hayalet / savunmasız. AS1 bağı: deterministik Transformer hayaletleriyle aynı iş. Takım/maç düzeyi Δ, 3–4 örnek
  mini harita. Duyarlılık: ikinci IDSSE katının modeli. `scripts/pas_hayalet.py` → `outputs/sonuclar/pas_hayalet*`.

## Adımlar
| # | İş | Durum |
|---|---|---|
| 1 | `ghostdef/data/pas.py`: PFF anlık görüntü + SB 360 pasları, etiket, PFF–SB eşleme (dönem, ±1 s, pasör) → `data/processed/pas/{pff,sb}.parquet`; test; PFF kod anlamı + anlık görüntü zamanı doğrulaması | bitti 2026-12-14 (npz, parquet değil; PFF PA+CR 61 636, SB 54 307; eşleme zaman tabanlı (±0,5 s, mesafe eşiksiz) → 52 189 çift; ayrıntı `docs/veri_notlari.md` → "Pas verisi") |
| 2 | `ghostdef/metrikler.py`: `log_loss`, `brier`, `roc_auc`, `ece`, güvenilirlik eğrisi + testler; scikit-learn kurulumu | bitti 2026-12-14 (sklearn 1.9.1; `mac_bootstrap`, `pas_hepsi`; sklearn ile eşleşme testli) |
| 3 | `ghostdef/modeller/pas.py` + `scripts/pas_egit.py`: zincir, 8 kat, sıcaklık ölçekleme → `outputs/sonuclar/pas_*.csv` | bitti 2026-12-14 (OOF log-loss/AUC: PFF Transformer 0,299/0,885, HGB 0,304/0,881; SB HGB 0,224/0,939 sızıntılı, SB hedefsiz Transformer 0,314/0,868; T 0,92–1,02, ölçekleme ~etkisiz; OOF `outputs/pas/oof_*.npz`). Tohum testi (3 tohum, `pas_tohum.csv`): Transformer PFF 0,298 ± 0,002 (HGB 0,304; 21/24 kat×tohum), SB hedefsiz 0,312 ± 0,001 (HGB 0,321; 24/24), SB hedefli eşdeğer → Transformer > HGB |
| 4 | P2 görünürlük deneyi, güvenilirlik diyagramları, deney notları + takvim | bitti 2026-12-14 (`scripts/pas_gorunurluk.py`, `pas_grafik.py` → `pas_gorunurluk.csv/png`, `pas_guvenilirlik.png`; 51 870 eşleşen pas, Transformer 3 tohum: tam 0,282, kadraj 0,284, VISIBLE 0,284, SB hedefsiz 0,305, SB + PFF hedefi 0,273) |
| 5 | (İsteğe bağlı) P3 hayalet bağı | bitti 2026-12-14 (`scripts/pas_hayalet.py`, `pas_hayalet*.csv/png`; ayrıntı deney notları → P3) |
