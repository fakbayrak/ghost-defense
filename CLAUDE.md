# Proje devri: Futbol Yayınları için Derin Öğrenme Tabanlı Hayalet Savunma Sistemi

## Bağlam
Bilgisayar Mühendisliği 4. sınıf öğrencisiyim, Derin Öğrenme dersi için ~16 haftalık
(Ekim 2026 – Şubat 2027) bir dönem projesi yapıyorum. Danışmanımla kapsamı YALNIZCA
FUTBOL olarak belirledik (F1 ve basketbol çıkarıldı). Hedef üst düzey bir proje;
sonuçlar iyi olursa dergiye/çalıştaya makale olarak gönderebiliriz. Benimle Türkçe konuş.

## Klasördeki belgeler (önce bunları oku)
- docs/Proje_Taslagi_Hayalet_Savunma.docx → proje konusu ve kapsam taslağı (v0.1).
  Okumak için: `pandoc -t markdown docs/Proje_Taslagi_Hayalet_Savunma.docx`
- docs/Literatur_Tablosu.xlsx → boş literatür karşılaştırma tablosu.
  "Literatür Taraması" sayfası: başlıklar 3. satırda, veri 4. satırdan başlar.
  Sütunlar: Makale İsmi | Yazarların İsmi | Makale Nerede Yayınlandı? | Yayın Yılı |
  Kullanılan Yöntemler | Kullanılan Metrikler | Başarı Oranı | Makale Linki
  "Açıklamalar" sayfası doldurma kurallarını ve bir örnek satırı içerir; onu değiştirme.

## Projenin özü
Hücum oyuncularının ve topun hareketinden, savunma oyuncularının nerede olmasının
BEKLENDİĞİNİ üreten bir "hayalet savunma" (ghost defense) modeli. Gerçek ve hayalet
konum farkı yayın grafiğine dönüştürülür. Model ideal değil TİPİK savunmayı öğrenir;
bu ayrım her yerde korunmalı.

Araştırma soruları:
1. Üretken model (difüzyon / koşullu VAE), deterministik Transformer'dan daha gerçekçi
   hayalet üretir mi? (deterministik model ortalamaya çöker)
2. Transfer: büyük ama gürültülü yayın tracking verisiyle (PFF, 64 maç) ön eğitim +
   küçük temiz veride (IDSSE, 7 maç) ince ayar işe yarıyor mu? İnce ayar 1/3/6 maçla
   tekrarlanacak.
3. Sağlamlık: videodan çıkarılan gürültülü konumlarla model ne kadar kötüleşiyor?

## Kapsam (öncelik sırasıyla; zaman daralırsa sondan kırpılır)
Çekirdek: 1) veri hattı 2) hayalet savunma modeli (deterministik baseline + üretken ana
model) 3) değerlendirme ve model karşılaştırma 4) transfer deneyi (MUTLAKA yapılacak)
5) 2D mini harita görselleştirme
Ek hedefler: 6) gerçekçi 3D görünüm (Three.js; riglenmiş insan modelleri (Mixamo) + hıza bağlı animasyon, gerçekçi saha/stadyum,
yayın kamerası / oyuncu gözü / serbest kamera, hayalet savunma yarı saydam + gerçek–hayalet fark bağı; karar 2026-12-11) 7) pas isabet modeli
(StatsBomb 360 + PFF) 8) yayın görüntüsünden giriş (SoccerNet sn-gamestate hazır kodu)
Kapsam dışı: fotogerçekçi görüntü (gerçek oyuncu yüzü/benzerliği, yayın görüntüsü; oyun-motoru düzeyinde gerçekçi 3D görünüm Ek hedef 6 olarak kapsamdadır), takıma özel taktik model, RL ile "optimal" savunma,
video modellerini sıfırdan eğitmek, gerçek zamanlı sistem.

## Veri kaynakları
- PFF FC / Gradient Sports – 2022 Dünya Kupası: 64 maç yayın tracking (~30 Hz) + olay
  verisi; kayıt formuyla ücretsiz. Kadraj dışı oyuncular tahminle doldurulmuş olabilir,
  spesifikasyondan doğrulanmalı; maske kanalı tutulacak.
- IDSSE (Bassek vd., 2025, Scientific Data): 7 Bundesliga maçı, resmi DFL çok kameralı,
  25 Hz, CC-BY 4.0. floodlight veya kloppy ile yüklenir. Nihai test verisi.
- Metrica Sports örnek verisi (GitHub), StatsBomb Open Data (WC 2022 + 360).
- SoccerNet-GSR (2024/2025): Hugging Face'te kapısız, GPL-3.0; NDA GEREKMİYOR (01.11.2026 doğrulandı).
  200 klip × 30 s, 25 fps; etiketlerde top var (saha konumu zemine izdüşüm, z yok).
Veriyi yeniden dağıtma, ham verileri git'e ekleme.

## Teknik kurallar
- Eğitim/test bölmesi KARELERE GÖRE DEĞİL MAÇLARA GÖRE (IDSSE'de bir-maçı-dışarıda-bırak).
- Saha 105×68 m, modele [0,1] normalize; hücum yönü hep soldan sağa; ölü toplar ayıklanır;
  ortak örnekleme (~10 Hz); değişken oyuncu sayısı için maskeleme; savunmacı sıralama
  (permütasyon) problemi rol bazlı sabit sırayla çözülecek.
- Metrikler: ADE, FDE, minADE/minFDE; pas modeli için log-loss, Brier, ROC-AUC, ECE.
- Baseline'lar: sabit hız, LSTM, deterministik Transformer.
- Donanım: RTX 5070 Laptop (8 GB VRAM), 24 GB RAM, Windows. Ortam: proje içi `.venv`
  (torch 2.11+cu128, kloppy 3.19, mplsoccer); paket `pip install -e .` (src/ghostdef). floodlight kurulu
  değil (pandas<3 ister). Testler: `.venv/Scripts/python -m pytest -q`. Büyük JSON'ları toplu yükleme;
  maç başına NumPy/Parquet'e işle.
- Git: HERKESE AÇIK repo github.com/fakbayrak/ghost-defense (main); kişisel bilgi içeren dosya push edilmez. `data/` ve `outputs/` (yalnız `sonuclar/`, `sablon/`
  hariç) izlenmez; ham veri, model ağırlıkları ve loglar asla commit'lenmez.
- Yığın: Python, PyTorch, kloppy, floodlight, statsbombpy, mplsoccer, Three.js.
- Ürettiğin tüm belgelerde Türkçe karakterler (ö, ü, ş, ç, ğ, ı, İ) doğru görünmeli.

## Tamamlananlar (Kasım 2026 başı)
- Literatür taraması bitti: tabloda 32 makale (21 ilk tarama + 11 pas modeli; en yeniden en eskiye), yedekte 18 (kayıt toplam 50).
  Tek doğru kaynak `docs/literatur_kayit.json`; tabloyu `python -I scripts/literatur_tablosu_guncelle.py`
  yazar (biçimi korur). Yeni makale yalnız onayımla eklenir; uydurma bilgi yok,
  emin olunmayan "doğrulanmadı" diye işaretlenir. Pas modeli makaleleri eklendi (2026-12-11, 11 makale).
- Taslak v0.3 danışman onaylı; güncel dosya v0.5 (`docs/Proje_Taslagi_Hayalet_Savunma.docx`; v0.5: Ek hedef 6 gerçekçi 3D görünüm; v0.4 `docs/arsiv/`'de;
  yalnız SoccerNet NDA düzeltmesi). Eski sürümler `docs/arsiv/`.
- Danışmanın isteğiyle yeni Ek hedef 1: tepki veren hücum (difüzyonla savunma + top dışı hücum
  ortak üretimi, top yolu sabit). Ek hedef sırası: 1) tepki veren hücum, 2) oyuncu gözü 3D,
  3) pas modeli, 4) video girişi, 5) korner. Kapalı döngü simülasyon ve tam simülatör opsiyonel.
- Model zinciri: sabit hız / rol ortalaması → LSTM → Transformer → CVAE → difüzyon.
- Planlar: `docs/plans/`. Ayrıntılı kararlar proje belleğinde.
- Haftalık takvim ve ilerleme: `docs/Proje_Takvimi.xlsx` (1. hafta = 5 Ekim 2026, 16 hafta kesintisiz).
  Tek doğru kaynak bu dosya; iş bitince Durum + Tamamlanma tarihi elle/openpyxl ile işlenir.

## İlerleme kaydı (hafta 1–8) — sıradaki adım en altta
Plan: `docs/plans/2026-11-01-veri-hatti.md`. Bulgular ve npz alanları: `docs/veri_notlari.md`.
- Bitti (2026-11-01): IDSSE 7 maç indirildi (`scripts/veri_idsse_indir.py`) ve ortak formata
  işlendi (`scripts/veri_isle.py` → `data/processed/idsse/*.npz`, 2158 segment, 352 dk).
  IDSSE'de top z VAR. İlk mini harita: `scripts/mini_harita.py <maç>` → `outputs/mini_harita/`.
- Bitti (2026-11-03): Dataset + 7 kat bölme + metrikler + rol ortalaması / topa göre / sabit hız
  baseline'ları (plan `docs/plans/2026-11-03-dataset-metrik-baseline.md`). Pencere 5 s (2+3),
  kurulum A = hayalet (savunma verilmez), B = tahmin (savunmanın 2 s geçmişi). İlk sayılar veri notlarında.
- Bitti (2026-11-03): PFF 64 maç PFF'nin herkese açık Drive klasöründen indirildi
  (`scripts/veri_pff_indir.py` → `data/raw/pff/`, 3,7 GB). Top z ve pas yüksekliği alanı VAR; oyuncu
  konumlarının çoğu ESTIMATED (maske kanalı `visibility`'den). Ayrıntı veri notlarında.
- Bitti (2026-11-03): PFF okuyucusu (`ghostdef.data.pff`, plan `docs/plans/2026-11-03-pff-okuyucu.md`)
  → `veri_isle.py --kaynak pff` → `data/processed/pff/*.npz` (64 maç, 3567 dk ≈ IDSSE×10). Yumuşatılmış
  konum; npz'de yeni `gorunur` [N,23] maskesi; görünürlük eşiği Dataset'te (ön eğitimde ablasyon).
- Bitti (2026-11-03): LSTM baseline + eğitim altyapısı (`ghostdef.egitim`, `scripts/lstm_egit.py`,
  `scripts/sonuc_tablosu.py`) ve plan dışı **şablon eşleştirme** (`ghostdef.data.sablon`; yuva = kaleci + 10
  mekânsal rol, şablon kat başına yalnız eğitim maçlarından). Şablon artık varsayılan (`--sablon`).
  ADE (son 3 s): A topa göre rol ort. 9,85 → LSTM 5,84; B sabit hız 1,80 → LSTM 1,15. Ayrıntı `docs/deney_notlari.md`.
  GPU eğiten betiklerin `__main__`'i `ghostdef.egitim.betik_calistir(main)` kullanır (cuDNN dropout kapanış çökmesi, çözüldü).
- Karar (2026-11-05): Metrica = sıfır atış (eğitimde görülmeyen) test
  verisi; StatsBomb 360 = AS3 için gerçek kamera alanı maskeleri + PFF–360 konum karşılaştırması (ZORUNLU) +
  pas modeli (11. hafta). Ayrıntı `docs/veri_notlari.md`.
- Bitti (2026-11-05): StatsBomb WC 2022 (64 maç) indirildi + `ghostdef.data.statsbomb`; **P1** PFF–360 karşılaştırması
  (`ghostdef.data.pff_sb`, `scripts/pff_sb_karsilastir.py`): VISIBLE medyan 2,76 m, ESTIMATED 4,47 m, y'de +1,5 m sabit
  kayma; kadraj dışı ESTIMATED ölçülemiyor. **P2** kamera alanı kütüphanesi (`scripts/kamera_alanlari.py`, 200 bin
  poligon). Bulunan hata: PFF 10506/10517 uzatmalarında takım listeleri ters → `pff.TAKIM_TERS_DONEMLER` ile dışlandı,
  PFF artık 3534 dk / 17 051 segment. Şablon kalecisi artık PFF "GK" kodunu da tanıyor (2026-11-17).
- GSR kontrolü bitti (NDA yok, top etiketli) → taslak v0.4'te düzeltildi (v0.3 arşivde).
- Bitti (2026-11-17/18): **Transformer** (`ghostdef.modeller.transformer`, `scripts/transformer_egit.py`; plan
  `docs/plans/2026-11-05-transformer-onegitim.md`): ADE A 5,68 / B 0,99 m (LSTM 5,84 / 1,15); etkileşimsiz ablasyon A 5,70
  → A'daki kazanç etkileşimden değil. Batch 64 + bf16 (fp32 batch 128 8 GB'yi aşıyor). **PFF ön eğitim hattı**
  (`scripts/onegitim.py`, 56/8 maç, kayıp yalnız VISIBLE, Dataset `gorunur` + `gorunur_esik`, `TembelYigin`): ince ayarsız
  IDSSE ADE eşik 0/0,5/0,7 → 6,01/5,97/5,89; PFF doğrulaması eşik 0'ı seçer. Ayrıntı `docs/deney_notlari.md`.
- Bitti (2026-11-19/20): **Transfer deneyi** (`scripts/transfer.py`, `scripts/transfer_grafik.py`; plan
  `docs/plans/2026-11-19-transfer-hayalet-harita.md`): ortak PFF şablonu, IDSSE eğitim maçı 1/3/5. ADE (5 maç) A 5,70 · B 6,01 ·
  C 5,54 · D 5,47; C − A = −0,34/−0,26/−0,16 m (1/3/5 maç, her biri 7/7 katta) → AS2 olumlu, fayda az veride büyük.
  **Mini harita hayalet katmanı** (`scripts/hayalet_harita.py`). Ayrıntı `docs/deney_notlari.md`.
- Bitti (2026-11-20): **Metrica sıfır atış (P3)** (`ghostdef.data.metrica`, `scripts/sifir_atis.py`; plan
  `docs/plans/2026-11-20-metrica-sifir-atis.md`): Metrica'da düşüş yok (baseline'lar dahil hepsi daha düşük hata → Metrica
  daha kolay), sıralama korunuyor (A: D 5,14 < C5 5,22 < Transformer 5,39), top z etkisi ≤0,01 m. `sonuc_tablosu.py metrica`.
- Bitti (2026-11-27): **Transformer ayar turu, Colab L4** (plan `docs/plans/2026-11-20-transformer-ayar-turu.md`,
  `scripts/ayar_turu.py` → `outputs/sonuclar/ayar_turu.csv`, defter `notebooks/colab_ayar.ipynb`). Seçim yalnız doğrulamayla
  (≥0,05 m, ≥5/7 kat). **A: lr 1e-4 → 5,63 ± 0,01 m; B: varsayılan lr 3e-4 → 0,98 ± 0,00** (3 tohum; B ayrı denetimle, A'nın
  ayarı B'yi bozuyordu). C varyantları eşik altı (C-ref korunur); transfer 1 maç C − A 3 tohumda −0,29/−0,38/−0,43 (7/7).
  Colab: kıyaslanan koşular aynı GPU (L4; T4 bf16'da çok yavaş), çalışma zamanı sıfırlanınca hücre 1–4 yeniden; yerelde paralel
  koşma (8 GB taşıyor).
- Bitti (2026-11-28): LSTM + Metrica L4'te 3 tohumla tekrar (plan `docs/plans/2026-11-27-l4-lstm-metrica.md`; LSTM ayarsız): IDSSE
  LSTM A 5,80 / B 1,15 (yerelle aynı); Metrica A Transformer 5,33 < LSTM 5,48, B 0,87 < 0,96 → `sifiratis_metrica_l4.csv`.
- CVAE (`ghostdef.modeller.cvae`, `ayar_turu.py --asama c1/c3`, plan `docs/plans/2026-11-27-cvae.md`): c1 bitti (2026-11-29) →
  kazanan β 1 + KL eşiği 2 nat (eşiksizler çöktü). c3 bitti (2026-12-01, 3 tohum): A minSADE₂₀ 5,15 ± 0,04 / ortADE 5,62
  (Transformer 5,63); B fiilen deterministik (APD 0,09 m). CVAE işi Transformer'ın ~3 katı sürer.
- Bitti (2026-12-01): **Gerçekçilik ölçütleri** (`ghostdef.gercekcilik`, `scripts/gercekcilik.py`, plan
  `docs/plans/2026-11-30-gercekcilik-olcutleri.md`; L4 modelleri yerelde, `outputs/modeller/ayar/`): AS1 CVAE için desteklenmedi.
  Transformer/CVAE kareden kareye titriyor (A'da ivme eşiği aşımı %97–98, LSTM %9); takım büzülmesi (−2,3 m genişlik, −3,3 m
  derinlik) CVAE örnekleriyle düzelmiyor. Difüzyon tasarımı titremeyi ele almalı. C2ST 15. haftada.
- Bitti (2026-12-01): **Etkileşimsiz ablasyon L4** (a3, A, 3 tohum): etkileşimsiz − a3 = −0,02 m, 8/21 → anlamlı fark yok; A'daki
  kazanç etkileşimden değil (yerel bulgu doğrulandı).
- Bitti (2026-12-01): gerçekçilik Metrica'da (`--veri metrica`, plan `docs/plans/2026-12-01-gercekcilik-metrica.md`): titreme ve
  büzülme tekrarlandı; takım şekli W1'inde CVAE 16/21 (IDSSE 13/21, aynı yön) → AS1'e şekilde zayıf, kısmi destek.
  Metrica'nın kendi eşikleriyle de titreme tutuyor (A aşım Transformer %83 / LSTM %5).
- Bitti (2026-12-02): titreme çıkış biçimi deneyi (L4 eğitim, yerel ölçüm; plan `docs/plans/2026-12-01-titreme-cikis-bicimi.md`):
  **`puruzsuz` (10 kübik B-spline izdüşümü) kazandı** — doğrulama ADE 5,50 (= konum), ivme aşımı %8,9 (konum %97, LSTM %9);
  `adim` elendi (ADE +0,18, aşım %72); sonradan SG yetmiyor (%32). Takım büzülmesi değişmedi → difüzyonun sınavı.
- Bitti (2026-12-03): **transfer L4 3 tohum + L4 ön eğitim** (`--asama o` → `t4`, plan `2026-12-01-transfer-l4-3-tohum.md`;
  Drive'daki `outputs/sonuclar/ayar/*.csv` yerele kopyalanıp `--ozet`): C − A = −0,39/−0,26/−0,22 m (1/3/5 maç, her biri 21/21)
  → AS2 kesin; D 5,49 ≈ C 5,52 (D − C −0,03, 14/21, anlamlı değil) → C önerilen yol. `transfer_grafik.py` artık L4 3 tohum ± bant.
  Metrica ve mini harita L4 transfer modellerine geçti (plan `2026-12-03-metrica-harita-l4-transfer.md`; modeller yerelde
  `outputs/modeller/ayar/transfer/`, `ayar/onegitim/t{t}/`): Metrica A D 5,14 < C 5,19 < Transformer 5,33; tüm L4 Metrica satırları
  yerelde yeniden ölçüldü, Colab'le fark ≤0,001 m.
- Bitti (2026-12-10): **difüzyon** (plan `docs/plans/2026-12-03-difuzyon.md`; `ghostdef.modeller.difuzyon.HayaletDifuzyon`, B-spline
  katsayılarında DDPM/DDIM, v tahmini, S 5, K 20; d1 yerel aday seçimi, d3/d3b L4 3 tohum, A lr varsayılan, B lr 3e-4; modeller
  `outputs/modeller/ayar/d3_v/`, `ayar/d3_v_lr0.0003/`) ve **ana deney sonuçları** (plan `docs/plans/2026-12-07-ana-deney-sonuclari.md`,
  `scripts/ana_sonuclar.py` → `ana_tablo.md/csv` + şekiller, `scripts/ana_mac_takim.py`). IDSSE A ortADE 5,59 / minSADE₂₀ 5,05
  (Transformer 5,63, CVAE 5,62), B 0,96; Metrica A 5,38 (Transformer 5,33, D 5,15) → doğruluk avantajı küçük ve IDSSE'ye özgü.
  **AS1 destekleniyor**: genişlik/derinlik W1 1,29/1,77 (Transformer 2,42/3,42, CVAE 2,22/3,15), ≥20/21; Metrica aynı yön; ivme aşımı
  %12. AS3 (koşul alt kümesi, `saglamlik.py --kurulum`): A'da KG'de Transformer/CVAE'den ~0,06 m daha duyarlı, B'de çok daha sağlam
  ama yine çöker. Düsseldorf savunurken/rakip savunurken anlamlı fark yok. Ayrıntı `docs/deney_notlari.md`.
- Bitti (2026-12-05): **AS3 sağlamlık** (plan `docs/plans/2026-12-05-as3-saglamlik.md`, `ghostdef.saglamlik`, `scripts/saglamlik.py`
  → `saglamlik.csv/png`; yalnız değerlendirme, yerel): A gerçekçi yayın bozulmasında (360 kamera + OU) +0,08–0,12 m; kadraj dışını
  maskelemek ADE'yi ~2× yapar, tahminle doldurmak giderir; PFF ön eğitimi sağlamlık kazandırmıyor (C-og vs A-ref anlamlı fark yok);
  B gürültülü geçmişte çöker (0,6 m medyanda 3,5 m; SG yumuşatma yalnız %20) → yayın girişinde A kurulumu. Difüzyon eklendi (2026-12-10).
- Bitti (2026-12-12): **Tepki veren hücum, Kademe 1** (plan `docs/plans/2026-12-10-tepki-veren-hucum.md`): `ortak=True` ile
  difüzyon + deterministik Transformer savunma + top dışı hücumu maskeli üretir; topa sahip = izden temas (R 1,5 m, K 1;
  `pencere.top_sahibi`). Epoch seçimi karma maskeyle. Adım 1–3 bitti. **r1 eğitimi bitti (2026-12-12):** yerel 7 kat (r1_df, r1_tr,
  r1_ref = d3_v ayarı yerelde) + L4 4 kat (`outputs/modeller/ayar/r1_df_L4/`, `r1_tr_L4/`). **E1** (`outputs/sonuclar/r1_E1.csv`,
  ortADE r1_df − aynı cihaz ref, eşik ≤ +0,05 m): yerel 7 kat ort. −0,01 (5/7) → geçti; L4 +0,06 (2/4); aynı katta cihazlar arası fark
  ±0,1–0,27 m → kat başı gürültü büyük, hüküm kat ortalamasıyla. **Sabır sınaması:** erken epoch seçimi (sabır 8 + gürültülü karma doğrulama)
  ortak Transformer'ı bozuyordu → `en_az_epoch` + `--asama r1s`: r1_tr_s16 (sabır 16, en az 40) ort. −0,20 m; ref_s16 ile E1 Transformer
  +0,03 (`r1_E1_transformer_s16.csv`). Karar (2026-12-12): r1_df yeniden eğitilmez (kural yalnız Transformer'a; raporda not). **E2–E5** (`scripts/tepki_degerlendir.py`
  → `outputs/sonuclar/tepki_*`, `hayalet_harita.py --ortak`): **Kademe 1 KALDI** (E1 genişlik W1 +0,35 m > 0,25; E3 ivme %20,1 > 20,
  saha dışı %1,54 > 0,5) → hayalet için d3_v kalır. E2 geçti (savunmayı kullanıyor 7/7), çarpışma geçti, E4 boşluk testi kısmi
  (boşluğa yaklaşmıyor), AS1 karşılığı kısmi (derinlik 6/7, genişlik 3/7). **Kademe 1b** (2026-12-14, plan `docs/plans/2026-12-12-kademe1b-iyilestirme.md`,
  sonradan iyileştirme, ayrı raporlanır): çıkarımda saha izdüşümü (`saha_izdusum`) + ince ayar `r1b_df_l0.04` (yalnız savunma maskesi %50,
  ivme cezası λ 0,04) → test `tepki1b_*`: E2 + E3 geçti (ivme %14,9, saha dışı 0), E1 derinlik W1 +0,43 kaldı (genişlik +0,16 geçti),
  E4/AS1 kısmi → hücum üretiminde r1b kullanılabilir, hayalet savunma d3_v. Daha çok DDIM adımı ivmeyi kötüleştiriyor (S10 %27,6). Difüzyon pencere uçlarında hız sıçraması (deney notları). Bu iş için
  laptop RTX 5070 L4'ten ~3× hızlı (epoch süresi); 3D görünüm GPU boşken ~144 fps (Chrome için Windows grafik ayarı "yüksek performans"). IDSSE DFL olay damgaları temastan ±1 s gürültülü
  (veri notları) → olayla kare düzeyi iş senkronizasyon ister.
- Bitti (2026-12-11): **Oyuncu gözü 3D v1** (`web3d/`, `scripts/sahne3d_aktar.py`; plan `2026-12-10-oyuncu-gozu-3d-v1.md`):
  `python -m http.server` → `web3d/index.html?veri=/outputs/sahne3d/J03WOH_seg101.json`; etkileşim kullanıcı denetiminde.
- Bitti (2026-12-11/12): **Gerçekçi 3D v2** (plan `docs/plans/2026-12-11-gercekci-3d-v2.md`; `web3d/main.js`, `oyuncular.js`, `saha.js`,
  `stadyum.js`, `scripts/mixamo_glb.py`, varlıklar `web3d/assets/` gitignore'da, lisanslar `web3d/LISANSLAR.md`): Mixamo Shannon + 10 klip GLB
  (+LOD), Catmull-Rom ara değer, mevkiye göre 1–11 numara + Türkçe mevki adı, hayalet bağ şeridi/halka/etiket, yayın/oyuncu gözü/serbest
  kamera; hayalet pencere birleştirme Hann + pencere başına aynı gürültü (`hayalet_uret`, sıçrama max 73→13 m/s, p99 7,5). Adım 3
  (saha/stadyum) Antigravity'de. fps GPU boşken (2026-12-17, 1920×868, 144 Hz ekran): yüksek yayın 140 / göz 137 / serbest 128, düşük 143–144 → hedef ≥50 geçti, stadyum hafifletme gerekmez.
- Bitti (2026-12-14): **Pas isabet modeli** (plan `docs/plans/2026-12-14-pas-modeli.md`; `ghostdef.data.pas`, `scripts/pas_veri.py` →
  `data/processed/pas/{pff,sb}.npz`; `ghostdef.modeller.pas`, `scripts/pas_egit.py` → `outputs/sonuclar/pas_*.csv`, OOF `outputs/pas/`). Açık oyun:
  PFF olay anlık görüntüsü (pas+orta, 61 218; anlık görüntü = pas anı, hız yok) + SB 360 (54 307); PFF–SB eşleme zaman tabanlı 52 189 çift;
  PFF 'U' kodu dışlandı. Maç bazlı 8 kat (8 test / 8 iç doğrulama / 48 eğitim). OOF log-loss/AUC: PFF Transformer 0,299/0,885 ≈ HGB 0,304/0,881;
  SB hedefli 0,224 sızıntılı (`end_location`) → SB için hedefsiz 0,314/0,868 raporlanır; sıcaklık ölçekleme ~etkisiz. Tohum testi (3 tohum,
  `scripts/pas_tohum.py`): Transformer PFF 0,298 ± 0,002 (21/24 kat×tohum HGB'den iyi), SB hedefsiz 0,312 ± 0,001 (24/24). **P2 görünürlük** (`scripts/pas_gorunurluk.py`, 51 870
  eşleşen pas, aynı satırlar): PFF tam 0,282 / kadraj içi +0,001 / yalnız VISIBLE +0,002 → görünmeyen oyuncu katkısı çok küçük; SB hedefsiz +0,022,
  SB + PFF hedefi −0,009 (24/24, nedeni açıklanmadı). Eşleşen paslar ~0,015 iyimser (seçim yanlılığı). Adım 1–4 bitti. **P3 hayalet bağı** (2026-12-15, `scripts/pas_hayalet.py` → `pas_hayalet*.csv/png`; 52 198 pas, d3_v K20): log-loss
  gerçek (işlenmiş) 0,253 < hayalet difüzyon 0,262 < deterministik hayalet 0,267 < savunmasız 0,271 → hayalet savunmasız→gerçek log-loss açığının ~%54'ünü kapatır (önceki "%45" kalan paydı, 2026-12-16 düzeltildi),
  difüzyon deterministikten anlamlı iyi; Δ küçük (std 0,057), sinyal başarısız paslarda; takım Δ ≤0,02 (tipikten sapma, kalite değil).
- Pas modeli adayları: `docs/literatur_aday_pas.md` (15 aday); onaylanan 11'i kayda ve tabloya eklendi (2026-12-11); kalanlar eklenmedi.

## Bekleyen işler
- **Colab L4 sırası (2026-11-29 kararı; 600 ek birim alındı):** CVAE c3 (bitti) → etkileşimsiz ablasyon (plan
  `docs/plans/2026-11-29-etkilesimsiz-l4.md`, defter `notebooks/colab_etkilesimsiz.ipynb`, bitti) → transfer L4 3 tohum (bitti) → difüzyon son koşuları (bitti). Planlı Colab işi yok. Difüzyon geliştirme/aday seçimi yerelde (seçim kuralı L4 modeline referans vermemeli), son koşular L4.
  L4 gerektirmeyen (tüm modeller aynı cihazda değerlendirilirse): AS3 değerlendirmesi, pas modeli.
  Colab'de aynı anda tek GPU oturumu açılabiliyor; oturum düşünce VM sıfırlanır (hücre 1–4 yeniden).
- Sırada: C2ST (15. hafta); sinematik Blender render + maç modu (plan `docs/plans/2026-12-14-sinematik-render-mac-modu.md`). Ek hedef 1 Kademe 1 bitti (kaldı). **Karar (2026-12-16): ek hedeflerde öncelik
  1) tepki veren hücum Kademe 2 (kapalı döngü), 2) video girişi (SoccerNet-GSR); korner en sonda.**
- Bitti (2026-12-17): **Kademe 2 kapalı döngü** (plan `docs/plans/2026-12-17-kademe2-kapali-dongu.md`, `scripts/kapali_dongu.py` →
  `kademe2_*`; 20 s, 5 s pencere / 3 s adım, DDIM zamansal doldurma, yumuşak yönlendirme + Hann geçiş, B2): **KALDI** (iki kol). Dikiş çözüldü
  (aşım %71–77 → %8–14), ADE büyümüyor, takım alanı çökmüyor; kalan: tek pencere pürüzlülüğü (ortak ivme %17–27), hayalet çarpışma 1,26–1,41×,
  şekil kayması (ortak genişlik +0,78, hayalet derinlik +0,29 m). "Kapalı < açık" ölçütü adil değildi (açık döngü 16 pencere ortalaması).
  **Kademe 2b yapılmayacak** (Faruk kararı 2026-12-20: ana sorun ortak ivme pürüzlülüğünü çözmüyor, testten sonra ölçüt değişimi metodolojik risk; raporda gelecek çalışma).
- Bitti (2026-12-17): **Korner / ortalanan serbest vuruş** (Ek hedef 5, plan `docs/plans/2026-12-17-korner-duran-top.md`, `scripts/korner_*.py`,
  `ghostdef.data.korner` → `korner_*`; tek an, PFF 567 korner + 208 SV eğitim/doğrulama 4 kat, IDSSE 50 korner + 12 SV test, vuruş karesi
  tracking'den — DFL damgası medyan 1,5 s erken). Eşleştirilmiş hata korner PFF/IDSSE: rol ort. 4,35/3,99 · Transformer 3,44/3,84 · difüzyon
  4,22/5,45 (minK 3,07/3,89) · adam adama 6,68/6,54. Transformer PFF'de açık iyi, IDSSE kornerde fark anlamsız; difüzyon ne doğru ne daha
  gerçekçi (H1 yok); direk ölçütü bilgisiz. Ayar turu (K3b, lr 1e-3, DDIM 25; `korner_*_ayarli`): PFF korner 4,15, IDSSE 5,71
  (ayarsızdan kötü) → hüküm değişmedi, en iyi Transformer. Keşif amaçlı; 3D sahne Transformer ile (`korner_sahne3d.py`); uçuş sahneleri `korner_ucus_*.json` (vuruş sonrası 5 s d3_v, geçiş 2,5–3,5 s, yalnız görsel; Faruk izledi 2026-12-17). Koşular durdurulabilir (`outputs/korner/DURDUR`, `--devam`).
- Bitti (2026-12-18): **Video girişi (Ek hedef 4, V1–V6)** (plan `docs/plans/2026-12-16-video-girisi.md`, `ghostdef.data.{gsr,gsr_on,video_giris}`, `scripts/{gsr_isle,video_degerlendir,video_model_doldur,video_hayalet}.py` → `video_*.csv/png`). **GSR V4 test** (54 klip; `096` Colab p5'ten çıkmadı; 7 kat × 3 tohum, kurulum A): eşleşen konum hatası medyanlarının medyanı 0,81 m (eşleşme medyan %44,7); ΔADE (video − etiket, tüm pencereler) şablon doldurmada Difüzyon +2,67 ± 0,09 m / Transformer +3,02 ± 0,17 m; `r1b` ortak model doldurma `kisa` ile Difüzyon **+2,41 ± 0,08 m** (−0,27 m kazanç, 7/7 kat, 19/21 kat×tohum — dev kazancı tekrarlandı), Transformer +2,99 m (testte anlamlı kazanç yok). Gözlenen pencerelerde (hücum gözlenen ≥0,5) Difüzyon ΔADE +0,85 (`kisa` +0,73), doldurulanlarda +3,07 (+2,84) → bozulmanın ana kaynağı kadraj dışı eksiklik; **AS3 simülasyonu (+0,15 / +0,09 m) gerçek video bozulmasını ~18–35× hafife alıyor**. 12 m/s sıçrama süzgeci testte ADE'yi ~0,15 m kötüleştirdi. **SoccerTrack v2** sabit panorama (4096×1080) alan kaymasından çıkarıldı (1–7/22 tespit, kalibrasyon ıraksaması; raporda sınırlılık). **V5 etiketsiz yayın videosu** (`trt_euro24_final.mp4`, 720p, 5:06 / 7655 kare): `scdet` 41 kesme, dev eşikleriyle %45,7 geniş açı (15 parça ≥5 s, 120,4 s), 61 atılan (148,1 s; çoğu `az_oyuncu` yakın plan/tekrar). Darboğaz TrackLab'in seyrek top tespiti (geniş açının %20,2'si, 707 kare): 13/15 parçada pencere yok; katı kuralda (top boşluk ≤1 s, hücum gözlenen >0,5) 0 bölüm (parça 4 oran 0,480); gevşek demo koşusunda (`--top-bosluk-s 2.0`) 1 bölüm (`video_trt_gevsek_p04_b1`, 8,0 s, oran 0,486 → `outputs/sahne3d/video_trt_gevsek_p04_b1.json` + mini harita GIF/MP4).
- Bitti (2026-12-19): **C2ST (çekirdek değerlendirmenin son halkası)** (plan `docs/plans/2026-12-19-c2st.md`, `ghostdef.c2st`, `scripts/c2st.py`, `tests/test_c2st.py` 5/5 → `c2st_{kat,ozet,onem}.csv`, `c2st_ozet.png`; yerel RTX 5070, saf `fp32`, 52 dk). Kurulum A, 2 yönlü maç-yarısı bölmesi (`period 1 ↔ 2`), Gerçek vs. Gerçek kontrolü AUC `0,502/0,501/0,489` (sızıntı yok). **HGB (tümü):** tüm modeller `0,999–1,000` (`ivme_asim` permütasyon önemi 1. → mikro-ivmede hiçbir model ayırt edilemez değil). **HGB (şekil+bağlam) & 1D-CNN — AS1 kesin destek:** IDSSE'de **Difüzyon (`K=1`) `0,821 / 0,648`** (ACC %60,3) vs. CVAE `0,952 / 0,743`, Transformer `0,943 / 0,785`, Transformer pürüzsüz `0,956 / 0,789`, LSTM `0,956 / 0,811` (şekil 21/21 & 7/7, CNN 19–20/21 & 7/7); `Difüzyon (örnek ort., K=20)` `0,912 / 0,706`'ya kötüleşiyor (7/7, 6/7 → gerçekçilik tek örnekte); Metrica sıfır atışta (tohum 0, 7×3) aynı yön 7/7 (`Dif. 0,909 / 0,849` vs `0,956–0,968 / 0,912–0,938`).
- Bitti (2026-12-20): **Video girişi V7 (yerel RTX 5070 futbol ön ucu) + Yerel FastAPI Web Entegrasyonu** (plan `docs/plans/2026-12-19-video-v7-fastapi.md`, `ghostdef.data.{video_onuc,yuva_hizala,pnlcalib}`, `ghostdef.servis.video_servis`, `ghostdef.web.app`, `scripts/{video_v7_indir,video_v7_gsr,video_hayalet_v7,video_v7_grafik,web_sunucu}.py` → `video_v7_*.csv/png`, `outputs/sahne3d/video_v7_trt_*.json`). **Yerel ön uç** (`torch 2.11+cu128`, `3,22 GB` VRAM): `martinjolif` YOLO11m + YOLO11n-ball (`imgsz=1280`) + `boxmot` BoT-SORT + `PnLCalib` (`SV_kp`+`SV_lines`, `fp32`, `kalib_adim=5`, `line_esik=0,50`) + ağırlıklı iz-ortalamalı L2 `SigLIP` KMeans(2) + V7.3 (`top_suz`, `hucum_yonu_parca`, `min_sahip_pay=0,65`, Macar `yuva_hizala`). **GSR 54 test klibi** (V4 ile birebir protokol, 7 kat × 3 tohum, kurulum A): süre `89,6 s/klip` (`8,40 fps`, ~11,4× hızlanma), eşleşme med. `%44,7 → %80,5` (+35,8 puan), konum med. `0,81 → 0,60 m`, 25 Hz top `%51,2` (10 Hz süz. med. `0,95 m`); **ΔortADE** Difüzyon `r1b kisa` **`+2,414 → +0,701 ± 0,084 m`** (3,44× düşüş; gözlenen `+0,519`, doldurulan `+0,909 m`), Transformer **`+2,988 → +0,900 ± 0,064 m`** (3,32× düşüş). Sıfır-etiket `v7_tam_kisa` (35 klip) sahip-doğru 15/35 klipte `+0,47 m`, kararsız sahip 15/35 klipte 180° ters dönme (`+28,65 m`). **TRT kesiksiz tam-maç kesiti** (`Trabzonspor U19 – Barcelona U19`, 75 s 1080p): `235,2 s` (`7,97 fps`), `kalib_ok %100`, 25 Hz top `%72,1` (V5 `%20,2`), katı kuralda **4 bölüm / 32,0 s / 20 pencere** (V5 `0` bölüm), `4/4` `web3d dogrula()` OK. **FastAPI + Tarayıcı:** web'den bağımsız saf Python servis (`video_servis.py`, GPU kilidi + `ilerleme_cb`, Streamlit'e taşınabilir) + yerel sunucu (`python scripts/web_sunucu.py` → `http://127.0.0.1:8000`) + `web3d/index.html` ve `main.js`'e dokunmadan gömülü 3D oynatma (`src/ghostdef/web/static/`); 14 s TRT kırpma canlı SSE + RTX 5070 testi `63,2 s`'de geçti (50/50 test yeşil).
- Bitti (2026-12-20): **Tam maç modu + pas sekmesi + arayüz yeniden tasarımı** (planlar `docs/plans/2026-12-20-mac-modu.md`,
  `2026-12-20-mac-modu-2-pas-ekler.md`, `2026-12-20-arayuz-yeniden-tasarim.md`). Maç modu (`scripts/mac_aktar.py` → `outputs/mac3d/J03WOH.{json,bin}`,
  `web3d/mac.{html,js,css}`; yalnız J03WOH): şema v2 tam maç 54 886 kare (10 Hz, %50,3 canlı, ölü toplar ham veriden, `canli` alanı), hayalet savunma d3_v
  + hayalet hücum r1b (yalnız üretilen hücumcular); 43,5 MB / gzip 10,6 MB. Pas modülü ayrı sekme (`/outputs/pas_demo`). **Arayüz** impeccable ile
  "Biçilmiş çim ve tebeşir" (Faruk seçti): iki eşit kol Tracking verisi / Video girişi + kalite notları + kaynak rozeti; biçme şeridi zaman çizgisi;
  katlanır lejant; fontlar yerel (OFL, `static/fonts/`); kurallar `DESIGN.md` + `.impeccable/design.json`, ürün `PRODUCT.md`. **Video sahnelerinde yalnız
  görüntü yumuşatması** (`web3d/main.js`: oyuncu adımı ≤10 m/s ileri–geri ort. + Gauss σ 0,2 s, top muaf; düğmeyle kapanır): >12 m/s adım %5,5 → %0,
  hamdan medyan sapma 0,19 m; ölçümler ham veriyle. Statik dosyalar + kök sayfa `Cache-Control: no-cache` (eski JS modülü önbellek tuzağı).
- Bitti (2026-12-20): **Rapor taslağı** (plan `docs/plans/2026-12-20-rapor.md`; `docs/rapor/*.md` → `scripts/rapor_uret.py` (Word COM) →
  `docs/rapor/Bitirme_Raporu_Faruk_Akbayrak.docx`, 69 sayfa = 10 roma + 58 + 1; 11 ek / 39 çizelge Ekler'de; 46 kaynak; grafiklerde ondalık virgül
  `ghostdef.grafik`). R4 (sayıların CSV'lerle son kontrolü + `inceleme`) bekliyor.
- **DEVAM NOKTASI (2026-12-20):** Çekirdek + ek hedefler, web arayüzü ve rapor taslağı bitti. Sıradaki: (1) rapor R4 son kontrolü ve Faruk'un okuması,
  (2) demo videosu (FastAPI + maç modu + TRT V7), (3) final sunumu.
  Açık: commit edilmemiş büyük değişiklik seti (commit yalnız Faruk isteyince), `vurus_once` mp4 (A11), IDSSE/GSR lisansları birincil kaynaktan doğrulanmadı,
  PFF veri atıf biçimi eksik, rapor yinelenen kaynak uyarısı (Anzer ve Bauer 2022).
