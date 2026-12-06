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
Ek hedefler: 6) sadeleştirilmiş oyuncu gözü 3D görünüm (Three.js) 7) pas isabet modeli
(StatsBomb 360 + PFF) 8) yayın görüntüsünden giriş (SoccerNet sn-gamestate hazır kodu)
Kapsam dışı: fotogerçekçi görüntü, takıma özel taktik model, RL ile "optimal" savunma,
video modellerini sıfırdan eğitmek, gerçek zamanlı sistem, telifli yayın görüntüsü.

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
- Git: gizli repo github.com/fakbayrak/ghost-defense (main). `data/` ve `outputs/` (yalnız `sonuclar/`, `sablon/`
  hariç) izlenmez; ham veri, model ağırlıkları ve loglar asla commit'lenmez.
- Yığın: Python, PyTorch, kloppy, floodlight, statsbombpy, mplsoccer, Three.js.
- Ürettiğin tüm belgelerde Türkçe karakterler (ö, ü, ş, ç, ğ, ı, İ) doğru görünmeli.

## Tamamlananlar (Kasım 2026 başı)
- Literatür taraması bitti: tabloda 21 makale (en yeniden en eskiye), yedekte 18.
  Tek doğru kaynak `docs/literatur_kayit.json`; tabloyu `python -I scripts/literatur_tablosu_guncelle.py`
  yazar (biçimi korur). Yeni makale yalnız onayımla eklenir; uydurma bilgi yok,
  emin olunmayan "doğrulanmadı" diye işaretlenir. Pas modeli makaleleri 11. haftada eklenecek.
- Taslak v0.3 danışman onaylı; güncel dosya v0.4 (`docs/Proje_Taslagi_Hayalet_Savunma.docx`,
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
- Koşuyor (2026-12-03): **difüzyon (kritik yol)**, plan `docs/plans/2026-12-03-difuzyon.md` (A + B, Metrica, koşullu CFG dahil).
  `ghostdef.modeller.difuzyon.HayaletDifuzyon`: Transformer omurgası (`kodla()`), gürültü B-spline katsayılarında (taban A saha ortası,
  B sabit hız), x0/v tahmini, DDIM; S ∈ {5,10,20} eğitim sonrası doğrulamada. `transformer_egit.py --difuzyon`. Yerel aday seçimi
  `ayar_turu.py --asama d1` arka planda (~16 sa, günlük `outputs/ayar_gunluk/d1_ana.log`); sonra `--ozet` → kazanan → d3 (L4, yazılacak).
  Yerel süre: epoch ~62 s, eğitim sonrası değerlendirme ~7 dk/kat. d1 bitti (2026-12-04): **v kazandı** (doğ. minSADE 5,06 vs x0 5,32,
  ortADE 5,51 < 5,60 → CFG yok); en iyi epoch 4/7 katta ≥45 → d3 epoch ≤100 (onaylı). d3 (`colab_difuzyon.ipynb`, L4, 3 paralel,
  B işi 4–6 sa, A işi 3–4,5 sa): 2026-12-06 akşamı 19/35 bitti (B t0 lr 1e-4 ve 3e-4 7'şer kat tamam → lr seçimi `--ozet`'te;
  A t0 5/7, A t1–2 0/14). VM iki kez düştü (12-05, 12-06); L4 yoğunlukta Colab T4'e düşüyor → T4'ü sil, ayarı L4'e geri al, yeniden dene.
  Ön uç "Bağlanıyor" derken VM çalışmaya devam edebilir (işlem birimi düşüşü ve Drive CSV'leri kanıt).
- Bitti (2026-12-05): **AS3 sağlamlık** (plan `docs/plans/2026-12-05-as3-saglamlik.md`, `ghostdef.saglamlik`, `scripts/saglamlik.py`
  → `saglamlik.csv/png`; yalnız değerlendirme, yerel): A gerçekçi yayın bozulmasında (360 kamera + OU) +0,08–0,12 m; kadraj dışını
  maskelemek ADE'yi ~2× yapar, tahminle doldurmak giderir; PFF ön eğitimi sağlamlık kazandırmıyor (C-og vs A-ref anlamlı fark yok);
  B gürültülü geçmişte çöker (0,6 m medyanda 3,5 m; SG yumuşatma yalnız %20) → yayın girişinde A kurulumu. Difüzyon d3 sonrası eklenecek.

## Bekleyen işler
- **Colab L4 sırası (2026-11-29 kararı; 600 ek birim alındı):** CVAE c3 (bitti) → etkileşimsiz ablasyon (plan
  `docs/plans/2026-11-29-etkilesimsiz-l4.md`, defter `notebooks/colab_etkilesimsiz.ipynb`, bitti) → transfer L4 3 tohum (bitti) → difüzyon son koşuları. Difüzyon geliştirme/aday seçimi yerelde (seçim kuralı L4 modeline referans vermemeli), son koşular L4.
  L4 gerektirmeyen (tüm modeller aynı cihazda değerlendirilirse): AS3 değerlendirmesi, pas modeli.
  Colab'de aynı anda tek GPU oturumu açılabiliyor; oturum düşünce VM sıfırlanır (hücre 1–4 yeniden).
- Sonra difüzyon, AS3 kamera maskeleri (10. hafta).