# Deterministik Transformer + PFF ön eğitim hattı — hafta 6

Tarih: 2026-11-05 · Durum: tamamlandı (2026-11-18); sapmalar: batch 64 + bf16, PFF adım 10 + TembelYigin (bkz. deney notları)
Takvim satırları: "Deterministik Transformer hayalet modeli" (6–7), "PFF ile ön eğitim hattı" (6).
Dayanak: LSTM planı (`2026-11-03-lstm-baseline.md`) ve altyapısı; taslak 6.2 ("ajanlar arası ve zaman boyunca
dikkat; AgentFormer / baller2vec benzeri; FootBots futboldaki deterministik referans").

## Çıta (7 kat, şablon yuvaları, son 3 s)
- A (hayalet): topa göre rol ort. 9,85 m · **LSTM 5,84 ± 0,38 m** (FDE 6,03)
- B (tahmin): sabit hız 1,80 m · **LSTM 1,15 ± 0,05 m** (FDE 2,68)

Model zincirinde Transformer'ın eklediği tek yetenek **oyuncular arası etkileşim** (LSTM'de savunmacılar
birbirini görmüyor). Başarı bu farkla ölçülür.

---

## Bölüm T — Transformer (IDSSE)

### Kararlar (önerilen)
1. **Ayrışık (factorized) dikkat.** Jeton = (oyuncu, kare): 11 hücum + 11 savunma yuvası + top = 23 ajan × 50
   kare. Her blok = **zaman dikkati** (ajan başına, 50 kare üzerinde) + **sosyal dikkat** (kare başına, 23 ajan
   üzerinde). Tam dikkate (1150 jeton) göre bellek/süre ~20 kat az, 8 GB'ye rahat sığar; baller2vec / FootBots
   / AgentFormer'ın ayrışık sürümleriyle aynı fikir.
2. **Jeton girdisi:** konum (x, y) [0,1] + top için z/10 + "gözlendi" biti + "veri var" biti → doğrusal
   gömme (d = 128); **ajan gömmesi** (hücum yuvası 11 + savunma yuvası 11 + top = 23 satır; şablon yuvaları
   anlamlı olduğu için) + **kare gömmesi** (50, öğrenilen). Rol kodu (`rol`) kullanılmaz → PFF/DFL kod sözlüğü
   farkı transferde sorun olmaz.
3. **Savunma jetonları:** A'da savunma konumu hiç verilmez — savunma jetonları yalnız yuva + kare gömmesinden
   oluşan sorgulardır, hücum/top ve birbirleriyle dikkat yoluyla bilgi alır. B'de ilk 20 karede gözlenen konum
   girer, sonraki kareler A gibi sorgu (gözlendi = 0).
4. **Maskeleme:** eksik oyuncu (mask = 0) sosyal dikkatte anahtar olarak maskelenir (key padding), kayba girmez.
   Zaman dikkati çift yönlü (hayalet tüm pencerenin hücum hareketine koşullu; LSTM ile aynı bilgi kümesi).
5. **Çıktı başlığı:** savunma jetonlarından doğrusal → (x, y). A: mutlak konum (normalize, başlangıç saha
   ortası). B: **sabit hız tahmini + kayma** (LSTM-B'deki onaylı karar) — geçmiş kareler girdiden kopyalanır.
6. **Boyut:** d 128, 4 başlık, 4 blok (blok = zaman + sosyal katman), FF 256, dropout 0,1, Pre-LN.
   ≈1 M parametre (LSTM ≈0,6 M; kapasite farkı küçük tutulur ki fark etkileşimden gelsin).
7. **Eğitim:** mevcut `ghostdef.egitim` (maskeli Öklid kaybı, erken durdurma, kayıt). Transformer için
   **doğrusal ısınma** eklenir (ilk 2 epoch) + kosinüs; lr 3e-4, batch 128, en çok 60 epoch, sabır 8. Tek tohum.
   bf16 otomatik karışık hassasiyet yalnız süre sorunu çıkarsa (önce fp32).
8. **Ablasyon (tek, ucuz):** "etkileşimsiz Transformer" — sosyal dikkatte savunma→savunma bağlantıları
   maskelenir (savunmacı yalnız hücum + topu görür). LSTM ile Transformer farkının mimariden mi etkileşimden mi
   geldiğini ayırır. Yalnız kurulum A, 7 kat.

### Adımlar
1. `src/ghostdef/modeller/transformer.py`: `HayaletTransformer(kurulum, d=128, baslik=4, blok=4, ...,
   savunma_etkilesim=True)`; `forward(yigin) → [B,1,50,11,2]` metre (mevcut arayüz).
2. `ghostdef.egitim`: `EgitimAyari.isinma` (epoch) + LambdaLR; varsayılan 0 → LSTM davranışı değişmez.
3. `scripts/transformer_egit.py`: `lstm_egit.py` kalıbı (`--kurulum`, `--kat`, `--epoch`, `--devam`,
   `--etkilesimsiz`); şablon varsayılan; `betik_calistir(main)`. Çıktı `outputs/modeller/transformer/…`,
   `outputs/sonuclar/transformer_idsse.csv` (ablasyon ayrı model adıyla aynı CSV'ye).
4. Testler `tests/test_transformer.py`: çıktı şekli (A/B); A savunma konumunu görmüyor; B gelecek savunmayı
   görmüyor; maskeli oyuncunun konumu diğer çıktıları etkilemiyor; etkileşimsiz modda bir savunma jetonunun
   değişmesi diğer savunma çıktılarını etkilemiyor; küçük sentetik veride aşırı öğrenme; kaydet/yükle.
5. Koşu: 7 kat × A, B (+ A etkileşimsiz). Tahmin: kat başına 5–10 dk → toplam 2–3 saat (arka planda).
6. Kapanış: `docs/deney_notlari.md` (tablo + kat başına), `sonuc_tablosu.py` çıktısı, takvim, CLAUDE.md.

### Başarı ölçütü
- A: ADE < 5,84 m (LSTM-A); B: ADE < 1,15 m ve FDE < 2,68 m (LSTM-B).
- Geçemezse: önce sızıntı/maske/ısınma kontrolü, sonra etkileşimsiz ablasyonla karşılaştırma; olumsuz sonuç da
  raporlanır (taslakta deterministik modelin ortalamaya çökmesi zaten beklenen bir sınır).

---

## Bölüm Ö — PFF ön eğitim hattı

Amaç: Transformer'ı PFF'de eğitip IDSSE'de değerlendirebilen hat. Transfer koşulları A–D'nin (taslak 6.4) tam
koşusu 8. haftanın işi; bu hafta hat + görünürlük ablasyonu.

### Kararlar (önerilen)
1. **Dataset `gorunur` desteği:** `PencereVeriSeti(..., klasor=VERI_KOK/"pff")` npz'deki `gorunur` [N,23]'ü
   `yigin()`'e ekler (IDSSE'de `gorunur = mask`). Şablon `yeniden_sirala` `gorunur`'u da taşır.
2. **Görünürlük nasıl kullanılır (üç ayrı düğme):**
   - *pencere eşiği:* pencerede savunma yuvalarının ortalama görünür oranı ≥ e olan pencereler ({0; 0,5; 0,7}
     ablasyonu, veri notlarındaki öneri);
   - *maskeli kayıp:* kayıp/metrik yalnız VISIBLE savunma konumlarında (P1: ESTIMATED ≈1,7 m daha kötü);
     varsayılan açık;
   - *giriş kanalı:* jeton girdisindeki "veri var" yanına "görünür" biti (hücum ESTIMATED konumları girdi olarak
     kalır, model güvenilirliği bilir); IDSSE'de hep 1.
3. **Şablon kalecisi düzeltmesi:** `sablon` kaleciyi `TW` yanında PFF'nin `GK` koduyla da tanır (açık kontrol);
   IDSSE davranışı değişmez (test).
4. **Bölme:** PFF 64 maç → 56 eğitim / 8 doğrulama (maça göre, sabit tohum, turnuva aşamasına göre tabakalı
   değil — basit). Test her zaman IDSSE.
5. **Şablon seçimi (transfer için ön karar):** ön eğitimde şablon PFF eğitim maçlarından öğrenilir. İnce ayarda
   yuva anlamı aynı kalsın diye **8. haftada tüm koşullarda (A dahil) aynı PFF şablonu** kullanılması önerilir
   — bu hafta yalnız hattın bunu desteklemesi gerekiyor; nihai karar transfer planında.
6. **Ön eğitim ablasyonu (bu hafta):** Transformer-A, PFF'de eğitilir (eşik ∈ {0; 0,5; 0,7}, maskeli kayıp açık),
   **ince ayarsız** IDSSE'nin 7 maçında test edilir (taslaktaki koşul B'nin ilk sürümü). Seçim ölçütü IDSSE
   değil PFF doğrulaması → IDSSE testine dokunulmadan eşik seçilir; IDSSE sayıları yalnız raporlanır.
   Tahmin: koşu başına 30–60 dk.

### Adımlar
1. `pencere.py`: `gorunur` alanı, `gorunur_esik` filtresi; `egitim.kayip/degerlendir`: isteğe bağlı
   `gorunur` maskesi (`EgitimAyari.kayip_gorunur`).
2. `sablon.py`: kaleci kodları {TW, GK}; `yeniden_sirala` `gorunur`'u taşır.
3. `transformer.py`: giriş kanalına görünür biti.
4. `scripts/onegitim.py`: PFF 56/8 bölmesi, şablon PFF'den, eşik argümanı → `outputs/modeller/onegitim/<ad>.pt`;
   `--test-idsse` ile 7 IDSSE maçında değerlendirme → `outputs/sonuclar/onegitim_idsse.csv`.
5. Testler: `gorunur` IDSSE'de mask'a eşit; eşik filtresi; maskeli kaybın ESTIMATED hedefi yok sayması;
   şablonun PFF GK'yı kaleci yuvasına koyması; GPU belleği (PFF tamamı yığın olarak) kontrolü.
6. Kapanış: veri/deney notları, takvim, CLAUDE.md.

### Başarı ölçütü
- Hat uçtan uca çalışıyor: PFF'de eğitim, IDSSE'de ince ayarsız test, üç eşik koşusu tamam.
- PFF yığını GPU'ya sığıyor (tahmin ~0,5 GB) ya da parça parça yükleme gerekiyorsa not edilir.
- Sonuç ne çıkarsa çıksın (ince ayarsız PFF → IDSSE kötü olabilir) raporlanır; 8. hafta için eşik seçilmiş olur.

## Kapsam dışı
Transfer koşulları A–D'nin tamamı ve 1/3/6 maç ince ayar (8–9. hafta), CVAE/difüzyon, hiperparametre araması,
çoklu tohum, Metrica testi (P3, 7–8. hafta; Transformer modelleri hazır olunca), veri artırma, bf16 zorunluluğu.

## Riskler
- **Isınma/lr hassasiyeti:** Transformer LSTM'den hassas; ilk katta kayıp patlarsa lr 1e-4'e inilir (belgelenir).
- **Süre:** 7 kat × 3 koşu + 3 ön eğitim ≈ 5–6 saat GPU; arka planda, kat başına CSV yazımıyla kesintiye dayanıklı.
- **PFF bellek:** tüm PFF penceresi tek yığında GPU'ya sığmazsa CPU'da tutulup batch başına aktarılır.
- **Şablon tutarlılığı:** PFF ve IDSSE şablonları farklıysa transferde yuva anlamı kayar → karar 5.
