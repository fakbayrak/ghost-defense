# Metrica okuyucusu + sıfır atış testi (P3) — hafta 7–8

Tarih: 2026-11-20 · Durum: onaylandı (2026-11-20)
Dayanak: `2026-11-05-metrica-statsbomb.md` (karar 9–10, adım 5–6; P1/P2 bitti). Bu plan P3'ün uygulama ayrıntısı;
oradaki kararlar geçerli, aşağıda yalnız yeni/netleşen kısımlar var.
Takvim satırı: "Metrica okuyucusu + sıfır atış testi" (7–8, satır 54). Ham veri hazır: `data/raw/metrica/` (3 maç).

## Amaç
Eğitilmiş modelleri (hiç yeniden eğitmeden) üçüncü bir sağlayıcı/ligde test etmek: IDSSE'de eğitilen modeller
alan dışına ne kadar genelleşiyor, PFF ön eğitimi (transfer C/D) bu genellemeye katkı veriyor mu?

## Kararlar
1. **Okuyucu** `ghostdef.data.metrica.yukle(mac_id) -> HamMac`, kimlikler `metrica_1..3`.
   - İzleme: Oyun 1–2 kloppy `metrica.load_tracking_csv`, Oyun 3 `metrica.load_tracking_epts`. Koordinat (0,0) sol üst
     → y ters, 105×68 m; 25 Hz.
   - **Olaylar kloppy'siz:** Oyun 1–2 CSV (pandas), Oyun 3 JSON (ham) → tek iç tablo `[kare, dönem, takım, tür, alt tür]`.
     (kloppy'nin Metrica olay okuyucusu yalnız JSON'u destekliyor; iki yolu tek tabloda birleştirmek daha az kod.)
   - **Ölü top:** `BALL OUT` → sonraki `SET PIECE` başlangıcına kadar ölü; ayrıca top NaN ise ölü. İki kuralın uyuşma
     oranı kontrol raporuna.
   - **Sahiplik:** topla yapılan son olayın takımı (PASS, CARRY, SHOT, RECOVERY, SET PIECE); BALL LOST / CHALLENGE
     sahipliği değiştirmez. Olay aralığı (başlangıç–bitiş karesi) boyunca ileri doldurma.
   - Top z yok → 0; `gorunur` = None (IDSSE gibi); `rol` = "?" → kaleci ve hücum yönü mevcut yedek yoldan
     (`ev_saga_hucum` ağırlık merkezi, şablonda kendi kalesine en yakın).
2. **İşleme:** `veri_isle.py --kaynak metrica` → `data/processed/metrica/*.npz` + `kontrol_raporu.json` (segment, dakika,
   hız p99,9, ölü top kural uyumu, sahiplik değişim sayısı). Mini harita 1 Metrica segmenti (gözle kontrol).
3. **Test edilen modeller (hepsi kayıtlı, yeniden eğitim yok):**

   | Model | Kurulum | Kaynak | Şablon |
   |---|---|---|---|
   | Topa göre rol ort., sabit hız | A/B, B | IDSSE kat eğitim maçlarından fit | kat şablonu |
   | LSTM (şablon) | A, B | `modeller/lstm_sablon/<A|B>/<kat>.pt` | .pt içindeki kat şablonu |
   | Transformer (şablon) | A, B | `modeller/transformer/<A|B>/<kat>.pt` | .pt içindeki kat şablonu |
   | Transfer B (yalnız PFF) | A | `modeller/onegitim/A_esik0.pt` (tek model) | PFF şablonu |
   | Transfer C5, D5 | A | `modeller/transfer/<C5|D5>/<kat>.pt` | PFF şablonu |

   Her kat modeli 3 Metrica maçının tamamında test edilir (adım 10). Rapor: model başına önce maçlar birleştirilir,
   sonra **7 kat modelinin ortalaması ± std** (Transfer B için tek model → std yok). Ek olarak maç başına sütun.
4. **Top z kontrolü:** aynı Transformer A/B, C5 ve D5 modelleri IDSSE test katlarında `top_z_kullan=False` ile
   yeniden değerlendirilir → Metrica'daki düşüşün z eksikliğinden gelen payı ayrılır.
5. **Çıktılar:** `outputs/sonuclar/sifiratis_metrica.csv` (model, kurulum, kat_modeli, test_mac, pencere, ADE, FDE,
   ADE_tam), `outputs/sonuclar/topz0_idsse.csv` (aynı alanlar). `sonuc_tablosu.py`: `kat_modeli` sütunu varsa önce
   kat modeli içinde maçlar birleştirilir, sonra katlar arası ortalama ± std (mevcut IDSSE davranışı değişmez).

## Adımlar
1. `src/ghostdef/data/metrica.py` (izleme + olay tablosu + ölü top + sahiplik) ve `veri_isle.py`'ye `metrica` kaynağı.
2. `tests/test_metrica.py`: y ters çevirme; sentetik olay tablosuyla ölü top aralığı ve sahiplik kuralları
   (BALL LOST / CHALLENGE sahipliği değiştirmez). Mevcut testler geçmeli.
3. 3 maçı işle, kontrol raporu + mini harita; akıl sağlığı IDSSE düzeyinde değilse dur ve raporla.
4. `scripts/sifir_atis.py [--veri metrica | --topz0]`: tablodaki tüm modelleri yükleyip değerlendirir (GPU, toplam
   tahmini <30 dk); `--devam` ile var olan satırları atlar; `betik_calistir(main)`.
5. `sonuc_tablosu.py` güncellemesi; `sonuc_tablosu.py metrica` çıktısı deney notlarına.
6. Kapanış: `docs/veri_notlari.md` (Metrica işlenmiş veri, açık soru: kadraj dışı doldurma), `docs/deney_notlari.md`
   (Metrica tablosu + z kontrolü + yorum), takvim satır 54, `CLAUDE.md` durum satırı.

## Başarı ölçütleri
- 3 maç işlendi; hız p99,9 ≈ 8 m/s, ölü top kuralları ≥%90 uyumlu (değilse neden raporlanır).
- Tablodaki tüm modeller için Metrica sütunu ve top z = 0 kontrolü var.
- Sonuç ne çıkarsa çıksın (Metrica'da büyük düşüş dahil) raporlanır; Metrica hiçbir seçimde kullanılmaz.

## Kapsam dışı
Metrica ile eğitim/ince ayar; Metrica olaylarıyla pas modeli; Metrica'ya özel şablon; CVAE/difüzyonun Metrica testi
(o modellerin planlarında otomatik).

## Riskler
- **Sahiplik olaydan:** Metrica'da sahiplik alanı yok; olay tabanlı kural IDSSE/PFF'den kaba olabilir → segment
  sayısı/süresi IDSSE ile karşılaştırılır; kayda değer fark sınırlılık olarak yazılır.
- **Kaleci kodu yok:** şablon kalecisi konumdan; yanlış atama yuva 0'ı bozar → kontrol raporuna "kaleci = en geri
  oyuncu" tutarlılık oranı.
- **3 anonim maç:** genelleme iddiası temkinli ("üçüncü sağlayıcı, lig bilinmiyor").

## Uygulama notları (2026-11-20: tamamlandı)
- **Sapma (karar 1, ölü top):** BALL OUT'a ek olarak gol olan SHOT bitişi ve FAULT RECEIVED başlangıcı da sonraki SET PIECE'e
  kadar ölü sayıldı (aynı kuralın uzantısı). Olay kuralı ile top NaN kuralının uyumu %69–90 → %90 ölçütünün altında; neden:
  top canlı oyunda da kayboluyor. Segment iki koşulu birden istediği için temkinli; veri notlarında.
- **Sapma (karar 1, rol):** Oyun 3'te kloppy kaleciyi veriyor ama üç maç aynı kuralla olsun diye kullanılmadı (hepsi "?").
  Kaleci tutarlılık oranı ayrıca ölçülmedi; yön kontrolü (en ileri savunmacı / en geri hücumcu medyan x) IDSSE ile uyumlu.
- CSV pandas ile okundu (kloppy'nin CSV ve EPTS okuyucuları y'yi farklı ele alıyor).
- Sonuçlar `docs/deney_notlari.md` → "Metrica sıfır atış testi": Metrica'da düşüş yok (baseline'lar dahil hepsi daha düşük
  hata), sıralama ve baseline'a oran korunuyor, PFF ön eğitiminin faydası taşınıyor, top z etkisi ≤0,01 m.
