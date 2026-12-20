# Korner ve duran top hayalet savunması (Ek hedef 5)

Onay: Faruk, 2026-12-17. Taslak bölüm 6.10. Tahmini süre 1–2 gün.

## Amaç
Korner (ve ceza sahasına ortalanan kanat serbest vuruşu) atıldığı ANDA hücum dizilimi + top konumundan savunmacıların
beklenen (TİPİK) yerleşimini üretmek. Yörünge değil tek an. Veri az → sonuçlar keşif amaçlı.

## Yöntem
- Veri: PFF 64 maç olay anlık görüntüsü (pas modeli hattı `ghostdef.data.pas` yeniden kullanılır; burada yalnız duran top) →
  eğitim/doğrulama; IDSSE 7 maç tracking, vuruş karesi (DFL olay damgası ±1 s gürültülü → top köşeden harekete geçtiği kare) → test.
  Maç bazlı bölme. Tüm kornerler tek köşeye aynalanır. Serbest vuruş ikinci kategori (ayrı satır; korner azsa ek veri).
- Modeller: rol ortalaması (alan şablonu) → adam adama kuralı (en yakın hücumcu) → deterministik Transformer → difüzyon (tek an).
- Sıra: kornerde sabit rol yok → metrik Macar eşleştirmeli; kayıp/sıra tasarımı K0'da.
- Ölçütler (sonuçlardan önce sabit, K2'de yazılır): eşleştirilmiş ortalama hata, minK; gerçekçilik: ceza sahası / altı pas savunmacı
  sayısı, en yakın hücumcuya uzaklık dağılımı (W1), direk tutma oranı.

## Durdurulabilirlik (Faruk isteği: GPU'ya ihtiyaç duyabilir)
- GPU koşuları arka planda; PID `outputs/korner/calisan.pid`'e yazılır. Durdurma: `outputs/korner/DURDUR` dosyası (epoch/kat arası
  denetlenir, temiz çıkış) ya da PID ile sonlandırma.
- Kat başına checkpoint + CSV; `--devam` biten katları atlar, yarım katı son checkpoint'ten sürdürür.
- Geri alınabilirlik: yalnız yeni dosyalar (`scripts/korner_*.py`, `src/ghostdef/data/korner.py`, `outputs/korner/`,
  `data/processed/korner/`); mevcut kodda yalnız ekleme, varsayılan davranış değişmez. Silmek = dosyaları kaldırmak.

## Adımlar
| # | İş | GPU | Durum |
|---|---|---|---|
| K0 | Sayım (PFF/IDSSE korner + serbest vuruş), PFF görünürlük oranı, IDSSE vuruş karesi bulma, sıra/kayıp tasarımı | yok | bitti 2026-12-17 |
| K1 | Veri hattı + testler → `data/processed/korner/` | yok | bitti 2026-12-17 |
| K2 | Ölçütler sabitlenir; rol ortalaması + adam adama | yok | bitti 2026-12-17 |
| K3 | Transformer + difüzyon, yerel 4 PFF katı + IDSSE test (durdurulabilir) | evet | bitti 2026-12-17 |
| K4 | Mini harita + 3D sahne (yalnız ekleme; kısaltılabilir) | yok | bitti: mini harita (`korner_harita.py`); 3D → K4b |
| K3b | Difüzyon ayar turu (Faruk onayı 2026-12-17; seçim yalnız PFF doğrulama ortADE; ~1 sa GPU, durdurulabilir) → en iyi model | evet | bitti 2026-12-17: seçilen lr 1e-3 + DDIM 25 (PFF doğ. 4,15 vs ayarsız 4,22); hüküm değişmedi (`korner_ayar_*.csv`, `korner_*_ayarli.*`) |
| K4b | En iyi modelle 3D sahne (mevcut `web3d/` görüntüleyici + sahne3d JSON; yalnız ekleme) | yok | bitti: Transformer sahneleri `outputs/sahne3d/korner_*.json` (`korner_sahne3d.py`) |
| K4c | Uçuş anı 3D: vuruş karesi korner Transformer → ~0,5 s geçiş → vuruş sonrası ~5 s açık oyun hayaleti (d3_v, eğitimsiz; Faruk onayı 2026-12-17); yeni dosyalar, mevcut sahneler değişmez | yok | bitti 2026-12-17: `korner_sahne3d.py --ucus ayar/d3_v/t0/A` → `outputs/sahne3d/korner_ucus_*.json`; geçiş 0,5 s değil 2,5–3,5 s (hız ≤10 m/s için) |
| K5 | Deney notları; takvim + CLAUDE.md (orchestrator) | yok | bitti 2026-12-17 (deney notları, takvim, CLAUDE.md) |

## Kapsam dışı
Yeniden kullanılan modellerin yeniden eğitimi, Colab, taktik "optimal" yerleşim.

## K0 bulguları ve tasarım kararları (2026-12-17)
- **Sayım:** PFF 575 korner (112 kısa, `setpieceType` C; 10 ters-dönem olayı dışlandı) + 210 ortalanan serbest vuruş (F + `CR`) → 567 korner (112 kısa) + 208 serbest vuruş
  satırı (kalan satır sayıları `outputs/sonuclar/korner_veri_sayim.csv`). IDSSE 57 korner + 12 ortalanan serbest vuruş (DFL `CornerKick`, `FreeKick` içinde `Cross`).
  Eşik (IDSSE ≥30 korner, PFF ≥200) aşıldı; IDSSE serbest vuruş testi 12 ile **yalnız betimsel** (keşif).
- **PFF görünürlük:** korner anında savunmacıların yalnız %39'u, hücumcuların %27'si VISIBLE (serbest vuruşta %70/%58) → konumların çoğu ESTIMATED.
  Karar: kayıp ve seçim TÜM konumlarda (VISIBLE-yalnız eğitim veriyi ~%60 azaltırdı); PFF doğrulama hataları ayrıca yalnız VISIBLE savunmacılarla da raporlanır.
- **IDSSE vuruş karesi:** DFL damgası vuruştan medyan +1,5 s ÖNCE (p10/p90 −0,4/+3,1 s) — damga kullanılamaz; IDSSE'de ölü topta iz son çıkış yerinde DONUK
  ve vuruşta top ilk CANLI karede köşededir (kornerde ≤3 m) → vuruş karesi = damga çevresinde (−4/+8 s) topun ölüden canlıya geçtiği ilk kare (önceki ≥1 s ölü).
  Başarı: korner 50/57, serbest vuruş 12/12 (kaçan 7 korner; yönteme göre kayıp ya da top-canlı geçişi pencere dışı).
- **PFF vuruş anı:** olay anlık görüntüsü = vuruş anı (pas modeli hattında doğrulandı, fark 0,000 m); kornerde top = köşe bayrağı (ESTIMATED top konumu yerine), vurucu = olay oyuncusu.
- **Küme/sıra tasarımı:** hedef = 10 saha savunmacısı (kaleci dışı; kaleci hedef/ölçütte yok), sıra anlamsız. Deterministik Transformer: 10 öğrenilen sorgu + DETR benzeri
  **eşleştirmeli kayıp** (Macar, metre cinsinden Öklid). Difüzyon: yuva gömmesiz **permütasyon-eşdeğer** gürültü giderici (iid gürültü + eşdeğer ağ → veri sırası önemsiz, eşleştirme gerekmez).
  Metrik: eşleştirilmiş ortalama hata (gerçek savunmacılar ↔ tahmin kümesi, Macar). Yön: vurucu takım +x'e, tüm vuruşlar y ≤ 34 tarafına aynalı.
- **Bölme:** PFF 64 maç → 4 maç grubu (sabit tohum); kat i: doğrulama = grup i (16 maç, epoch seçimi), eğitim = diğer 48. Test = IDSSE (7 maç, aynı 4 kat modeli; kat ortalaması).
  Her model her katta bir kez eğitilir (kat başına checkpoint + CSV); tohum = kat.

## Ölçütler (2026-12-17, model sonuçları görülmeden önce)
Tüm ölçütler PFF doğrulama (kat doğrulama maçları; 4 kat birlikte) ve IDSSE test için, korner ve serbest vuruş AYRI hesaplanır. Modeller: rol ortalaması (alan şablonu, tür başına
10 yuvalı kısıtlı k-ortalama, yalnız eğitim maçlarından) · adam adama (her hücum saha oyuncusunun s m kale merkezi yönünde konumu; s ∈ {0…4} yalnız eğitimde seçilir) · deterministik Transformer · difüzyon (K=20, DDIM 25).
1. **Doğruluk:** eşleştirilmiş ortalama hata (m; difüzyonda ortADE = K örnek ortalaması ve minK = örnek başına en iyi). "A, B'den iyidir" ⇔ ortalama fark ≥ 0,10 m, ≥3/4 katta aynı yönde ve
   örnek (vuruş) bazında eşleştirilmiş bootstrap %95 GA'sı 0'ı içermez (IDSSE'de GA kat-ortalama tahminler üzerinden). 0,10 m eşiği PFF ESTIMATED konum belirsizliğinin altı kabul edilmez.
2. **Gerçekçilik (küme düzeyi, tahmin vs gerçek dağılım):** (a) ceza sahası içi ve (b) altı pas içi savunmacı sayısı → havuzlanmış W1; (c) her savunmacının en yakın hücumcuya (kaleci/vurucu hariç) uzaklığı → W1 (m);
   (d) yakın/uzak direkte (≤1,5 m) savunmacı bulunma oranı → |tahmin oranı − gerçek oranı|. Düşük = daha gerçekçi. "A, B'den daha gerçekçi" ⇔ ≥3/4 katta ve ≥3/4 ölçütte (a–d; (d) iki direk ayrı sayılmaz, ortalaması) daha düşük, her iki veri kümesinde.
3. **Hipotez karşılıkları:** (H1) difüzyon, Transformer'dan daha gerçekçi (2); doğrulukta kötüleşmemesi (ortADE farkı ≤ +0,10 m). (H2) öğrenilen modeller kuralları geçer (1). minK yalnız difüzyon için, ortADE ile birlikte ve "çeşitlilik avantajı" olarak raporlanır, karşılaştırmaya girmez.
4. Veri az (IDSSE 50 korner/12 serbest vuruş) → tüm sonuçlar **keşif amaçlı**; hükümler PFF doğrulama + IDSSE'de aynı yönse "tutarlı", yoksa "veri kümesine özgü".
