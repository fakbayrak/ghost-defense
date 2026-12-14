# Tepki veren hücum — Kademe 1b: sonradan iyileştirme (2026-12-12, onaylı; bitti 2026-12-14)

Üst plan: `docs/plans/2026-12-10-tepki-veren-hucum.md`. Kademe 1 kaldı: E1 genişlik W1 +0,35 m, E3 ivme %20,1, saha dışı %1,54.
Kademe 1 hükmü raporda olduğu gibi kalır; bu iş **"Kademe 1b, sonradan iyileştirme"** olarak ayrı raporlanır.

## Kurallar
- Eşikler Kademe 1'deki ile aynı, değişmez. Sıfırdan eğitim yok (Faruk, 2026-12-12).
- Ayar seçimi yalnız **doğrulama maçlarında** (her katın kendi doğrulama maçı, `bolme.py`; test maçlarına bakılmaz).
- Seçilen yapılandırmayla **test kümesi bir kez** koşulur (`tepki_degerlendir.py`, E1–E4, yeni dosya önekleri `tepki1b_*`,
  Kademe 1 CSV'leri değişmez).
- Adil kıyas: aynı çıkarım düzeltmesi deterministik ortak Transformer'a da uygulanır (AS1 karşılığı ve E4 raporu için).
- E4 (boşluk testi) için iyileştirme hedeflenmez: top yolu sabit olduğu için pas kararı değişemiyor → yapısal sınır, Kademe 3'e
  bağlanır. Yine de ölçülür ve raporlanır.
- Yerel GPU, aynı anda tek koşu; commit yok (kullanıcı ister).

## Adım 1 — Eğitimsiz çıkarım düzeltmeleri (`r1_df`, `r1_tr_s16` aynen)
1. **Saha izdüşümü** (`HayaletDifuzyon`, seçenek `saha_izdusum`, varsayılan kapalı → eski sonuçlar değişmez): her DDIM adımında
   x0 tahmininden yörünge → saha sınırına kırp (`gercekcilik` saha dışı tanımıyla aynı sınır) → B-spline katsayısına geri izdüşüm
   (mevcut `Bp`). Çıktı spline olarak kalır (pürüzsüz). Transformer'da aynı kırp + izdüşüm çıktıya bir kez.
2. **Örnekleme adımı** S ∈ {5, 10, 20} (yalnız difüzyon).
3. Sıra: önce izdüşüm + S 5; doğrulamada ivme hâlâ eşikteyse S 10, sonra S 20.
4. **Seçim kuralı (doğrulama, 7 kat ort.):** ivme aşımı ≤ %18 **ve** saha dışı ≤ %0,4 (eşiklere pay) **ve** yalnız-savunma ortADE
   r1_df'e göre ≤ +0,05 m; sağlayan en ucuz yapılandırma (en küçük S). Genişlik W1 de raporlanır.
5. Test bir kez → hüküm. Genişlik W1 hâlâ kalırsa ya da E3 doğrulamada sağlanamazsa Adım 2.

## Adım 2 — Kısa ince ayar (gerekirse; `r1_df`'ten başlar, 7 kat yerel)
- Maske oranları: yalnız savunma %30 → %50; diğer üçü orantılı küçülür (%21,4 / %14,3 / %14,3).
- ~~Saha sınırı cezası~~ → **Sapma (2026-12-13, onaylı): ivme cezası.** Saha dışını çıkarım izdüşümü çözdü (%0,00); kalan sorun
  ivme. x0 tahmininden gelen yörüngede (yalnız üretilen ajanlar) kare ivmesinin gerçek hücum p99,9 eşiğini (9,06 m/s²) aşan
  kısmına menteşe kaybı; ağırlık λ 2 aday, 1 katta (J03WMX) doğrulamayla seçilir, sonra 7 kat.
- Çıkarımda saha izdüşümü açık; adaylar S 5 ve S 10; seçim kuralı Adım 1 ile aynı (doğrulama), test bir kez.
- lr 1e-4 (d3_v lr'nin 1/3'ü), en fazla 30 epoch, sabır 8, en az 10 epoch; epoch seçimi mevcut karma maske doğrulamasıyla.
  Ad `r1b_df`. Tahmini süre: duman testi kesinleştirir.
- Adım 1'in seçilen çıkarım ayarıyla doğrulama → test bir kez → hüküm.

## Çıktılar
`outputs/sonuclar/tepki1b_dogrulama.csv` (aday tablosu), `tepki1b_*.csv` + `tepki1b_hukum.csv` (test), notlar, plan durumu, takvim,
CLAUDE.md.

## Durum
- [x] 1 Çıkarım düzeltmeleri: kod + test bitti (2026-12-12; `saha_izdusum` difüzyon + Transformer, `tepki_degerlendir.py
  --dogrulama/--izdusum/--S/--onek`, 146 test). Doğrulama 21:42'de kullanıcı GPU istediği için durduruldu (yalnız r1_ref bitmişti,
  CSV'ye yazılmamıştı: e1_ortADE 5,519, genişlik W1 1,245, derinlik W1 1,530). Yeniden: `.venv/Scripts/python
  scripts/tepki_degerlendir.py --dogrulama` (baştan, ~1,5–5 saat), sonra seçilen S ile test bir kez (`--izdusum --S <S> --onek tepki1b`).
  Doğrulama bitti (2026-12-13, `outputs/ayar_gunluk/tepki1b_dogrulama.log`, 7 kat ort.): **hiçbir aday kuralı sağlamadı → test koşulmadı.**
  İzdüşüm saha dışını %1,54 → %0,00 yapıyor. İvme S arttıkça kötüleşiyor: S5 %19,9 / S10 %27,6 / S20 %34,8 (izdüşümsüz S5 %20,1);
  genişlik W1 S arttıkça düzeliyor: 1,64 / 1,27 / 1,19 (r1_ref 1,25); ortADE farkı −0,001 / +0,044 / +0,065. → Adım 2'ye geçiş.
- [x] 2 İnce ayar (2026-12-13/14): λ adayları J03WMX'te 0,04 / 0,4 → 0,04 (ivme %15,9, genişlik W1 0,45). 7 kat `r1b_df_l0.04`
  (26–53 dk/kat). Doğrulama izdüşüm S5 kuralı SAĞLADI (ivme %14,9, saha dışı 0, ortADE −0,077; derinlik W1 1,90 vs ref 1,53).
  Test bir kez (`tepki1b_*`, `outputs/ayar_gunluk/tepki1b_test.log`): E1 ortADE −0,049 (5/7) geçti, genişlik W1 +0,16 (5/7) geçti,
  **derinlik W1 +0,43 (3/7) kaldı**; E2 geçti (+1,37, 7/7); E3 ivme %14,9, çarpışma 1,02×, saha dışı 0 → hepsi 7/7 geçti; AS1 karşılığı
  kısmi (derinlik 6/7, genişlik 4/7); E4 kısmi (Δ +0,33, kontrol +0,47, test<kontrol 6/7). **Kademe 1b: E2 + E3 geçti, E1 derinlikten
  kaldı** → ortak model hücum üretiminde kullanılabilir, hayalet savunma için d3_v kalır.
- [x] 3 Notlar, takvim, CLAUDE.md (2026-12-14)
