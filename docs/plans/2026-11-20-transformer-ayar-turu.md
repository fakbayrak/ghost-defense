# Transformer ayar turu + transfer ince ayar varyantları + tohum tekrarı — hafta 7–8 (Colab)

Tarih: 2026-11-20 · Durum: onaylandı (2026-11-20; Colab'a taşıma dahil)
Takvim satırı: "Transformer ayarı ve ilk karşılaştırma tablosu" (7, satır 28; "Devam ediyor", ayar yapılmadı).
Dayanak: `docs/deney_notlari.md` (Transformer 2026-11-17, transfer 2026-11-20, bulgu 5–6).

## Amaç
1. Transformer'ın varsayılan ayarı (d 128, 4 blok, FF 256, dropout 0,1, lr 3e-4, wd 1e-4, batch 64 + bf16)
   iyileştirilebiliyor mu? Kazanan ayar CVAE/difüzyonun omurgası olur (8. hafta).
2. Transfer C'de en iyi doğrulamanın 0–1. epoch'ta gelmesi → daha düşük lr / katman dondurma işe yarıyor mu?
3. Tek tohum sınırlılığını kapatmak: ana sonuçlara 3 tohum.

## Protokol (sızıntısız seçim)
- Seçim **yalnız doğrulama ADE'si** (her katın doğrulama maçı, son 3 s), 7 katın ortalaması. Test ADE her koşuda
  kaydedilir ama seçimden sonra okunur. Bu kural koşulardan önce sabit.
- **Benimseme eşiği:** aday, varsayılandan doğrulamada ortalama ≥0,05 m iyi **ve** ≥5/7 katta iyi ise kazanır.
  Hiçbiri geçmezse varsayılan korunur (bu da sonuç: model ayara duyarsız).
- **Aynı ortam kuralı:** kıyaslanan tüm koşular Colab'da, aynı GPU türünde koşulur. Varsayılan ayar da (aday 0)
  Colab'da yeniden koşulur; yerel sonuçlarla (RTX 5070) aday kıyası yapılmaz. Yerel–Colab varsayılan farkı yalnız
  bilgi olarak notlara.
- Ana tablodaki Transformer A/B satırları Colab'daki 3 tohumlu koşularla değiştirilir (kazanan ya da varsayılan).
  **Transfer A–D yeniden koşulmaz** (koşullar kendi içinde aynı ayar ve donanımla kıyaslandı; notta belirtilir).

## Bölüm 0 — Colab ortamı
- **Veri ve çıktı yeri:** Drive'da `MyDrive/ghost-defense/` → `data/processed/{idsse,pff}` (26 + 335 MB),
  `outputs/modeller/onegitim/A_esik0.pt` (13 MB). Yerelden tek zip olarak yüklenir. Defter oturum başında zip'i
  `/content` yerel diskine açar (Drive G/Ç'si yavaş); çıktılar (`outputs/sonuclar`, `outputs/modeller`) Drive'a yazılır.
- **Kod değişikliği yok:** repo klonunda `data/` ve `outputs/` sembolik bağlantıyla bu klasörlere yönlenir
  (`VERI_KOK`, `KOK` repo-göreli olduğu için yeterli).
- **Kurulum:** özel repo, Colab Secrets'taki `GH_TOKEN` ile klonlanır (token deftere/repoya yazılmaz; yalnız bu repoya
  okuma izinli, ince ayrıntılı token). `pip install -e . kloppy==3.19.*` (pyproject bağımlılık listelemiyor; Colab'ın
  torch'u kullanılır, sürümü günlüğe yazılır). İlk hücre `pytest -q` koşar.
- **Defter:** `notebooks/colab_ayar.ipynb` (repoya çıktısız commit'lenir): bağla → kur → test → koşu → özet.
- **Paralel koşu:** `ayar_turu.py --parca i/N` iş listesini (aday × kat × tohum) N parçaya böler; her parça ayrı süreç ve
  ayrı CSV (`ayar_turu_p<i>.csv`, eşzamanlı yazma çakışmasın), sonda `--birlestir`. N, ölçüme göre (Bölüm 0 adım 1).
- **Süre/maliyet ölçümü (koşulardan önce):** varsayılan ayar 1 katta L4'te koşulur → kat süresi, tepe VRAM, saatlik
  compute unit. N ve GPU türü (L4 / A100) buna göre seçilir; tahmini toplam unit sana sunulur, onayla başlanır.
- **Oturum kopması:** her (aday, kat) sonrası CSV Drive'a yazılır; `--devam` bitmişleri atlar.
- **Geri alma:** bittiğinde `outputs/sonuclar/*.csv` ve kazanan modeller yerel `outputs/` altına indirilir (git'e
  girmez). Ham veri Colab'a hiç gitmez. PFF verisi yalnız kendi özel Drive'ında; klasör paylaşılmaz.

## Bölüm 1 — Transformer ayarı (kurulum A, tohum 0)
Aşama 1, varsayılan etrafında tek etken (aday 0–9 × 7 kat):

| # | Değişen | Değer |
|---|---|---|
| 0 | — | varsayılan (Colab referansı) |
| 1–2 | dropout | 0,2 · 0,3 |
| 3–4 | lr | 1e-4 · 6e-4 |
| 5 | weight decay | 1e-2 |
| 6–7 | genişlik (d / FF) | 96/192 · 192/384 |
| 8 | derinlik | 2 blok |
| 9 | batch / hassasiyet | 128, fp32 (8 GB'ye sığmadığı için yerelde denenemeyen özgün plan ayarı) |

Aşama 2: eşiği geçen en iyi 2 etken birleştirilir (1–2 aday). Geçen yoksa atlanır.
Aşama 3: kazanan (yoksa varsayılan) **A ve B'de tohum 0, 1, 2** (B tamamen Colab'da yeniden).

## Bölüm 2 — Transfer C varyantları (kurulum A, n = 1/3/5, tohum 0)
- **C-referans:** mevcut C ayarı Colab'da yeniden (aynı ortam kuralı).
- **C-düşük lr:** lr 3e-5 (diğer her şey C ile aynı).
- **C-dondur:** girdi/ajan/kare gömmeleri + ilk 2 blok donuk, lr 1e-4.
Seçim doğrulama ADE'siyle; kazanan transfer tablosuna ek satır olarak girer, eski C satırlarının yerine geçmez.

## Bölüm 3 — Transfer tohum tekrarı
A1 ve C1 (ve Bölüm 2 kazananı varsa onun 1 maçlık hali) tohum 0, 1, 2 Colab'da → C − A farkının tohumdan bağımsızlığı.
3 ve 5 maçlık koşullara tohum eklenmez (eşleştirilmiş fark std'si zaten küçük, 0,06–0,07).

## Adımlar
1. `transformer_egit.py`: `--d --ff --blok --dropout --lr --wd --batch --fp32 --tohum --etiket` seçenekleri; CSV'ye
   `dogrulama_ADE`, `tohum`, `gpu` sütunları. Ayar koşuları `outputs/sonuclar/ayar_turu*.csv`'ye (IDSSE özet tablosunu
   kirletmesin), modeller `outputs/modeller/ayar/<etiket>/t<tohum>/<kurulum>/`.
2. `scripts/ayar_turu.py`: aday listesi (`--asama 1|2|3`, `--parca i/N`, `--devam`, `--birlestir`); sonunda doğrulamaya
   göre sıralı Markdown özet + eşik kararı.
3. `transfer.py`: `--lr`, `--dondur`, `--tohum`, `--etiket`, `--parca i/N`; CSV'ye `dogrulama_ADE`, `tohum`, `gpu`.
   `transfer_grafik.py` tohumlu satırlarda ortalama ± std çizer.
4. Testler: dondurmada donuk parametrelerin değişmediği; yeni seçeneklerin varsayılanla eski davranışı koruduğu;
   `--parca` bölmesinin işleri eksiksiz ve çakışmasız dağıttığı. Mevcut testler geçmeli (yerelde ve Colab'da).
5. `notebooks/colab_ayar.ipynb` + Drive zip'i; Bölüm 0 süre ölçümü → GPU türü ve N onayı.
6. Koşu sırası (Colab): Aşama 1 → Aşama 2 + Bölüm 2 → Aşama 3 + Bölüm 3. Yerel GPU bu sırada Metrica planına
   (`sifir_atis.py`) ve CVAE geliştirmesine boş.
7. Kapanış: sonuçlar yerele; `docs/deney_notlari.md` (ayar tablosu, seçim, 3 tohumlu ana tablo, C varyantları, tohum
   sonucu, yerel–Colab varsayılan farkı); varsayılan değiştiyse `transformer_egit.py` varsayılanı güncellenir ve
   Metrica `sifir_atis.py` Transformer satırları yeni modellerle yeniden koşulur; `sonuc_tablosu.py` çıktısı (IDSSE +
   Metrica = "ilk karşılaştırma tablosu"), takvim satır 28 → Tamamlandı, `CLAUDE.md` (Colab iş akışı satırı dahil).

## Başarı ölçütleri
- Aday 0–9 7 katta aynı GPU türünde koştu, seçim kuralı uygulandı ve kararı yazıldı.
- Transformer A/B ana satırları 3 tohumlu (ortalama ± tohumlar arası std ayrıca).
- C varyantları ve A1/C1 tohum tekrarı transfer tablosunda.
- Colab defteri temiz bir oturumda baştan sona çalışıyor (yeniden üretilebilirlik).

## Kapsam dışı
Geniş/rastgele hiperparametre araması; LSTM ayarı; PFF ön eğitiminin yeniden ayarı/Colab'da tekrarı; transfer A–D'nin
yeni ayarla tekrarı; Metrica işleme (yerelde, ayrı plan).

## Riskler
- **Compute unit bütçesi:** ölçümden önce tahmin yok; tahmini toplam aylık bütçeyi aşarsa kırpma sırası:
  Bölüm 3'te C-varyant tohumları → Aşama 2 → aday 9 → B'de tohum 1–2.
- **Oturum süresi / boşta kopma:** kat başına CSV + `--devam`; uzun koşularda tarayıcı açık tutulur.
- **Ortam farkı:** Colab torch/CUDA sürümü yerelden farklı → aynı ortam kuralı bu yüzden; sürümler CSV'ye/günlüğe.
- **Token güvenliği:** token yalnız Colab Secrets'ta, okuma izinli ve süreli; deftere çıktı olarak basılmaz.
- **Katlar arası std (0,3–0,4 m) etki büyüklüğünden büyük:** bu yüzden eşleştirilmiş kat karşılaştırması (≥5/7) şart.

## Uygulama notları
- **Sapma (Bölüm 0, paralel koşu):** `--parca i/N` yerine iş başına ayrı CSV (`outputs/sonuclar/ayar/<iş>.csv`) +
  `ayar_turu.py --paralel N` (alt süreç havuzu). Paralel süreçler aynı dosyaya hiç yazmıyor, birleştirme `--ozet`'te.
- Aşamalar arası koruma: aşama 2/3 aşama 1 (ve 2) bitmeden, t3 t2 bitmeden karar vermiyor.
- Duman testi (yerel, 1 epoch): yerelde 3 paralel süreç 8 GB'yi aşıp paylaşımlı belleğe taştı (iş başına >20 dk, sırayla
  ~20 s) → Colab'da paralel sayısı defterdeki ölçüm hücresiyle seçilmeli. Duman çıktıları silindi.
- Colab veri zip'i: `outputs/colab/ghostdef_veri.zip` (382 MB; IDSSE 7 + PFF 64 npz + `onegitim/A_esik0.pt`).
- **Sapma (2026-11-26, B denetimi; kullanıcı onaylı):** kazanan (a3, lr 1e-4) yalnız A'da seçildi; aşama 3'te B 1,08 ± 0,00
  m (eski yerel lr 3e-4: 0,99), en iyi epoch ~57/60 (eğitim sonunda hâlâ iniyor). Bu fark **test sonuçlarına bakılarak
  fark edildi**; karar yine yalnız doğrulamayla: `--asama b` varsayılan B tohum 0 × 7 kat (L4); varsayılan a3'ten
  doğrulamada ≥0,05 m ve ≥5/7 katta iyiyse `--asama b3` tohum 1–2 ve B satırı varsayılanla; değilse a3 kalır.
  Notlarda B ayarının A'dan ayrı seçildiği ve bulgunun nasıl fark edildiği yazılır.
