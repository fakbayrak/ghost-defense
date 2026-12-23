# Arayüz yeniden tasarımı — "Biçilmiş çim ve tebeşir" (2026-12-20)

Karar: Faruk impeccable karar sayfasında "Biçilmiş çim ve tebeşir" yönünü seçti (taslak `.impeccable/mocks/decision/assigned.html`, kod öncelikli).
Kapsam: kabuk + oynatıcı kontrolleri. 3D sahnenin kendisi (stadyum, oyuncular, ışık) değişmez.

## Görsel dünya
- **Renkler:**
  - Zemin: koyu çim #10291b, açık şerit #1b4a2f.
  - Çizgi ve metin: tebeşir #f3f0e6.
  - Projektör sarısı #f2b632, yalnız tıklanabilir ya da seçili öğede.
  - Takım renkleri (#e0546a / #1fa5b8) yalnız veride.
- **Malzeme:** ayraçlar tek kalınlıkta tebeşir çizgisi, en fazla üç ton. Yuvarlatma yok. Kabuk zemininde hafif, geniş biçme şeridi ritmi.
- **Yazı tipleri:** Barlow Condensed (başlık ve rakamlar, tabular) + Source Sans 3 (metin). İkisi de OFL lisanslı; çevrimdışı demo için yerelde barındırılır (`static/fonts/`).
- **İmza hareketi:** zaman çizgisi biçme şeritleri gibi çizilir.
  - Canlı segmentler açık/koyu şeritlerle; savunan takım ince renk kenarıyla.
  - Ölü toplar tebeşir taramalı; devre ayracı tebeşir orta çizgi.
- **Sapma ölçeği:** gerçek–hayalet sapması her yüzeyde aynı sabit ölçekle gösterilir (bağ kalınlığı).

## Adımlar
| # | İş | Dosyalar | Durum |
|---|---|---|---|
| T1 | Kabuk | `src/ghostdef/web/static/{index.html,style.css,app.js}`, fontlar | bitti (2026-12-20) |
| T2 | Maç oynatıcı | `web3d/mac.html`, `mac.css`; `mac.js` yalnız DOM/sınıf bağları | bitti (2026-12-20) |
| T3 | Pas sayfaları aynı dile | `web3d/pas.html`, `pas_sim.html` (yalnız CSS ve işaretleme) | bitti (2026-12-20) |
| T4 | Kontrol ve denetim | — | bitti (2026-12-20): web testleri 6/6, detector bulgusuz, Faruk geri bildirimi (T5) işlendi, `DESIGN.md` + `.impeccable/design.json` yazıldı; bağımsız bitiş incelemesi Faruk'un modülü kapatma kararıyla atlandı |

**T1 — Kabuk:**
- Üst şeritte iki eşit kol seçici, kalite notlarıyla: Tracking verisi / Video girişi.
- Kolun alt listesi: Tracking'de Maçlar, Sahneler, Pas; Video'da Video yükle, Sahneler (GSR/TRT/yüklenenler).
- Sahne üst şeridinde kaynak rozeti. Mevcut iş kuyruğu (SSE) ve yükleme davranışı korunur.

**T2 — Maç oynatıcı:**
- Alt panel: zaman çizgisi (imza hareketi), oynat, hız, kamera, katman, kalite.
- Lejant kabuk dilinde.

**T4 — Kontrol ve denetim:**
- pytest + `node --check`.
- impeccable detector.
- Ekran görüntüleri: 1440 ve 390 genişlik, ayrıca Faruk'un ekranı. Faruk'a gösterilir, geri bildirim alınır.
- Bitiş incelemesi.
- DESIGN.md: impeccable documenter yazar.

## Korunacaklar
- `web3d/index.html` + `main.js` segment sahneleri bozulmaz.
- API yolları ve şemalar değişmez.
- fps hedefi ≥50 korunur.
- Maç modu v2 backend işi ayrı agent'ta sürüyor (`scripts/mac_aktar.py`, `app.py`, `tests/`). Bu iş o dosyalara dokunmaz.

## Ek (2026-12-20, Faruk onayı): video sahnelerinde görüntü yumuşatma
Video kaynaklı (GSR/TRT) sahneler hızlı ve titrek akıyordu. Akış hızı doğruydu (medyan hız IDSSE düzeyinde); sorun kareden kareye titremeydi: ivme medyanı TRT'de 11–13 m/s², IDSSE'de 1,0 m/s². `web3d/main.js` artık `video` ya da `gsr` alanı olan sahnelere yalnız görüntü için sıfır fazlı Gauss yumuşatma uyguluyor (σ 0,2 s; oyuncu ve top konumları). "Yumuşatma" düğmesi varsayılan açık; kapatınca ham veri görünür. Etkisi: TRT ivme medyanı 2,4–2,5 m/s², >12 m/s adım payı %7–12'den %1–3'e. Ölçümler ve dosyalar ham veriyle kalır.

## T5 (2026-12-20, Faruk onayı): geri bildirim düzeltmeleri — bitti (web testleri 6/6, detector bulgusuz; kabuk içi video sahnesi Chrome’da denendi, 144 fps; kök sayfa da no-cache)
1. Maç zaman çizgisinde ölü top taraması daha soluk; biçme şeridi baskın.
2. Lejant katlanır, varsayılan kapalı.
3. `mac.html` iç başlığı ("HAYALET SAVUNMA · MAÇ MODU") kaldırılır; maç bilgisi kabuk şeridinde ya da tek satırda.
4. Segment sahne oynatıcısı (`web3d/index.html` + CSS) aynı dile taşınır; `main.js` yalnız DOM bağları.
- Ek (2026-12-20, Faruk isteği): Gauss öncesine oyuncu hız sınırı eklendi (≤10 m/s; ileri ve geri geçişin ortalaması; top muaf). 7 video sahnesinde (ortalama; ham >12 m/s %5,5, >9 m/s %11,3) >12 m/s adım payı %2,1'den %0'a, >9 m/s payı %3,9'dan %0'a indi; hamdan medyan sapma 0,15 m'den 0,19 m'ye çıktı. Ölçüm Python eşdeğeriyle, vmax 9 m/s alınarak yapıldı (`scratchpad/yum_dene.py`).
