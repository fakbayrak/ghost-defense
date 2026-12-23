---
name: Hayalet Savunma
description: Biçilmiş çim ve tebeşir; gerçek ile tipik (hayalet) savunma farkını iki veri kolundan aynı 3D sahnede gösteren yerel demo arayüzü.
colors:
  turf-deep: "#10291b"
  turf-shell-stripe: "#122e1e"
  turf-stage-light: "#1b4a2f"
  turf-stage-dark: "#17412a"
  timeline-live-light: "#2a6a43"
  timeline-live-dark: "#133823"
  chalk: "#f3f0e6"
  chalk-line-strong: "rgba(243, 240, 230, 0.9)"
  chalk-muted: "rgba(243, 240, 230, 0.72)"
  chalk-line-mid: "rgba(243, 240, 230, 0.45)"
  chalk-line-faint: "rgba(243, 240, 230, 0.18)"
  chalk-tint: "rgba(243, 240, 230, 0.1)"
  floodlight: "#f2b632"
  error-coral: "#ff9d8f"
  team-home-rose: "#e0546a"
  team-away-teal: "#1fa5b8"
  ghost-cyan: "#8fe0ea"
  ghost-link-near: "#8fd3e0"
  ghost-link-far: "#ffa24a"
  ghost-attack-amber: "#d9a441"
typography:
  display:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "26px"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0.06em"
  headline:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "clamp(30px, 3.4vw, 44px)"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0.04em"
  title:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "18px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "0.08em"
  body:
    fontFamily: "Source Sans 3, system-ui, Segoe UI, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "normal"
  note:
    fontFamily: "Source Sans 3, system-ui, Segoe UI, sans-serif"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "normal"
  label:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1
    letterSpacing: "0.06em"
  numeric:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "18px"
    fontWeight: 600
    lineHeight: 1.1
    letterSpacing: "0.02em"
    fontFeature: "tnum"
rounded:
  none: "0px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  top-bar: "64px"
  side-panel: "300px"
  dock: "150px"
components:
  kol-secici:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    rounded: "{rounded.none}"
    padding: "8px 16px"
  kol-secici-secili:
    backgroundColor: "{colors.floodlight}"
    textColor: "{colors.turf-deep}"
  button-primary:
    backgroundColor: "{colors.floodlight}"
    textColor: "{colors.turf-deep}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "0 14px"
    height: "38px"
  button-primary-hover:
    backgroundColor: "{colors.chalk}"
    textColor: "{colors.turf-deep}"
  button-secondary:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "0 14px"
    height: "38px"
  segment-button:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "4px 12px"
    height: "36px"
  segment-button-secili:
    backgroundColor: "{colors.floodlight}"
    textColor: "{colors.turf-deep}"
  katman-cipi:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "0 12px"
    height: "36px"
  katman-cipi-acik:
    backgroundColor: "{colors.floodlight}"
    textColor: "{colors.turf-deep}"
  sahne-oge:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    typography: "{typography.body}"
    rounded: "{rounded.none}"
    padding: "8px 10px"
  sahne-oge-secili:
    backgroundColor: "{colors.chalk-tint}"
  kaynak-rozeti:
    backgroundColor: "transparent"
    textColor: "{colors.chalk}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "1px 9px"
  dok:
    backgroundColor: "{colors.turf-deep}"
    textColor: "{colors.chalk}"
    padding: "12px 24px 14px"
    height: "{spacing.dock}"
  lejant-dugme:
    backgroundColor: "{colors.turf-deep}"
    textColor: "{colors.chalk}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "4px 12px"
    height: "36px"
---

# Design System: Hayalet Savunma

## Overview

**Creative North Star: "Biçilmiş Çim ve Tebeşir"**

Arayüz sahanın malzemesinden yapılır. Koyu çim zemin, üzerinde tebeşir çizgi ve tebeşir yazı; tek renkli eylem işareti projektör sarısı. Biçme şeritleri zamanı taşır: kabuk zemininde geniş ve soluk, zaman çizgisinde canlı segmentleri gösteren asıl veri. Gri kartlı analitik panosu, cam bulanıklığı ve yuvarlak köşeler bilerek dışarıda.

Yoğunluk Operate modundadır: jüri ve danışman ekranda izler, Faruk demo eder. Önce sonuç (sahne ve fark), ayrıntı isteğe bağlı. İki veri kolu (Tracking verisi, Video girişi) eşit ağırlıkta ve her zaman kalite notuyla birlikte görünür; kaynağı ve kaliteyi gizlemek ürün ilkesine aykırıdır. "Tipik, ideal değil" ayrımı arayüz dilinde korunur: hayalet her yerde yarı saydam, kesik çizgili, "tipik" diye adlandırılan konumdur.

**Key Characteristics:**
- Koyu çim zemin, tek kalınlık tebeşir çizgi (yapı 2 px, ince ayraç 1 px), en fazla üç tebeşir tonu.
- Sıfır yuvarlatma, sıfır gölge, sıfır bulanıklık; derinlik yüzey ve çizgiyle.
- Projektör sarısı yalnız tıklanabilir ya da seçili öğede.
- Takım renkleri yalnız veride (oyuncu, bağ, zaman çizgisi savunan kenarı).
- Barlow Condensed büyük harf başlık ve tabular rakam, Source Sans 3 metin.
- İmza hareketi: biçme şeridi zaman çizgisi.

## Colors

Palet tek bir doğal malzemeden türer: gece sahası. Çim iki koyu tonda, tebeşir tek renkte ve opaklık basamaklarında, sarı tek vurgu. Başka renk ancak veriden gelir.

### Primary
- **Projektör Sarısı** (#f2b632): Yalnız tıklanabilir ya da seçili öğe: seçili kol, birincil düğme, basılı segment düğmesi, açık katman çipi, oynat düğmesi; ayrıca üzerine gelince kenar ve ad (hover). Başka hiçbir yerde dolgu, süs ya da vurgu metni olarak kullanılmaz.

### Secondary
- **Tebeşir** (#f3f0e6): Tüm çizgi, metin, seçim ayracı, ilerleme dolgusu, oynatma başı. Tamamlanmış ya da etkin durumu da tebeşir dolguyla gösterilir (sarı değil).

### Tertiary (yalnız veri)
- **Ev / Hücum Gülü** (#e0546a) ve **Deplasman / Savunma Turkuazı** (#1fa5b8): Takım renkleri. Lejantta, oyuncuda, zaman çizgisinin savunan takım kenarında ve takım adlarında; arayüz kromunda asla.
- **Hayalet Camgöbeği** (#8fe0ea pas sayfalarında, #8fd3e0 3D bağ ve lejantta): Hayalet (tipik) savunma işareti, kesik çizgili.
- **Hayalet Hücum Kehribarı** (#d9a441): Üretilen hücum işareti, kesik çizgili. Sarıdan ayırt edilmesi için yalnız kesik kenar olarak çıkar.
- **Fark Bağı Gradyanı** (#8fd3e0 → #ffa24a): Yakın (1,5 m) → uzak (9 m); her yüzeyde aynı sabit ölçek.

### Neutral
- **Derin Çim** (#10291b): Kabuk zemini, panel, üst şerit, dok (yüzeyler %93–97 opaklıkla).
- **Kabuk Şeridi** (#122e1e): Kabuk ve pas sayfaları zemininde 160 px'lik şerit ritmi (#10291b ile dönüşümlü).
- **Sahne Çimi** (#1b4a2f / #17412a): Boş durum ve sahne bölgesi, 66 px şeritler.
- **Canlı Segment Şeridi** (#2a6a43 / #133823): Zaman çizgisinde canlı segmentler (dönüşümlü).
- **Tebeşir tonları**: güçlü çizgi %90, soluk metin %72, orta çizgi %45, ince ayraç %18, seçim zemini %10 (yalnız şu beş basamak).
- **Hata Mercanı** (#ff9d8f): Yalnız hata durumu (metin, kenar, düz dolgu); kırmızı doygun dolgu yok.

### Named Rules
**The Floodlight Rule.** Sarı yalnız tıklanabilir ya da seçili öğede. Başlık, ikon, ayraç, rozet ya da arka plan süsünde kullanılamaz.

**The Team Colors In Data Only Rule.** #e0546a ve #1fa5b8 yalnız verinin kendisini taşır. Düğme, rozet ya da zemin onlarla boyanmaz.

**The Three Chalk Tones Rule.** Bir bileşende en fazla üç tebeşir tonu (ör. kenar %45, ayraç %18, metin %72); dördüncü ton eklenmez.

## Typography

**Display Font:** Barlow Condensed (Arial Narrow, sans-serif yedek)
**Body Font:** Source Sans 3 (system-ui, Segoe UI yedek)

**Character:** Dar, büyük harfli Barlow saha tabelası ve skor tahtası gibi okunur; Source Sans 3 sakin ve okunaklı metin verir. Yazı tipleri OFL lisanslı, çevrimdışı demo için `static/fonts/` altında yerel (500/600/700 ve 400/600; latin ve latin-ext, Türkçe karakterler için).

### Hierarchy
- **Display** (700, 26 px, 1, +0,06em, büyük harf): Ürün adı (üst şerit). Pas sayfalarında 32–34 px.
- **Headline** (700, clamp(30px, 3.4vw, 44px), 1, +0,04em, büyük harf): Boş durum başlığı.
- **Title** (600, 18 px, +0,05–0,08em, büyük harf): Bölüm başlığı, kol adı (17 px), bırakma alanı başlığı.
- **Body** (400/600, 14 px, 1,4): Liste öğeleri, form. Açıklama metni 12,5 px (`note`), en fazla 60–65 karakter satır.
- **Label** (600, 15 px, +0,06em, büyük harf Barlow): Düğme, çip, segment düğmesi, sekme (14 px, +0,12em), grup etiketi (12 px, +0,12em).
- **Numeric** (600, 16–20 px Barlow, tabular-nums): Saat, sayaçlar, süre, yüzde, metrikler, zaman çizgisi; rakamlar sütunda hizalı kalır. Pas sayfalarında büyük sayı 64 px (700).

### Named Rules
**The Tabular Rule.** Her sayaç, süre, yüzde ve ölçüm Barlow Condensed tabular rakamla yazılır; akan rakam genişlik zıplatmaz.

**The Caps Is Chrome Rule.** Büyük harf Barlow yalnız kromda (başlık, düğme, etiket); sürekli okunan metin Source Sans 3 küçük harftir.

## Layout

Sabit çerçeve, eşit iki kol. 64 px üst şerit: ürün adı solda, iki eşit kol seçici sağda (en çok 880 px, aralarında tek kenar). Altında `grid`: solda 300 px kol listesi (kapanabilir), sağda 3D sahne bölgesi (≥%70 genişlik). Sahne bölgesinin üstünde 44 px sahne üst şeridi: kaynak rozeti, ad, meta; sağda tam ekran, JSON indir, yeni sekme, kapat. Oynatıcı sayfalarında alt dok 150 px (`web3d/index.html` segment oynatıcısında 120 px): zaman çizgisi, ardından oynat, önceki/sonraki, saat, ve segment düğme grupları (Hız, Kamera, Oyuncu, Katman, Kalite).

Aralık ritmi 4/8/12/16/24 px; panel içi dikey boşluk 14–16 px, panel kenar boşluğu 20 px. Ayraç çizgisi tek kalınlık: yapısal 2 px, iç ayraç 1 px. Kartın içi kart yok; gruplama ayraçla yapılır. Lejant sol altta dokun üstünde, seçili oyuncu kartı sağ altta.

**Responsive.** ≤1100 px: kol notları kısa biçime geçer, alt başlık ve meta gizlenir. ≤820 px: üst şerit sarar, kol seçici tam genişlik, sol liste sahnenin üstüne açılan çekmece olur (`min(320px, 90vw)`), "Liste" düğmesi yazılı; indirme, yeni sekme, tam ekran gizlenir; dokunma hedefleri ≥44 px. Oynatıcıda ≤900 px: ayraçlar gizlenir, kumanda tek satırda yatay kayar, grup etiketleri gizlenir, 3 sütun boş durum 1 sütuna iner.

## Elevation & Depth

Düz ve tonal. Gölge, bulanıklık ve parlama yoktur. Derinlik üç şeyle: yüzeyin opaklığı (panel %93, dok %97, sahne üstü kutular %88–94), tebeşir çizginin kalınlığı (2 px yapı, 1 px ince) ve kesik çizgi (bekleyen, devre dışı, uyarı, hayalet). Odak halkası tebeşir 3 px, 2 px ofset. Tek istisna: oynatma başı, 3D sahnenin üstünde ve çizgide okunsun diye koyu çim 2 px halkalıdır.

### Named Rules
**The Flat Pitch Rule.** Yüzey düzdür; `box-shadow` ve `backdrop-filter` yok. Tek `box-shadow` oynatma başındaki 2 px koyu çim halkadır ve gölge değil yapısal kenardır.

**The Dashed Is Provisional Rule.** Kesik çizgi "kalıcı değil" demektir: devre dışı düğme, uyarı kutusu, bırakma alanı, ölü top taraması, hayalet ve üretilen hücum işareti.

## Shapes

Yuvarlatma yok (`border-radius: 0`; spacing/rounded tek basamak `none`). Her şey dik köşeli dikdörtgen; ikonlar kare uçlu ve sivri birleşimli (`stroke-linecap: square`, `miter`). İkon çizgisi 1,75 px. Durum noktaları kare. Saha deseni (boş durum) gerçek ölçülerde 105×68 m çizgi çizimi, %22 opaklık.

## Components

### Kol seçici
Üst şeritte iki eşit düğme; tek kenar ortak (ikincinin sol kenarı yok). Başlık Barlow 17 px büyük harf, altında 11,5 px kalite notu. Seçili: sarı dolgu, koyu çim metin. Hover (seçili değilse): sarı kenar. Notlar: Tracking "Resmi çok kameralı DFL tracking · 25 Hz · tüm oyuncular ölçülü"; Video "Yayın görüntüsünden çıkarıldı · eşleşme %80,5 · konum hatası medyan 0,60 m · kadraj dışı tahminle doldurulur · görüntü için yumuşatıldı". ≤1100 px kısa notlar ("DFL · 25 Hz · ölçülü" / "Yayından · medyan 0,60 m"). `aria-pressed` ile, iki düğme `role=group`. Kalite notu sayıları yalnız ölçülmüş sonuçlardan.

### Sol liste (sekmeler, sahne ve maç öğeleri)
Sekmeler: Barlow 14 px, +0,12em, soluk; seçili tebeşir 3 px alt çizgi (sarı değil, çünkü sekme kol içinde sabit gezinme; hover sarı metin). Liste öğesi: şeffaf, alt kenar 1 px ince; hover tint + ad sarı; seçili (`aria-current`) tint + 1 px tebeşir kenar. Bırakma alanı 2 px kesik, hover sarı kenar. Düğmeler: birincil sarı dolgu (hover tebeşir), ikincil 2 px orta çizgi (hover sarı kenar), devre dışı opak %45 kesik. Arama kutusu 1 px kenar, odakta tebeşir halka. Hap (`.hap`) filtreleri segment düğmesi gibi.

### Kaynak rozeti
Barlow 14 px büyük harf, 1,5 px tebeşir kenar, şeffaf. Sahne üst şeridinde "Kol · kaynak" ("Video girişi · GSR"). Takım ya da kalite rengi taşımaz; kalite yazıyla.

### Segment düğme grupları
Oynatıcı dokunda: Hız (0,5×–8×), Kamera (Yayın, Oyuncu gözü, Serbest), Görüntü kalitesi (Yüksek, Düşük). Etiket Barlow 12 px +0,12em soluk, düğmeler 36 px, 2 px orta çizgi kenar; basılı (`aria-pressed="true"`) sarı dolgu, koyu çim metin. Gruplar arası 1 px ince dikey ayraç. Hız ve kalite gibi tek seçimli gruplar yalnız `aria-pressed` ile; yerel `select` Oyuncu için kalır (aynı kenar).

### Katman çipleri
Onay kutusu görünmez (klavye odağı korunur); çip düğme gibi okunur: kapalı şeffaf, açık sarı dolgu, devre dışı kesik ve %45. Katmanlar: Hayalet, Bağ, Etiket, Hayalet hücum, Hücum bağı, Ölü topları atla, Yumuşatma.

### Yumuşatma düğmesi (video sahnelerinde görüntü yumuşatma sözleşmesi)
- Yalnız `video` ya da `gsr` alanı olan sahnelerde görünür (tracking sahnelerinde gizli); yüklenene kadar devre dışı.
- Varsayılan açık. Açıkken: oyuncu hızı ≤10 m/s sınırlanır (ileri ve geri geçiş ortalaması; top muaf), sonra sıfır fazlı Gauss yumuşatma σ 0,2 s; yalnız görüntüde.
- Kapatınca ham veri görünür. Ölçümler ve dosyalar her zaman ham veriyle kalır; arayüz bunu `title` metniyle söyler: "Videodan çıkarılan konumlar görüntü için yumuşatılır (oyuncu hızı ≤10 m/s + 0,2 s); kapatınca ham veri. Ölçümler ham veriyle."
- Kalite notu karşılığı: kol seçicide "görüntü için yumuşatıldı" ifadesi video kolunun notunun parçasıdır; yumuşatılmış görüntü ham kalite gibi sunulmaz.

### Lejant
Sol altta katlanır; düğme "Lejant" (`aria-expanded`, varsayılan kapalı). Açılınca düğmenin üstünde 1 px kenarlı kutu (en çok 50vh, kayar): takım rengi örnekleri 20×10 px, hayalet kesik kenar, fark bağı gradyanı ("yakın → uzak (1,5 – 9 m)"), notlar, klavye kısayolları (`details`). Kapalıyken sahne örtmez.

### Zaman çizgisi (imza bileşen: biçme şeridi)
Aşağıda "İmza hareketi".

### Oynat
46 px kare, sarı dolgu (hover tebeşir), ikon kare uçlu. Önceki/sonraki 36 px. Saat Barlow 18 px tabular, en az 17ch.

### İlerleme ve durum
İlerleme çubuğu 14 px, 1 px tebeşir çerçeve, biçilen şerit gibi dolar (10 px açık/koyu tebeşir şeritler); tamamlanınca düz tebeşir, hatada hata mercanı. 6 aşamalı hat: kare nokta (tamam: tebeşir dolgu, aktif: yanıp sönen kare, hata: mercan). Hata kutusu 2 px mercan kenar; uyarı 2 px kesik tebeşir. GPU durumu: kare nokta + metin. Etiketler (`mini-etiket`): 1,5 px kenar, "yeşil" adlı sınıf tebeşir dolgu (renk yeşil değil).

### Oyuncu kartı ve ölü top rozeti
Kart sağ altta, %88 çim, 1 px kenar, ad Barlow 20 px. Ölü top rozeti 2 px kesik tebeşir, ortada.

## İmza hareketi: biçme şeridi zaman çizgisi

`web3d/mac.js` `izlekCiz()` (52 px yükseklik, 18 px üst etiket bandı). Zaman çizgisi biçilmiş saha şeridi gibi çizilir:
- Canlı segmentler dönüşümlü #2a6a43 / #133823 şeritler; her şeridin üst kenarında 4 px savunan takım rengi (#e0546a / #1fa5b8).
- Ölü top aralıkları (sürekli maç verisinde) koyu çim zemin üstünde %14 tebeşir 45° tarama (16 px aralık); canlı segmentler üstüne opak çizilir, böylece şerit baskın, tarama soluk kalır.
- Devre ayracı: 2 px tebeşir dikey çizgi ("orta çizgi"), yanında "1. YARI / 2. YARI" Barlow 12 px.
- Çerçeve 1 px tebeşir %60. Oynatma başı 3 px tebeşir, 2 px koyu çim halkalı; çizgi `role=slider` (`aria-valuenow`), klavye ve tıklama/sürükleme ile kayar.
- Segment oynatıcıda (`web3d/index.html`) tek segment: 2 px tebeşir ray + 3 px başlı yerel `range`.

Hareket: şerit çizimi anlıktır (animasyon yok); oynatma başı oynatmayla akar.

## Hareket

- Tek eğri: `cubic-bezier(0.16, 1, 0.3, 1)` (ease-out-expo). Hover/duruma geçiş 140 ms (kenar rengi, dolgu), açılır ok 160 ms, çekmece 220 ms, ilerleme dolgusu 320 ms.
- Yalnız opaklık, renk, dönüşüm; yerleşim animasyonu yok. Aktif aşama noktası `steps(2)` ile yanıp söner; dönen göstergeler kare 750–800 ms.
- `prefers-reduced-motion: reduce`: tüm geçiş ve animasyon kapanır (kabuk ve pas sayfalarında global; oynatıcı sayfalarında `style.css` kuralı).

## Erişilebilirlik

- Odak: 3 px tebeşir halka, 2 px ofset, tüm etkileşimli öğelerde (çip için `:has(input:focus-visible)`); "Ana içeriğe atla" bağlantısı (sol üst, odakta sarı).
- Kontrast: tebeşir ve çim ~12:1; soluk metin %72 ~7:1; sarı üzerinde koyu çim ~9:1; kenar %45 yapısal (≥3:1). Hata mercanı koyu zeminde AA üstü.
- Anlam yalnız renkle verilmez: hata = mercan + "hata" metni/rozet; uyarı = kesik kenar; seçili = dolgu + `aria-pressed`/`aria-current`; devre dışı = kesik + %45.
- Klavye: tüm segment düğmeleri, çipler, `select`, zaman çizgisi (`role=slider`) klavyeyle; oynatıcıda kısayol tablosu (Boşluk, ←/→, 1–5, Y/G/S, H/B/T/U/V, O, Q). `aria-live` ile kamera ve seçim duyuruları, ilerleme `role=progressbar`.
- Dokunma hedefi masaüstünde ≥32–36 px, ≤820/900 px'te ≥44 px. 3D tuvalin metin eşdeğeri `aria-label` ve oyuncu `select`.
- `lang="tr"`; Türkçe karakterler yerel yazı tipinin latin-ext alt kümesiyle; teknik terim "Tracking" `lang="en"`.

## Do's and Don'ts

### Do:
- **Do** sarıyı (#f2b632) yalnız tıklanabilir ya da seçili öğede kullan: kol seçici, birincil düğme, basılı segment düğmesi, açık çip, oynat; hover'da kenar/ad.
- **Do** her sahnede veri kolunu ve kalite notunu görünür tut (kol seçici notu + sahne rozeti "Kol · kaynak").
- **Do** hayaleti "tipik savunma" olarak adlandır ve kesik kenarla çiz.
- **Do** gerçek–hayalet sapmasını her yüzeyde aynı sabit ölçekle (yakın 1,5 m → uzak 9 m) göster.
- **Do** sayıları Barlow Condensed tabular rakamla yaz; yalnız ölçülmüş sonuçları göster.
- **Do** video kaynaklı sahnelerde Yumuşatma düğmesini göster, varsayılan açık bırak, ham veriye dönüşü sağla ve bunu açıkla.
- **Do** ayraçta tek kalınlık tebeşir çizgi kullan; bileşen başına en çok üç tebeşir tonu.
- **Do** fontları yerelden (`/static/fonts/fonts.css`) yükle; demo çevrimdışı çalışsın.

### Don't:
- **Don't** yuvarlatma, gölge, bulanıklık (`backdrop-filter`), gradyan metin ya da cam kart ekleme.
- **Don't** takım renklerini (#e0546a, #1fa5b8) arayüz kromunda kullan; yalnız veride.
- **Don't** sarıyı süs, başlık ya da durum rengi olarak kullan; tamamlanma ve etkinlik tebeşir dolguyla gösterilir.
- **Don't** gri kartlı analitik panosu ya da "kart içinde kart" kur; gruplama ayraçla.
- **Don't** hayaleti "ideal" ya da "doğru" savunma diye adlandır.
- **Don't** video kolunun kalite notunu gizle ya da yumuşatılmış görüntüyü ham ölçüm gibi sun.
- **Don't** ikon yerine metin glifi (⏸ ↺ ‹ ›) kullan; ikonlar kare uçlu çizgi SVG.
- **Don't** yeni bağımlılık ya da CDN yazı tipi ekle.
- **Don't** direction contract'ı (`.impeccable/surfaces/`) tarayıcıya giden dosyalara kopyala.

## Kodla belge arasındaki sapmalar (canonize edilmeyenler)

Belge gerçekten yapılanı kaydeder; aşağıdakiler kodda var, kural değildir, düzeltilmeden bırakıldı.
1. **Üç ayrı token sözlüğü.** Kabuk `style.css` (`--g0/--ch/--y/--l1…`), oynatıcı `mac.css` (`--zemin/--metin/--vurgu/--kenar…`) ve pas sayfaları (satır içi kopya) aynı değerleri ayrı adlarla tutar; tek kaynak yok.
2. **Eski tema kalıntısı.** `web3d/style.css` hâlâ eski paleti (#0f1613 zemin, `border-radius: 10px`, `backdrop-filter: blur(8px)`, daire lejant ikonları) taşır; `mac.css` ve `index.css` bunları ezer. Ezilmeyen kalıntılar: `.kart` giriş animasyonu (`@keyframes kart`, 0,35 s, 6 px kayma) ve kullanılmayan `.ipucu`/`.renk` kuralları.
3. **Hayalet camgöbeği iki değer:** pas sayfaları #8fe0ea, 3D lejant/bağ #8fd3e0.
4. **Hayalet hücum kehribarı** (#d9a441) sarıya (#f2b632) yakın; yalnız kesik kenarla ayrışıyor, kural ihlali değil ama yakın tonlar.
5. **Fark bağı gradyanı turuncu ucu** (#ffa24a) paletin dışında; veri ölçeği olarak kabul edildi.
6. **Metin glifleri:** `pas_sim.html` düğmeleri "⏸ Duraklat", "↺ Baştan", `pas.html` "‹ önceki / sonraki ›"; ikon SVG kuralına aykırı, canonize edilmedi.
7. **Sekme seçimi tebeşir, sarı değil** ("seçili = sarı" kuralının istisnası); sol liste sekmeleri ikincil gezinme sayıldı.
8. **`.mini-etiket.yesil`** adı yeşil der, boyası tebeşir; sınıf adı yanıltıcı.
9. **Yazı ölçeği:** pas sayfaları gövde 18 px (projektör okunurluğu), kabuk 14 px; tek ölçek değil.
10. **Dok yüksekliği:** `--dok` mac.css 150 px, index.css 120 px (segment oynatıcıda tek satır zaman çizgisi).
11. **Satır içi gizleme:** `web3d/index.html`'de bazı çipler `style="display:none"` ile açılıyor (Hücum etiketleri, Hücum bağı, Yumuşatma); `main.js` göstermek için `style.display` kullanıyor.
