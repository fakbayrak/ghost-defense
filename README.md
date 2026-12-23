# Hayalet Savunma

Futbolda hücum oyuncularının ve topun hareketine bakarak **savunmanın nerede olmasının beklendiğini** üreten derin öğrenme sistemi. Gerçek savunma ile üretilen "hayalet" savunma arasındaki fark, 2D mini haritada ve tarayıcıda çalışan 3D sahnede gösterilir.

![3D sahne: yarı saydam oyuncular modelin ürettiği hayalet savunma](.impeccable/review/seg-j03-1440.png)

*Yarı saydam oyuncular hayalet savunmadır; çizgiler gerçek oyuncu ile hayaleti arasındaki farkı gösterir.*

> **Hayalet, ideal savunma değil, tipik savunmadır.** Model "en doğru" konumu değil, benzer durumlarda savunmaların genelde nerede durduğunu öğrenir. Hayaletten sapmak tek başına hata demek değildir.

Bu depo, Afyon Kocatepe Üniversitesi Bilgisayar Mühendisliği Bölümünde yapılan bir dönem projesinin kodunu, deney notlarını ve sonuç tablolarını içerir.

**İçindekiler:** [Özet sonuçlar](#özet-sonuçlar) · [Problem](#problem-ve-deney-düzeni) · [Modeller](#modeller) · [Ayrıntılı sonuçlar](#ayrıntılı-sonuçlar) · [Ek çalışmalar](#ek-çalışmalar) · [Kurulum](#kurulum) · [Veri](#veri) · [Kullanım](#kullanım) · [Depo yapısı](#depo-yapısı) · [Sınırlılıklar](#sınırlılıklar) · [Lisans ve atıf](#lisans-ve-atıf)

## Özet sonuçlar

| Araştırma sorusu | Yanıt |
|---|---|
| **1.** Üretken model, deterministik modelden daha gerçekçi hayalet üretir mi? | **Difüzyon için evet, CVAE için büyük ölçüde hayır.** Difüzyonun takım şekli gerçeğe belirgin biçimde daha yakın. Ortalama konum hatasındaki kazanç ise küçük. |
| **2.** Büyük ama gürültülü yayın verisiyle ön eğitim işe yarar mı? | **Evet.** 64 maçlık PFF ön eğitimi hatayı 1/3/5 maçlık ince ayarda 0,39 / 0,26 / 0,21 m düşürür; 21 kat × tohum çiftinin 21'inde. |
| **3.** Model gürültülü girişe dayanıklı mı? | **Savunma geçmişi verilmezse simülasyonda evet** (yaklaşık +0,1 m). Savunma geçmişi verilen kurulum gürültüde çöker. Gerçek videoda bozulma simülasyondakinden büyüktür. |

## Problem ve deney düzeni

Girdi, 5 saniyelik bir pencerede 10 Hz örneklenmiş hücum oyuncuları ve toptur. Çıktı, 11 savunmacının konumlarıdır.

| Kurulum | Modele verilen | Amaç |
|---|---|---|
| **A: hayalet** | 5 s boyunca hücum + top. Savunma hiç verilmez. | Tipik savunmayı üretmek (projenin ana görevi) |
| **B: tahmin** | A'dakiler + savunmanın ilk 2 saniyesi | Savunmanın sonraki 3 saniyesini tahmin etmek |

- **Bölme maça göredir.** IDSSE'de bir maç dışarıda bırakılır (7 kat). Aynı maçın kareleri eğitim ve teste dağılmaz.
- **Ortak format:** 105×68 m saha, hücum hep soldan sağa, ölü toplar ayıklanmış, eksik oyuncular için maske.
- **Savunmacı sırası:** Oyuncular, yalnız eğitim maçlarından öğrenilen bir şablona Macar algoritmasıyla atanır. Böylece her çıktı yuvası sabit bir role karşılık gelir.
- **Tekrar:** Ana modeller 3 tohumla eğitildi. Model ayarları doğrulama maçıyla seçildi.

| Ölçüt | Anlamı |
|---|---|
| ADE / FDE | Son 3 saniyedeki ortalama / son karedeki konum hatası (m) |
| ortADE | Üretken modelde örneklerin ortalamasının hatası |
| minSADE₂₀ | 20 örnek içindeki en iyi sahnenin hatası |
| Genişlik / derinlik W1 | Üretilen ve gerçek takım şekli dağılımlarının uzaklığı (m) |
| İvme aşımı | Gerçekçi ivme eşiğini aşan hareketlerin oranı; titremeyi yakalar |
| C2ST AUC | Bir sınıflandırıcının gerçek ile üretileni ayırma başarısı; 0,5 = ayıramıyor |

Tüm ölçütlerde düşük değer daha iyidir. C2ST'de ideal değer 0,5'tir.

## Modeller

| Model | Tür | Kod |
|---|---|---|
| Rol ortalaması, topa göre rol ortalaması, sabit hız | Baseline | [`baseline/basit.py`](src/ghostdef/baseline/basit.py) |
| Rol başına LSTM | Deterministik | [`modeller/lstm.py`](src/ghostdef/modeller/lstm.py) |
| Transformer | Deterministik | [`modeller/transformer.py`](src/ghostdef/modeller/transformer.py) |
| Koşullu VAE | Üretken | [`modeller/cvae.py`](src/ghostdef/modeller/cvae.py) |
| **Difüzyon** (B-spline katsayılarında, 5 adımlı DDIM) | Üretken, **ana model** | [`modeller/difuzyon.py`](src/ghostdef/modeller/difuzyon.py) |

Difüzyon, konumları kare kare değil 10 kübik B-spline katsayısı olarak üretir. Bu seçim, kare kare konum üreten Transformer ve CVAE'de görülen titremeyi büyük ölçüde giderir.

## Ayrıntılı sonuçlar

### IDSSE, kurulum A

| Model | ADE / ortADE (m) | minSADE₂₀ (m) | İvme aşımı (%) | Genişlik W1 (m) | Derinlik W1 (m) |
|---|---|---|---|---|---|
| Topa göre rol ortalaması | 9,85 | — | 11,5 | 5,25 | 5,62 |
| LSTM | 5,80 ± 0,02 | — | 8,6 | 3,31 | 3,79 |
| Transformer | 5,63 ± 0,01 | — | 97,3 | 2,42 | 3,42 |
| CVAE | 5,62 ± 0,00 | 5,15 ± 0,04 | 98,0 | 2,22 | 3,15 |
| **Difüzyon** | 5,59 ± 0,01 | **5,05 ± 0,01** | 12,3 | **1,29** | **1,77** |
| Transformer + PFF ön eğitimi | **5,52 ± 0,02** | — | — | — | — |

PFF ve IDSSE'yi baştan birlikte kullanan eğitim 5,49 m verir; ön eğitimli modelle farkı anlamlı değildir. Ön eğitimli modellerde gerçekçilik ölçülmedi. Kurulum B'de sabit hız 1,80, LSTM 1,15, Transformer 0,98, CVAE 1,01, difüzyon 0,96 m'dir.

![Model zinciri](outputs/sonuclar/ana_zincir.png)

**Metrica (sıfır atış):** Eğitimde hiç kullanılmayan 3 maçta difüzyon takım şeklinde yine en iyidir (W1 0,72 / 1,00 m; Transformer 1,41 / 2,18 m). Ortalama hatada ise avantajı yoktur: difüzyon 5,38, Transformer 5,33 m.

### Transfer öğrenme

![Transfer deneyi](outputs/sonuclar/transfer_grafik.png)

Temiz veri azaldıkça ön eğitimin katkısı büyür.

### Gerçekçilik: C2ST

| Model (IDSSE) | Takım şekli AUC | 1D-CNN AUC |
|---|---|---|
| Gerçek – gerçek kontrolü | 0,501 | 0,489 |
| **Difüzyon** (tek örnek) | **0,821** | **0,648** |
| CVAE | 0,952 | 0,743 |
| Transformer | 0,943 | 0,785 |
| LSTM | 0,956 | 0,811 |

İvme dahil tüm özellikler verildiğinde her modelde AUC 0,999'un üzerindedir. Yani difüzyon daha gerçekçidir, ama **hiçbir model gerçek veriden ayırt edilemez düzeyde değildir**.

### Sağlamlık

Kamera alanı ve konum gürültüsü birlikte simüle edildiğinde kurulum A'da hata Transformer için 5,63'ten 5,71 m'ye, difüzyon için 5,59'dan 5,74 m'ye çıkar. Kadraj dışındaki oyuncuları gizlemek hatayı yaklaşık iki katına çıkarır; konumlarını tahminle doldurmak bunu giderir.

Kurulum B'de en hafif gürültü bile Transformer'ın hatasını 0,98'den 3,5 m'ye çıkarır. Bu yüzden video girişinde A kullanılır.

Tüm tablolar [`outputs/sonuclar/`](outputs/sonuclar/), yorumlar [`docs/deney_notlari.md`](docs/deney_notlari.md) içindedir.

## Ek çalışmalar

| Çalışma | Sonuç |
|---|---|
| **3D görünüm** | Three.js sahnesi: yayın, oyuncu gözü ve serbest kamera; tek segment ya da tam maç. |
| **Video girişi** | Yayın videosundan konum çıkarıp hayalet üretir. SoccerNet-GSR'nin 54 test klibinde eşleşme medyanı %80,5, konum hatası medyanı 0,60 m. Difüzyonun hatası etiketli girişe göre +0,70 m artar. Bu değerlendirmede top ve hücum yönü etiketten gelir. |
| **Pas isabeti** | 61.218 PFF pasında Transformer: log-loss 0,298, ROC-AUC 0,886 (3 tohum). Gradyan artırma: 0,304 / 0,881. |
| **Tepki veren hücum** | Savunma ve topsuz hücum birlikte üretilir. Önceden konan ölçütlerin tamamını **geçemedi**. |
| **Kapalı döngü (20 s)** | Model kendi çıktısıyla devam eder. Ölçütleri **geçemedi**: hareket pürüzlü, takım şekli kayıyor. |
| **Korner ve serbest vuruş** | Keşif amaçlı. PFF kornerlerinde Transformer (3,44 m) en iyi; difüzyonun üstünlüğü yok. |

![Tam maç modu](.impeccable/review/mac-lejant-acik.png)

## Kurulum

Python 3.11 veya üstü gerekir. Eğitim ve video işleme için CUDA destekli GPU önerilir; proje Windows 11, RTX 5070 Laptop (8 GB) ve Colab L4 üzerinde geliştirildi.

```powershell
git clone https://github.com/fakbayrak/ghost-defense
cd ghost-defense
python -m venv .venv
.venv\Scripts\Activate.ps1

# GPU için (CPU yeterliyse: pip install torch)
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -e . "kloppy==3.19.*" numpy pandas scipy scikit-learn matplotlib mplsoccer openpyxl opencv-python fastapi uvicorn python-multipart httpx python-docx pyyaml requests shapely pytest
```

Linux ve macOS'ta ortam `source .venv/bin/activate` ile etkinleşir. Bağımlılıklar `pyproject.toml` içinde tanımlı değildir, bu yüzden elle kurulur.

| İş | Ek paket |
|---|---|
| PFF verisini indirmek | `gdown` |
| Video girişi | `ultralytics`, `boxmot`, `transformers`, `remotezip`, `yt-dlp` ve `PATH` üzerinde `ffmpeg` |
| Oyuncu modelini hazırlamak, sinematik render | Blender 5.x |

Testler:

```powershell
python -m pytest -q
```

Veri indirilmemiş temiz bir kurulumda 261 testin 260'ı geçer. `test_top_hatasi_ve_pencere_bas`, depoda olmayan `data/raw/gsr/valid_etiket.zip` dosyasını istediği için başarısız olur.

## Veri

**Depoda ham veri, işlenmiş veri ve eğitilmiş model ağırlığı yoktur.** Verileri kaynağından indirip modelleri eğitmen gerekir.

| Kaynak | İçerik | Projedeki rolü | Koşul |
|---|---|---|---|
| [IDSSE](https://doi.org/10.1038/s41597-025-04505-y) (Bassek vd., 2025) | 7 Bundesliga maçı, 25 Hz | Eğitim ve ana test | CC BY 4.0 |
| PFF FC / Gradient Sports | 2022 Dünya Kupası, 64 maç, ~30 Hz yayın tracking'i | Ön eğitim, pas modeli, korner | Kullanım iznini PFF'den al; yeniden dağıtma |
| [Metrica Sports](https://github.com/metrica-sports/sample-data) | 3 anonim maç | Sıfır atış testi | Kaynak belirt |
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | 2022 Dünya Kupası olay + 360 | Kamera alanı, pas modeli | StatsBomb kullanıcı sözleşmesi |
| [SoccerNet-GSR](https://github.com/SoccerNet/sn-gamestate) | 30 saniyelik yayın klipleri | Video girişi | Kaynağın lisansı |

```powershell
python scripts/veri_idsse_indir.py
python scripts/veri_isle.py

python scripts/veri_pff_indir.py
python scripts/veri_isle.py --kaynak pff

python scripts/veri_statsbomb_indir.py
```

Metrica dosyalarını (`Sample_Game_*`) alt klasör olmadan `data/raw/metrica/` içine kopyala, sonra `python scripts/veri_isle.py --kaynak metrica` çalıştır.

Yalnız IDSSE ile başlayabilirsin; ham dosyaları yaklaşık 2,5 GB'dir. PFF 3,7 GB'dir. İşlenmiş dosyalar `data/processed/<kaynak>/<maç>.npz` olarak yazılır. Alanlar ve bilinen veri sorunları [`docs/veri_notlari.md`](docs/veri_notlari.md) içindedir.

## Kullanım

Betikler depo kökünden çalıştırılır. Çoğunun başında ayrıntılı kullanım açıklaması vardır.

### Eğitim ve değerlendirme

```powershell
# Baseline'lar ve tek tohumlu modeller
python scripts/baseline_degerlendir.py --sablon
python scripts/lstm_egit.py --sablon
python scripts/transformer_egit.py

# Hızlı deneme: tek kat, 2 epoch
python scripts/transformer_egit.py --kurulum A --kat J03WMX --epoch 2

# Difüzyon: önce aday seçimi, sonra 3 tohum
python scripts/ayar_turu.py --asama d1
python scripts/ayar_turu.py --asama d3
python scripts/ayar_turu.py --asama d3b

# Hücum üretimi (tam maç modu ve video hattı için): r1, ardından r1b
python scripts/ayar_turu.py --asama r1
python scripts/ayar_turu.py --asama r1b --lam 0.04

# PFF ön eğitimi ve transfer deneyi (tek tohum)
python scripts/onegitim.py --esik 0 --test-idsse
python scripts/transfer.py --devam
```

`ayar_turu.py` yarıda kesilirse aynı komutla kaldığı yerden sürer. Tüm aşamalar dosyanın başında listelidir; Colab karşılıkları [`notebooks/`](notebooks/) içindedir.

Makale düzeyindeki tablolar için ilgili modellerin tamamı eğitilmiş olmalıdır: `saglamlik.py`, `gercekcilik.py`, `sifir_atis.py`, `c2st.py`. `ana_sonuclar.py` bunların CSV'lerini birleştirir.

### Görselleştirme

```powershell
# 2D mini harita: gerçek + hayalet
python scripts/hayalet_harita.py J03WMX

# 3D: tek segment ve tam maç (difüzyon modeli gerekir; tam maç ayrıca r1b modelini ister)
python scripts/sahne3d_aktar.py J03WOH 101 --model d3_v
python scripts/mac_aktar.py J03WOH

# Web arayüzü
python scripts/web_sunucu.py
```

Arayüz `http://127.0.0.1:8000` adresinde açılır. Bilmen gerekenler:

- **3D varlıklar depoda yoktur.** Mixamo oyuncu modelini kendin indirip `scripts/mixamo_glb.py` ile hazırlaman gerekir. Beklenen dosyalar betikte, doku kaynakları [`web3d/LISANSLAR.md`](web3d/LISANSLAR.md) içindedir.
- **İnternet gerekir:** Three.js CDN'den yüklenir.
- **Sunucuyu internete açma.** Yerel kullanım içindir ve giriş koruması yoktur.

### Videodan hayalet savunma

```powershell
python scripts/video_v7_indir.py --modeller
python scripts/video_hayalet_v7.py --video mac.mp4 --ad deneme
```

Eğitilmiş `d3_v` ve `r1b` modelleri gerekir. Hat; oyuncu ve top tespiti (YOLO11), takip (BoT-SORT), saha kalibrasyonu (PnLCalib), takım ayrımı (SigLIP) ve hayalet üretiminden oluşur. RTX 5070 Laptop'ta yaklaşık 8 kare/s işler. En iyi sonuç kesintisiz geniş açı görüntüde alınır.

## Depo yapısı

```text
src/ghostdef/
  data/         veri okuyucular, ortak format, pencereler, şablon, video ön ucu
  baseline/     basit baseline'lar
  modeller/     LSTM, Transformer, CVAE, difüzyon, pas modeli
  servis/       video işleme servisi
  web/          FastAPI sunucusu ve arayüz
  egitim.py, metrikler.py, gercekcilik.py, saglamlik.py, c2st.py
scripts/        indirme, eğitim, değerlendirme ve dışa aktarma betikleri
web3d/          Three.js 3D sahneleri
notebooks/      Colab defterleri
tests/          testler
outputs/sonuclar/   sonuç tabloları ve grafikler
docs/           veri notları, deney notları, literatür ve planlar
```

## Sınırlılıklar

- **Temiz veri az ve dengesiz.** IDSSE yalnız 7 maçtır ve 5'inde Fortuna Düsseldorf oynar.
- **Mutlak hata büyüktür.** Savunmayı görmeden yaklaşık 5,6 m hata kalır. Aynı hücuma birden çok makul savunma karşılık gelebildiği için hatanın bir kısmı görevin doğasındandır.
- **PFF konumlarının çoğu tahmindir.** Kamera dışında kalan oyuncular sağlayıcı tarafından doldurulmuştur; ön eğitim kaybı yalnız görünen savunmacılarda hesaplanır.
- **Video hattı kırılgandır.** Top ve hücum yönü de videodan çıkarıldığında, topa sahip takımın yanlış belirlenmesi sahneyi ters çevirebilir ve hatayı çok büyütür.
- **Taktik değerlendirme aracı değildir.** Hayaletten uzaklık, savunmanın kalitesini ölçmez.

## Lisans ve atıf

Bu depo için genel bir lisans henüz belirlenmedi. Üçüncü taraf bileşenler kendi koşullarına tabidir:

- [`src/ghostdef/data/pnlcalib/`](src/ghostdef/data/pnlcalib/): [PnLCalib](https://github.com/mguti97/PnLCalib) uyarlaması, GPL-2.0-or-later; HRNet bölümleri MIT.
- Video hattında kullanılan YOLO11 ağırlıkları: AGPL-3.0; depoda yer almaz.
- Arayüz yazı tipleri: SIL Open Font License.
- 3D varlıklar: [`web3d/LISANSLAR.md`](web3d/LISANSLAR.md).

Veri kaynakları için teşekkürler: Bassek vd. (IDSSE), PFF FC / Gradient Sports, Metrica Sports, StatsBomb ve SoccerNet.

```bibtex
@misc{akbayrak2026hayalet,
  author = {Akbayrak, Faruk},
  title  = {Futbol Yayınları için Derin Öğrenme Tabanlı Hayalet Savunma Sistemi},
  year   = {2026},
  url    = {https://github.com/fakbayrak/ghost-defense}
}
```
