# Pas isabet / pas başarı olasılığı modeli: aday literatür (2026-12-10)

Not (2026-12-11): 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12 numaralı adaylar onaylanıp `literatur_kayit.json`'a (grup `6-pas-modeli`) ve tabloya eklendi; 8, 13, 14, 15 eklenmedi.

Durum (ilk yazım): yalnız ADAY listesi; literatur_kayit.json ve xlsx'e eklenmedi. `docs/literatur_kayit.json`'daki 35 makale (tablo + yedek) tekrar önerilmedi (TacticAI ve "Better Prevent than Tackle" zaten kayıtlı, bu yüzden yok).
"Doğrulama" sütunu: "doğrulandı" = başlık/yazar/yayın yeri/yıl birincil veya yayıncı sayfasından görüldü; "kısmen" = künye doğrulandı ama belirtilen alan(lar) doğrulanamadı. Sayılar kaynaktan aynen alındı; bulunamayanlar "doğrulanmadı".

| # | Makale İsmi | Yazarların İsmi | Makale Nerede Yayınlandı? | Yıl | Kullanılan Yöntemler | Kullanılan Metrikler | Başarı Oranı | Makale Linki | Doğrulama |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Expected passes: Determining the difficulty of a pass in football (soccer) using spatio-temporal data | Gabriel Anzer, Pascal Bauer | Data Mining and Knowledge Discovery, cilt 36(1), s. 295–317 | 2022 | Top fiziksel yörüngesi + oyuncu hareket vektörleriyle hedef tahmini, ardından XGBoost ile tamamlanma olasılığı (tracking) | Hedef tahmin doğruluğu, AUC | Hedef tahmini: başarılı pasta %93,0, başarısızda %72,0; tamamlanma olasılığı AUC %93,4 | https://doi.org/10.1007/s10618-021-00810-3 | doğrulandı (Crossref özeti) |
| 2 | A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions | Javier Fernández, Luke Bornn, Daniel Cervone | Machine Learning, 110(6): 1389–1427 | 2021 | SoccerMap tabanlı tam evrişimli ağ; pas başarı olasılığı yüzeyi (sigmoid), sıcaklık ölçekleme ile kalibrasyon; 633 PL maçı, 10 Hz tracking | Cross-entropy (log-loss), ECE | Pas başarı olasılığı test: loss 0,1900, ECE 0,0047 | https://doi.org/10.1007/s10994-021-05989-6 (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC8570314) | doğrulandı |
| 3 | SoccerMap: A Deep Learning Architecture for Visually-Interpretable Analysis in Soccer | Javier Fernández, Luke Bornn | ECML-PKDD 2020 Applied Data Science Track (LNCS); arXiv ön baskı sayfası bunu belirtiyor | 2020 | Çok ölçekli tam evrişimli ağ; pas başarısı, pas seçimi, pas değeri yüzeyleri | Log-loss, ECE | Pas başarısı test: SoccerMap log-loss 0,217, ECE 0,0225 (Naive 0,5451; Logistic Net 0,384; Dense2 Net 0,349); 740 PL maçı, 433 295 pas | https://arxiv.org/abs/2010.10202 | kısmen: tablo ar5iv sürümünden, resmi LNCS DOI doğrulanmadı |
| 4 | un-xPass: Measuring Soccer Player's Creativity | Pieter Robberechts, Maaike Van Roy, Jesse Davis | KDD '23 (ACM SIGKDD) | 2023 | StatsBomb 360 anlık görüntülerinden pas başarı olasılığı: el yapımı özellikli gradient boosting ve SoccerMap derin modeli; seçenek bazlı ödül | Makale metrikleri doğrulanmadı | doğrulanmadı (özet sayısal değer vermiyor) | https://doi.org/10.1145/3580305.3599924 | kısmen: künye ve 360 kullanımı doğrulandı (Semantic Scholar + arama); sayılar okunamadı |
| 5 | Pass receiver and outcome prediction in soccer using temporal graph networks | P. Rahimian, H. Kim, M. Schmid, L. Toka | MLSA 2023 (ECML-PKDD çalıştayı), CCIS cilt 2035, s. 52–63, Springer | 2024 | İki Temporal Graph Network: niyetlenen alıcı ve gerçek alıcı olasılığı; seçenek başına (CPSP) ve durum başına (OPSP) pas başarı olasılığı | Doğrulanmadı | doğrulanmadı | https://doi.org/10.1007/978-3-031-53833-9_5 | kısmen: künye ve özet doğrulandı (DFB kaydı); metrik/sonuç okunamadı |
| 6 | Not All Passes Are Created Equal: Objectively Measuring the Risk and Reward of Passes in Soccer from Tracking Data | Paul Power, Héctor Ruiz, Xinyu Wei, Patrick Lucey | KDD 2017 (23. ACM SIGKDD), s. 1605–1613 | 2017 | Tracking özellikleriyle pas risk (tamamlanma olasılığı) ve ödül (şans yaratma) modeli; 2014/15–2015/16 PL, 726 maç; naif (ort. ~%85) ve yalnız başlangıç/bitiş konumu baz modelleriyle kıyas | Doğrulanmadı | doğrulanmadı (naif baz model ~%85 tamamlanma oranı ikincil kaynaktan) | https://doi.org/10.1145/3097983.3098051 | kısmen: künye doğrulandı (ACM/Semantic Scholar); özet ve sonuç sayıları okunamadı |
| 7 | Physics-based modeling of pass probabilities in soccer | William Spearman, Austin Basye, Greg Dick, Ryan Hotovy, Paul Pop | 11th MIT Sloan Sports Analytics Conference | 2017 | Zaman-kesişimi (time-to-intercept) fiziği + istatistiksel model; pas olasılık yüzeyi (fiziksel baseline) | Doğrulanmadı | doğrulanmadı (ikincil kaynaklar: 10 875 pas, olasılıklar gözlenen oranlarla uyumlu) | https://www.researchgate.net/publication/315166647 (Soccermatics ders sayfasının işaret ettiği kayıt; açılmadı) | kısmen: künye ikincil kaynaklardan; birincil metin açılamadı |
| 8 | Making Offensive Play Predictable: Using a Graph Convolutional Network to Understand Defensive Performance in Soccer | Michael Stöckl, Thomas Seidl, Daniel Marley, Paul Power | MIT Sloan Sports Analytics Conference (yıl sayfada yazmıyor; 2021 olduğu ikincil kaynaktan) | 2021 (doğrulanmadı) | GCN ile tracking'den alıcı/pas olasılığı; xPass'te GNN ile küçük iyileşme (ikincil aktarım) | Doğrulanmadı | doğrulanmadı | https://www.sloansportsconference.com/research-papers/making-offensive-play-predictable-using-a-graph-convolutional-network-to-understand-defensive-performance-in-soccer | kısmen: başlık/yazar doğrulandı; özet boş, yıl ve sonuçlar doğrulanmadı |
| 9 | Who can receive the pass? A computational model for quantifying availability in soccer | Uwe Dick, Daniel Link, Ulf Brefeld | Data Mining and Knowledge Discovery, 36(3): 987–1014 | 2022 | Top dinamiği, oyuncu hareketi ve pasör beceri modeli; olası tüm paslar üzerinden "erişilebilirlik" (müdahalesiz ulaşma olasılığı) | Doğrulanmadı | doğrulanmadı (58 profesyonel maç; özet "son teknoloji rakipleri geçti" diyor, sayı yok) | https://doi.org/10.1007/s10618-022-00827-2 | doğrulandı (Crossref özeti); sayı yok |
| 10 | Using Player's Body-Orientation to Model Pass Feasibility in Soccer | Adrià Arbués-Sangüesa, Adrián Martín, Javier Fernández, Coloma Ballester, Gloria Haro | CVPR 2020 Workshops (Computer Vision in Sports), s. 886–887 | 2020 | Poz tahminiyle vücut yönelimi + rakip dizilimi ile pas fizibilite ölçüsü | Top-1 / Top-3 doğruluk | Top-3 > 0,7; başarılı pasta Top-1 0,299 → 0,367, Top-3 0,650 → 0,702 (yönelim eklenince) | https://openaccess.thecvf.com/content_CVPRW_2020/html/w53/Arbues-Sanguesa_Using_Players_Body-Orientation_to_Model_Pass_Feasibility_in_Soccer_CVPRW_2020_paper.html | doğrulandı (arama özeti; tam metin açılmadı); olasılık değil fizibilite skoru |
| 11 | Revisiting Expected Possession Value in Football: Introducing a Benchmark, U-Net Architecture, and Reward and Risk for Passes | Thijs Overmeer, Tim Janssen, Wim P.M. Nuijten | arXiv ön baskı (2502.02565) | 2025 | U-Net tabanlı EPV; pas modeline top yüksekliği; ödül-risk pas değeri; Fernández 2021 çoğaltılamadı | Model loss, ECE, OJN-Pass-EPV kıyas doğruluğu | Durum çifti kıyasında %78 doğru (loss/ECE sayısı özette yok: doğrulanmadı) | https://arxiv.org/abs/2502.02565 | doğrulandı (özet); ön baskı |
| 12 | Passing Heatmap Prediction Based on Transformer Model and Tracking Data | Yisheng Pei, Varuna De Silva, Mike Caine | arXiv ön baskı (2309.01526) | 2023 | Transformer ile pas bitiş konumu ısı haritası, önceki hareketin etkisi; 28 000+ pas | Top-1 doğruluk | "0,7'den fazla Top-1 doğruluk" (özet) | https://arxiv.org/abs/2309.01526 | doğrulandı (özet); ön baskı, başarı olasılığı değil bitiş konumu |
| 13 | Evaluating passing decision-making in professional football: An enhanced MPNN approach to Receiver Selection | Gabriel Masella, Giuseppe Alessio D'Inverno, Max Goldsmith, Gianluigi Rozza | arXiv ön baskı (2605.25696) | 2026 | Dinamik grafta MPNN; kenar: mesafe, açı, baskı; tracking + olay (Needleman-Wunsch eşleme); seçenek başına olasılık/tehdit/yaratıcılık | Top-3 doğruluk (özet sayı vermiyor; başka arama özeti 97,80 dedi, kaynakta doğrulanmadı) | doğrulanmadı | https://arxiv.org/abs/2605.25696 | kısmen: künye ve yöntem doğrulandı; sayılar doğrulanmadı |
| 14 | Hierarchical Possession-Aware Graph Pointer Network for Pass Receiver Selection | Jingyi Wang, Da Li, Kaixin Wang, Zhangqin Huang | WISE 2026 (27. Int. Conf. on Web Information Systems Engineering); arXiv 2609.04803 | 2026 | Olay-merkezli freeze-frame (kısmi görünürlük) üzerinde grafik + işaretçi ağı, alıcı seçimi | Doğrulanmadı | doğrulanmadı (özet "iyileşti" diyor, sayı yok) | https://arxiv.org/abs/2609.04803 | kısmen: künye ve özet doğrulandı; metrik/sayı doğrulanmadı |
| 15 | xPass 360: Upgrading Expected Pass (xPass) Models (hakemsiz sektör yazısı) | Conor Sharpe (Hudl StatsBomb) | Hudl blog, 17 Haziran 2025 | 2025 | Olay verisi + 360 freeze-frame özellikleri (koni içi savunmacılar, Gauss baskı); XGBoost-tarzı xPass, SoccerMap kıyası | Log-loss; kalibrasyon yalnız grafikle | Olay-yalnız 0,314 → xPass 360 0,274; SoccerMap kıyasında SoccerMap 0,217, xPass 360 0,205 (AUC, Brier verilmemiş) | https://www.hudl.com/blog/xpass-360-upgrading-expected-pass-xpass-models | doğrulandı; hakemli değil, StatsBomb 360 ile doğrudan ilgili baseline |

## Projeye ilgisi (aday başına)

1. Anzer & Bauer: tracking tabanlı xPass için en yakın XGBoost baseline ve AUC referansı; PFF verisine uyarlanabilir.
2. Fernández vd. 2021: log-loss + ECE raporlayan, sıcaklık ölçeklemeli pas başarı modeli; kalibrasyon hedefimiz için ana kıyas.
3. SoccerMap: derin (CNN) pas olasılık yüzeyi ve ECE; GNN modelinin baseline'ı.
4. un-xPass: doğrudan StatsBomb 360 üzerinde XGBoost ve SoccerMap karşılaştırması yapıyor, veri seçimimizle birebir örtüşüyor.
5. Rahimian vd.: GNN (TGN) ile seçenek bazlı pas başarı olasılığı; GNN pas modeli için doğrudan öncül.
6. Power vd. 2017: pas risk/ödül ayrımı ve tracking tabanlı tamamlanma modeli; klasik referans.
7. Spearman 2017: fiziksel (time-to-intercept) baseline; Spearman tarzı modelin kendisi.
8. Stöckl vd.: GCN ile pas/alıcı olasılığı; yöntem olarak GNN ve xPass kazancı, ama özet doğrulanamadı.
9. Dick vd.: pas erişilebilirliği (müdahalesiz ulaşma); ghost savunma ile bağ kurulabilir.
10. Arbués-Sangüesa vd.: vücut yönelimi özelliği; tracking'de yoksa 360'ta da yok, ek özellik fikri.
11. Overmeer vd.: ECE/loss raporlayan U-Net, ayrıca pas risk-ödül ve top yüksekliği; PFF'de top z olduğu için uygun.
12. Pei vd.: Transformer ile pas bitiş konumu; Transformer tabanlı pas modeli adayı.
13. Masella vd.: 2026 MPNN, tracking+olay, alıcı seçimi; güncel GNN karşılaştırması.
14. Wang vd.: freeze-frame (360 benzeri, kısmi görünürlük) üzerinde alıcı seçimi; 360 verisi için grafik tasarımı.
15. Hudl xPass 360: 360 özellikleri olay-yalnız modele log-loss'ta kazandırıyor; baseline özellik tasarımı için pratik kaynak.

## Doğrulanamayan alanlar

- #4 un-xPass: kullanılan metrikler ve başarı sayıları (PDF okunamadı).
- #5 Rahimian: metrikler ve sonuç sayıları.
- #6 Power vd.: özet, metrikler, AUC/başarı sayıları (yalnız naif baz ~%85 ikincil kaynaktan).
- #7 Spearman: birincil metin, metrikler, sonuç sayıları, kalıcı link (ResearchGate kaydı açılmadı).
- #8 Stöckl vd.: yayın yılı (2021 ikincil kaynaktan), yöntem ayrıntısı, metrikler, sayılar.
- #9 Dick vd.: sayısal sonuç (özette yok).
- #3 SoccerMap: resmi LNCS DOI'si.
- #11 Overmeer: loss/ECE değerleri (özette yok).
- #13 Masella: sayısal sonuçlar (özette yok).
- #14 Wang vd.: metrikler ve sayılar.
- #10 Arbués-Sangüesa: tam metin açılmadı; sayılar arama özetinden (CVPRW sayfasıyla uyumlu).

## Notlar

- Springer ve ACM sayfaları doğrudan açılamadı (yönlendirme/403); künyeler Crossref, Semantic Scholar, PMC ve arXiv'den alındı.
- Takip için: Teglund tezi (DiVA, GAT + SkillCorner, PL 2024/25) ve Yeni arXiv 2606.09327 ön elemeye alınmadı; içerikleri doğrulanmadı.
