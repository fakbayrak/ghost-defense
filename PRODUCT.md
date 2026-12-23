# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Birincil: bitirme projesi jürisi ve danışman (Dr. Öğr. Üyesi Kerem Gencer). Final sunumu ve demo videosunda arayüzü Faruk Akbayrak kullanır, jüri ekranda izler. İş: modelin ne yaptığını ve sonuçların kalitesini birkaç dakikada ikna edici biçimde görmek. (Faruk, 2026-12-20)

## Product Purpose
Futbol için derin öğrenme tabanlı "hayalet savunma" sisteminin yerel demo arayüzü. Hücum ve top hareketinden savunmanın nerede olmasının **beklendiğini** (tipik savunma, ideal değil) üretir; gerçek ile hayalet arasındaki fark 3D sahnede ve haritada gösterilir. Başarı: jüri iki veri kolunu, kalite farklarını ve modelin çıktısını yanlış anlamadan kavrar.

## Positioning
Üretken model (B-spline katsayılarında difüzyon) ile üretilen hayalet savunma + tepki veren hayalet hücum; resmi tracking verisinden ve yayın videosundan aynı 3D sahneye. "Tipik, ideal değil" ayrımı her yerde korunur.

## Operating Context
- Yerel FastAPI sunucusu (`python scripts/web_sunucu.py` → `http://127.0.0.1:8000`), RTX 5070 dizüstü, Chrome; sunum ekranı/projektör ve demo videosu kaydı.
- **İki veri kolu, eşit ağırlıkta** (Faruk, 2026-12-20):
  - **Tracking verisi:** IDSSE resmi çok kameralı DFL tracking (25 Hz); tam maç modu (J03WOH, ölü toplar dahil, hayalet savunma + hayalet hücum), segment/tepki/korner sahneleri; Pas modülü (PFF tracking + StatsBomb 360). Kalite yüksek.
  - **Video girişi:** yayın videosundan yerel ön uçla (YOLO11 + BoT-SORT + PnLCalib + SigLIP) çıkarılan konumlar; SoccerNet-GSR klipleri, TRT kesitleri, web'den yüklenen kesitler. Kalite daha düşük (GSR test: eşleşme %80,5, konum medyanı 0,60 m, hayalet hatası etikete göre +0,70 m); kadraj dışı oyuncular tahminle doldurulur.
- Önceden kaydedilmiş kesitler; canlı akış yok.

## Capabilities and Constraints
- Sekmeler/işlevler: video yükleme (SSE ilerleme, GPU kilidi), kayıtlı sahneler, tam maç modu (`web3d/mac.html`), pas isabet haritası (`web3d/pas.html`) ve simülasyonu (`web3d/pas_sim.html`), 3D sahne (`web3d/index.html`; yayın/oyuncu gözü/serbest kamera).
- 3D sahne iframe'de gömülü; `web3d/index.html` ve segment sahneleri bozulmamalı.
- Yerel çalışma; yeni bağımlılık eklenmez (Three.js mevcut).
- Arayüz dili yalnız Türkçe (Faruk, 2026-12-20); Türkçe karakterler doğru görünmeli.

## Evidence on Hand
Gerçek sonuçlar `outputs/sonuclar/` (ana tablo, C2ST, transfer, sağlamlık, video V7), maç verisi `outputs/mac3d/`, sahneler `outputs/sahne3d/`, pas demo `outputs/pas_demo/`. Kullanıcı yorumu, müşteri, karşılaştırmalı başarı iddiası yok; uydurulmaz.

## Product Principles
1. Tipik ≠ ideal: hayalet her yerde "tipik/beklenen savunma" olarak adlandırılır.
2. Kaynağı ve kaliteyi gizleme: her sahnede veri kolu ve kalite notu görünür.
3. Jüri birkaç dakikada anlamalı: önce sonuç, ayrıntı isteğe bağlı.
4. Sayılar yalnız ölçülmüş sonuçlardan.
