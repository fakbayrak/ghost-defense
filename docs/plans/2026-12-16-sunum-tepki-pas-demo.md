# Danışman sunumu demosu: tepki veren hücum + pas sayfaları — 2026-12-16

Faruk (2026-12-16): bugün danışman sunumu; hayalet savunma – tepki veren hücum – pas üçlüsü gösterilecek. Önce iki ayrı JS sayfası,
sonra maç modu planı (iki katman da maç moduna girecek). Mevcut demo (`web3d/index.html`, `main.js` ve modülleri, `sahne3d_aktar.py`,
`mixamo_glb.py`) değişmez; yalnız yeni dosyalar. Sunucu: proje kökünde `python -m http.server`.
Metinlerde ayrım: model ideal değil TİPİK davranışı gösterir.

| # | İş | Durum |
|---|---|---|
| S1 | **Tepki veren hücum sayfası** `web3d/tepki.html` (+ `tepki.js`): r1b (`outputs/modeller/ayar/r1b_df_l0.04`) ile 3–5 segment dışa aktarımı (`sahne3d_aktar.py --ortak`, değişmeden) → 2D taktik tahta: gerçek hücum soluk / üretilen hücum / hayalet savunma / gerçek savunma katmanları açılır-kapanır, oynat-duraklat-sar, hız, segment seçimi. Aynı JSON mevcut 3D demoda da açılır | bitti 2026-12-16: `scripts/tepki_aktar.py` (r1b + saha izdüşümü; `sahne3d_aktar.aktar` ile aynı JSON), 3 segment `outputs/sahne3d/*_tepki.json` (10 Hz, NaN yok) |
| S2 | **Pas sayfası** `web3d/pas.html` (+ `pas.js`), veri `scripts/pas_aktar.py` (yeni): P3 paslarından seçki (başarılı/başarısız, hayalet farkı büyük/küçük) → pas anı konumları, gerçek + hayalet savunma, pas olasılığı (gerçek / hayalet difüzyon / savunmasız); hedef konumu üzerinde olasılık ısı haritası (gerçek vs hayalet) | bitti 2026-12-16: 35 pas (test katı modeli), 53×35 ızgara ısı haritası (alıcısız hedef = dağılım dışı, yön gösterir; gerçek hedefte sapma ort. 0,02). Bulgu: P3 "%45" yanlış okumaydı → hayalet açığın %54'ünü kapatır (notlar düzeltildi) |
| S3 | Maç modu planı (B) iki katmanla: tepki veren hücum + pas olasılığı | S1–S2 sonrası |
