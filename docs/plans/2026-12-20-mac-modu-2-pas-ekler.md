# Maç modu 2 (ölü toplar + hayalet hücum), Pas sekmesi, rapor Ekleri — 2026-12-20

Önceki: `2026-12-20-mac-modu.md` (v1: yalnız canlı oyun, hayalet savunma). Faruk onayı 2026-12-20.

## Kararlar
- **Ölü toplar dahil tam maç** (J03WOH): ham IDSSE → 10 Hz, mutlak koordinat; kare başına canlı/ölü bayrağı. Ölü topta oyuncu + top oynatılır, hayalet yok (modeller yalnız canlı oyunla eğitildi).
- **Hayalet hücum:** `r1b_df_l0.04` (Kademe 1b, t0, A; bir-maçı-dışarıda-bırak), çıkarımda saha izdüşümü açık (`scripts/tepki_aktar.py` ile aynı). Yalnız topa sahip olmayan hücumcular. Hayalet savunma **d3_v** kalır (proje kararı: hayalet savunma d3_v, hücum üretiminde r1b).
- **Pas sekmesi:** web panelinde "Pas": İsabet haritası (`web3d/pas.html`) + Simülasyon (`web3d/pas_sim.html`); sunucu `/outputs/pas_demo` yayınlar (sayfalar bu yüzden görünmüyordu).
- **Ekler:** `docs/rapor/06_ekler.md`; Materyal ve Metot çizelgeleri + Bulgular'daki ayrıntı çizelgeleri Ekler'e; ana karşılaştırma ve hüküm özeti metinde kalır.

## Şema v2 (`outputs/mac3d/<maç>.json` + `.bin`; v1 ile geriye uyumlu okunur)
- meta ek: `surum: 2`, `n` = tam maç kare sayısı; `segmentler[].bas/son` tam zaman çizgisindeki canlı segment aralıkları.
- ikili ek alanlar: `canli` [n] (Float32 0/1), `hayalet_hucum` [n,P,2] (yalnız o karede üretilen hücumcu; topa sahip, üretilmeyen, ölü top ve savunan oyuncular NaN).
- Diğer alanlar v1 ile aynı anlamda (`t` period içi s, `period`, `xy` mutlak/NaN, `top`, `hayalet`).

## Adımlar
| # | İş | Sahip | Durum |
|---|---|---|---|
| N1 | `mac_aktar.py` v2: tam maç (ölü top dahil) + `canli` + `hayalet_hucum` (r1b, izdüşüm); J03WOH yeniden; testler | backend | bitti (2026-12-20; J03WOH v2: n 54 886, canlı %50,3, 10,6 MB gzip; pytest 261) |
| N2 | `app.py`: `/outputs/pas_demo` mount + test | backend | bitti (2026-12-20) |
| N3 | `mac.js` v2: ölü top oynatma (zaman çizgisinde gri, "ölü top" etiketi, hayalet gizli), hayalet hücum (altın, aç/kapa, fark bağı); v1 dosyası da açılır | frontend | bitti 2026-12-20 (sahte v2 + gerçek v1 ile CDP 144 fps; Pas sekmesi Faruk Chrome’da iki sayfa hatasız) |
| N4 | Web paneli "Pas" sekmesi (iki sayfa seçimi, iframe) | frontend | bitti 2026-12-20 (sahte v2 + gerçek v1 ile CDP 144 fps; Pas sekmesi Faruk Chrome’da iki sayfa hatasız) |
| N5 | `06_ekler.md` + çizelge taşıma; şekil işi bitince docx yeniden; 4.5.5 maç modu v2 ile güncellenir | belge | md bitti 2026-12-20 (`06_ekler.md` 11 ek / 39 çizelge; 3.1–3.2, 4.3–4.8 Ekler’e; ana metin ≈ −4,5 s); 4.5.5 v2 güncellendi (2026-12-20); docx, arayüz yeniden tasarımı sonrası (Şekil 4.11–4.12 yeni ekran görüntüsüyle) |
| N6 | Doğrulama: pytest, tarayıcı (Faruk Chrome), `inceleme` | orchestrator | bekliyor |
