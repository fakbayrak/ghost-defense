# Oyuncu gözü 3D v1 — Ek hedef 2 (2026-12-10, onaylı)

Takvim satır 39 (11. hafta). v2 (avatar + yumuşatma) satır 42, entegrasyon satır 43.

## Amaç
Bir pozisyonu Three.js ile 3D'de oynatmak: saha, kapsül oyuncular, top (z dahil), hayalet savunma; serbest kamera ve seçilen
oyuncunun gözünden kamera. Fotogerçekçilik kapsam dışı.

## Tasarım
1. **Dışa aktarım** `scripts/sahne3d_aktar.py <maç> <segment> [--hayalet <npz>]` → `outputs/sahne3d/<maç>_seg<n>.json`
   (10 Hz; kare başına 22 oyuncu x/y + maske, top x/y/z, takım, forma/rol; varsa hayalet savunma x/y). Model çalıştırmaz;
   hayalet katmanı v1'de opsiyonel ve hazır dosyadan. Çıktı veri türevi → `outputs/` altında, git'e girmez.
2. **Sahne** `web3d/` (`index.html` + `main.js`, Three.js importmap ile CDN'den, derleme yok): 105×68 saha çizgileri, kapsül
   oyuncular (takım rengi; hayalet yarı saydam), top küresi, oynat/durdur + zaman çubuğu, hız 0,5/1/2×; kamera: orbit (varsayılan)
   ve oyuncu gözü (seçilen oyuncunun konumunda 1,7 m yükseklik, hareket yönüne / topa bakan). JSON dosya seçiciyle ya da
   `?veri=` ile yüklenir. Çalıştırma: `python -m http.server` (proje kökünden) → tarayıcı.
3. Türkçe arayüz metinleri; klavye ile oynat/durdur ve oyuncu değiştirme.

## Kabul
J03WOH'un bir segmenti (mini harita GIF'iyle aynı, seg101) tarayıcıda akıcı oynar; oyuncu gözüne geçiş çalışır; konumlar mini
haritayla tutarlı (göz kontrolü + dışa aktarımda 1 basit test: JSON'daki konum npz ile aynı).

## Sahiplik
`frontend` agent'ı: yalnız `web3d/`, `scripts/sahne3d_aktar.py`, `tests/test_sahne3d.py`. Model işine (src/ghostdef/modeller,
data/pencere, ayar_turu) dokunmaz.

## Durum
- [x] Dışa aktarım + test (2026-12-11, 1 test geçti)
- [x] Sahne v1 (2026-12-11; headless ekran görüntüsü doğru, etkileşim kullanıcı denetiminde)
- [ ] Takvim satır 39, CLAUDE.md
