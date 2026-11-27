# Agent mimarisi (2026-11-23)

## Sorun
`.claude/` kökündeki 6 agent dosyası (belge, data, deploy, ml, ui, web) Claude Code tarafından yüklenmiyordu
(doğru yer `.claude/agents/`) ve başka bir projeden (futperf: GPS skorları, Streamlit, uv, U15 oyuncuları) kopyalanmıştı.
Yolların, test komutunun ve kuralların hiçbiri bu repoya uymuyordu.

## Karar
- `.claude/agents/` altında projeye uyarlanmış 3 agent:
  - `web` — literatür / veri seti / yöntem araştırması (Sonnet, low). Dosya düzenlemez; `docs/literatur_kayit.json`'a yazmaz,
    yalnız aday önerir (yeni makale kullanıcı onayıyla eklenir).
  - `belge` — `docs/` altındaki notlar, taslak, takvim (Sonnet, medium). Sayıları yalnız `outputs/sonuclar/` ve
    `docs/deney_notlari.md` / `docs/veri_notlari.md`'den alır. `docs/plans/`, `docs/arsiv/`, `literatur_kayit.json` salt okunur.
  - `deney` — `src/ghostdef/`, `scripts/`, `tests/` üzerinde model/veri kodu ve deney koşusu (Sonnet, medium).
    Maç bazlı bölme, seçim yalnız doğrulamada, sabit seed, tek GPU'da tek koşu.
- `ui`, `deploy` silinir (projede karşılığı yok); `data` + `ml` → `deney`.
- Eski dosyalar silinir (kullanıcı kararı).
- Genel işler için global `worker` sürer.

## Yeni agent tetikleyicileri
- Three.js oyuncu gözü görünümü başlarsa → `gorsel` agent'ı (`web/` ya da `viz/` klasörü sahipliğiyle).
- Bir alan sürekli `deney` ile paralel yürümek zorunda kalırsa (ör. pas modeli 11. hafta) → ayrı agent.

## Ek (2026-11-27): `colab` agent'ı
- Colab koşularını Drive üzerinden **salt okuyarak** izler (biten/bekleyen, kalan süre, GPU ≠ L4, yarım iş, hata).
  Hücre çalıştırmaz: Colab'ın API'si yok, tarayıcı otomasyonu kırılgan; çalışma zamanı türü ve compute kararı kullanıcıda.
- Sonnet low; uzun koşuda `/loop` ile çağrılır. Plan `docs/plans/2026-11-27-l4-lstm-metrica.md` Bölüm 4.

## Doğrulama
- Yeni oturumda agent listesinde `web`, `belge`, `deney` görünmeli (agent'lar oturum başında yüklenir).
