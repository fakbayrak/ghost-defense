# GSR test klipleri görsel dışa aktarımı (2D mini harita + 3D sahne) — plan

Onay: Faruk, 2026-12-18. Üst plan: `docs/plans/2026-12-16-video-girisi.md`.

## Amaç
SoccerNet-GSR test bölmesinden katı `>0,5` hücum gözlenen oranı kuralını geçen yüksek kaliteli iki klipte (**`086`** ve **`094`**)
uçtan uca video girişi akışını (`r1b_df_l0.04` `kisa` ortak model hücum doldurma + `d3_v` K=20 Hann birleştirmeli hayalet savunma)
ve aynı bölümün etiket (referans) karşılığını hem 2D mini harita animasyonu (`.gif` / `.mp4`) hem de `web3d/index.html` ile uyumlu
3D sahne JSON'u olarak dışa aktarmak.

## Yöntem
- Mevcut kodlara dokunulmaz; yalnız yeni betik `scripts/gsr_goruntu_aktar.py`.
- Her klipte `video` kolunda hücum gözlenen oranı `> 0,5` olan, aynı hücum takımlı en uzun kesintisiz pencere dizisi (`video_giris.boluklere_ayir`) seçilir:
  - `086`: pencere `0..7` (8 pencere = 12,0 s; `--kenar 5` kırpmasıyla 11,0 s, hücum gözlenen ort. 0,65).
  - `094`: pencere `1..13` (13 pencere = 17,0 s; `--kenar 5` kırpmasıyla 16,0 s, hücum gözlenen ort. 0,60).
- Model çağrıları (`video_model_doldur.hucum_uret`, `video_degerlendir.uret_k` / `uret`) V4 ile birebir aynı yuva sırasında yapılır;
  Hann birleştirmeden önce ardışık pencerelerin saha oyuncusu yuvaları (1..10, kaleci 0 sabit) 40 örtüşen kare üzerinden Macar eşleştirmesiyle
  hizalanır (pencereler arası yuva takası sıçramasını giderir).
- Çıktılar (veri türevi, git dışı):
  - `outputs/mini_harita/gsr_{086,094}_{video,etiket}.{gif,mp4}`
  - `outputs/sahne3d/gsr_{086,094}_{video,etiket}.json`
