# Ana tablo — model zinciri (otomatik üretildi: scripts/ana_sonuclar.py)

Tohum başına birim (IDSSE: 7 kat/test maçı; Metrica: 7 kat × 3 maç) ortalaması, tohumlar üzerinden ortalama ± std (3 tohum; baseline'lar ve Transformer pürüzsüz tek tohum → std yok). ADE/ortADE: deterministiklerde ADE, üretkenlerde ortalama hayalet hatası (ortADE); minSADE₂₀ ve APD yalnız üretkenlerde. İvme/W1: son 3 s, A kurulumu kıyası için; Metrica ivme aşımı Metrica'nın kendi eşiğiyle. Transfer satırlarında gerçekçilik ölçülmedi (—).


## IDSSE — kurulum A

| Model | tohum | ADE / ortADE (m) | minSADE₂₀ (m) | APD (m) | İvme aşımı (%) | Genişlik W1 (m) | Derinlik W1 (m) |
|---|---|---|---|---|---|---|---|
| Topa göre rol ort. | 1 | 9,85 | — | — | 11,5 | 5,25 | 5,62 |
| LSTM | 3 | 5,80 ± 0,02 | — | — | 8,6 ± 0,3 | 3,31 ± 0,18 | 3,79 ± 0,26 |
| Transformer | 3 | 5,63 ± 0,01 | — | — | 97,3 ± 0,3 | 2,42 ± 0,07 | 3,42 ± 0,06 |
| Transformer pürüzsüz | 1 | 5,60 | — | — | 8,9 | 2,32 | 3,48 |
| CVAE | 3 | 5,62 ± 0,00 | 5,15 ± 0,04 | 2,40 ± 0,05 | 98,0 ± 0,1 | 2,22 ± 0,06 | 3,15 ± 0,24 |
| Difüzyon | 3 | 5,59 ± 0,01 | 5,05 ± 0,01 | 4,59 ± 0,02 | 12,3 ± 0,5 | 1,29 ± 0,14 | 1,77 ± 0,15 |
| Transfer C (5 maç) | 3 | 5,52 ± 0,02 | — | — | — | — | — |
| Transfer D (5 maç) | 3 | 5,49 ± 0,01 | — | — | — | — | — |

## IDSSE — kurulum B

| Model | tohum | ADE / ortADE (m) | minSADE₂₀ (m) | APD (m) | İvme aşımı (%) | Genişlik W1 (m) | Derinlik W1 (m) |
|---|---|---|---|---|---|---|---|
| Sabit hız | 1 | 1,80 | — | — | 0,0 | 0,63 | 0,83 |
| LSTM | 3 | 1,15 ± 0,01 | — | — | 1,9 ± 0,1 | 0,14 ± 0,01 | 0,16 ± 0,01 |
| Transformer | 3 | 0,98 ± 0,00 | — | — | 31,1 ± 1,7 | 0,12 ± 0,00 | 0,13 ± 0,02 |
| CVAE | 3 | 1,01 ± 0,02 | 0,98 ± 0,02 | 0,09 ± 0,01 | 27,9 ± 0,6 | 0,11 ± 0,01 | 0,13 ± 0,01 |
| Difüzyon | 3 | 0,96 ± 0,00 | 0,92 ± 0,00 | 0,83 ± 0,01 | 0,9 ± 0,0 | 0,10 ± 0,00 | 0,17 ± 0,02 |

## Metrica — kurulum A

| Model | tohum | ADE / ortADE (m) | minSADE₂₀ (m) | APD (m) | İvme aşımı (%) | Genişlik W1 (m) | Derinlik W1 (m) |
|---|---|---|---|---|---|---|---|
| Topa göre rol ort. | 1 | 9,15 | — | — | 11,1 | 4,84 | 4,86 |
| LSTM | 3 | 5,48 ± 0,03 | — | — | 4,6 ± 0,2 | 2,63 ± 0,18 | 2,66 ± 0,10 |
| Transformer | 3 | 5,33 ± 0,03 | — | — | 82,6 ± 1,6 | 1,41 ± 0,01 | 2,18 ± 0,05 |
| Transformer pürüzsüz | 1 | 5,36 | — | — | 1,1 | 1,31 | 2,09 |
| CVAE | 3 | 5,36 ± 0,01 | — | 2,40 ± 0,06 | 86,8 ± 0,9 | 1,17 ± 0,03 | 2,02 ± 0,19 |
| Difüzyon | 3 | 5,38 ± 0,01 | 4,90 ± 0,01 | 4,68 ± 0,01 | 2,3 ± 0,1 | 0,72 ± 0,06 | 1,00 ± 0,05 |
| Transfer C (5 maç) | 3 | 5,19 ± 0,01 | — | — | — | — | — |
| Transfer D (5 maç) | 3 | 5,15 ± 0,02 | — | — | — | — | — |

## Metrica — kurulum B

| Model | tohum | ADE / ortADE (m) | minSADE₂₀ (m) | APD (m) | İvme aşımı (%) | Genişlik W1 (m) | Derinlik W1 (m) |
|---|---|---|---|---|---|---|---|
| Sabit hız | 1 | 1,60 | — | — | 0,0 | 0,66 | 0,54 |
| LSTM | 3 | 0,96 ± 0,01 | — | — | 0,1 ± 0,0 | 0,18 ± 0,01 | 0,09 ± 0,00 |
| Transformer | 3 | 0,87 ± 0,00 | — | — | 4,6 ± 0,8 | 0,11 ± 0,00 | 0,09 ± 0,00 |
| CVAE | 3 | 0,87 ± 0,01 | — | 0,09 ± 0,01 | 3,2 ± 0,2 | 0,11 ± 0,01 | 0,10 ± 0,01 |
| Difüzyon | 3 | 0,89 ± 0,00 | 0,86 ± 0,00 | 0,82 ± 0,01 | 0,0 ± 0,0 | 0,11 ± 0,01 | 0,10 ± 0,01 |
