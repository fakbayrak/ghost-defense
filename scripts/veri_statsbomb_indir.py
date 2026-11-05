"""StatsBomb açık verisinden WC 2022'nin (64 maç) olay, kadro ve 360 dosyalarını indirir.

Kullanım:
    .venv/Scripts/python scripts/veri_statsbomb_indir.py            # 64 maç
    .venv/Scripts/python scripts/veri_statsbomb_indir.py --surec 4
Çıktı: data/raw/statsbomb/{competitions.json, matches/43/106.json, events/, lineups/, three-sixty/}.
Var olan dosya atlanır. Lisans: StatsBomb User Agreement (yeniden dağıtım ve ticari kullanım yok,
yayında StatsBomb logosu) → veri git'e girmez.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

KOK = Path(__file__).resolve().parents[1] / "data" / "raw" / "statsbomb"
URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
WC2022 = (43, 106)


def indir(yol: str) -> str:
    hedef = KOK / yol
    if hedef.exists() and hedef.stat().st_size > 0:
        return "var"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(f"{URL}/{yol}", timeout=300)
    r.raise_for_status()
    json.loads(r.content)                      # yarım/bozuk indirmeyi yakala
    gecici = hedef.with_suffix(".tmp")
    gecici.write_bytes(r.content)
    gecici.replace(hedef)
    return "indi"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--surec", type=int, default=6)
    a = p.parse_args()
    indir("competitions.json")
    mac_yolu = f"matches/{WC2022[0]}/{WC2022[1]}.json"
    indir(mac_yolu)
    maclar = json.loads((KOK / mac_yolu).read_text(encoding="utf-8"))
    yollar = [f"{klasor}/{m['match_id']}.json" for m in maclar
              for klasor in ("events", "lineups", "three-sixty")]
    with ThreadPoolExecutor(a.surec) as ex:
        sonuc = list(ex.map(indir, yollar))
    eksik = [y for y in yollar if not (KOK / y).exists()]
    print(f"{len(maclar)} maç, {len(yollar)} dosya: indi {sonuc.count('indi')}, vardı {sonuc.count('var')}, "
          f"eksik {len(eksik)}")
    boyut = sum(f.stat().st_size for f in KOK.rglob("*.json")) / 1e6
    print(f"Toplam {boyut:.0f} MB: {KOK}")
    if eksik:
        raise SystemExit(f"Eksik dosyalar: {eksik[:5]}…")


if __name__ == "__main__":
    main()
