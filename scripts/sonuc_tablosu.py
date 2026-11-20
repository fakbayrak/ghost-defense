"""outputs/sonuclar/*_<veri>.csv dosyalarını birleştirip Markdown özet basar.

Kullanım:
    .venv/Scripts/python scripts/sonuc_tablosu.py            # IDSSE
    .venv/Scripts/python scripts/sonuc_tablosu.py metrica    # sıfır atış (kat modeli × Metrica maçı)

`kat_modeli` sütunu olan satırlarda (sıfır atış) önce her kat modelinin maçları pencere sayısıyla ağırlıklı
birleştirilir, sonra kat modelleri arasında ortalama ± std alınır. Sütun yoksa kat modeli = test maçı
(IDSSE: kat başına tek satır, davranış değişmez).
"""
import csv
import sys
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar"
SIRA = ["baseline", "lstm", "transformer", "cvae", "difuzyon"]


def oku(veri: str) -> list:
    dosyalar = sorted(KLASOR.glob(f"*_{veri}.csv"),
                      key=lambda p: (SIRA.index(p.stem.split("_")[0]) if p.stem.split("_")[0] in SIRA
                                     else len(SIRA), p.name))
    satirlar = []
    for d in dosyalar:
        with open(d, encoding="utf-8") as f:
            satirlar += list(csv.DictReader(f))
    return satirlar


def ms(degerler):
    v = np.array([float(x) for x in degerler if x not in ("", "nan")])
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) else "—"


def kat_ortalamalari(s: list, alan: str) -> list:
    """Kat modeli başına, maçların pencere ağırlıklı ortalaması."""
    gruplar = {}
    for r in s:
        if r[alan] in ("", "nan"):
            continue
        gruplar.setdefault(r.get("kat_modeli") or r["test_mac"], []).append((float(r[alan]), float(r["pencere"])))
    return [np.average([d for d, _ in g], weights=[w for _, w in g]) for g in gruplar.values()]


def main(veri: str = "idsse"):
    satirlar = oku(veri)
    if not satirlar:
        raise SystemExit(f"{KLASOR} altında *_{veri}.csv yok")
    gruplar = list(dict.fromkeys((r["model"], r["kurulum"]) for r in satirlar))
    maclar = list(dict.fromkeys(r["test_mac"] for r in satirlar))

    print(f"Özet (kat modelleri arası ortalama ± std, metre; ADE/FDE son 3 s):\n")
    print("| Model | Kurulum | Kat | ADE | FDE | ADE (tam pencere) |")
    print("|---|---|---|---|---|---|")
    for model, kurulum in gruplar:
        s = [r for r in satirlar if r["model"] == model and r["kurulum"] == kurulum]
        ade = kat_ortalamalari(s, "ADE")
        print(f"| {model} | {kurulum} | {len(ade)} | {ms(ade)} | {ms(kat_ortalamalari(s, 'FDE'))} | "
              f"{ms(kat_ortalamalari(s, 'ADE_tam'))} |")

    print("\nTest maçı başına ADE (m; birden çok kat modeli varsa ortalaması):\n")
    print("| Model | Kurulum | " + " | ".join(maclar) + " |")
    print("|---|---|" + "---|" * len(maclar))
    for model, kurulum in gruplar:
        d = {}
        for r in satirlar:
            if r["model"] == model and r["kurulum"] == kurulum:
                d.setdefault(r["test_mac"], []).append(float(r["ADE"]))
        print(f"| {model} | {kurulum} | " + " | ".join(f"{np.mean(d[m]):.2f}" if m in d else "—" for m in maclar)
              + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
