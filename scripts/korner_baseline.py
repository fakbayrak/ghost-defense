"""Korner K2: kural tabanlı baseline'lar (rol ortalaması / alan şablonu, adam adama), kat başına eğitimden ayarlı (plan 2026-12-17-korner-duran-top).
GPU yok. Çıktı: outputs/sonuclar/korner_kat{k}_{sablon,adamadama}.csv. Kullanım: .venv/Scripts/python scripts/korner_baseline.py"""
import korner_ortak as ko


def main():
    P, I, katlar = ko.veri_yukle()
    print(f"PFF {len(P['tur'])} satır, IDSSE {len(I['tur'])} satır, {len(katlar)} kat", flush=True)
    for k, kt in enumerate(katlar):
        Dtr = ko.altkume(P, kt["egt"])
        sab = ko.sablon_ogren(Dtr)
        s = ko.adam_adama_s_sec(Dtr)
        r1 = ko.kat_degerlendir(k, "sablon", P, I, kt["dog"], lambda D: ko.sablon_tahmin(sab, D))
        r2 = ko.kat_degerlendir(k, "adamadama", P, I, kt["dog"], lambda D: ko.adam_adama_tahmin(D, s))
        print(f"kat {k}: adam adama s = {s} m", flush=True)
        for r in r1 + r2:
            print(f"  {r['model']:<10} {r['veri']:<8} {r['tur']:<8} n={r['n']:<4} ortADE {r['ortADE']:.2f}", flush=True)


if __name__ == "__main__":
    main()
