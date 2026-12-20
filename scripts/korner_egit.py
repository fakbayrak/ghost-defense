"""Korner K3: Transformer + difüzyon eğitimi, durdurulabilir (plan 2026-12-17-korner-duran-top).

Kat başına (PFF 4 maç grubu) × model: checkpoint `outputs/korner/ckpt_{model}_kat{k}.pt`, sonuç `outputs/sonuclar/korner_kat{k}_{model}.csv`.
`--devam`: biten (CSV'si olan) katları atlar, yarım katı checkpoint'ten sürdürür; bayraksız çalıştırma checkpoint'leri yok sayıp baştan başlar.
Durdurma: `outputs/korner/DURDUR` dosyası (her epoch sonu ve kat geçişinde denetlenir; checkpoint yazılır, çıkış kodu 3) ya da PID ile
sonlandırma (`outputs/korner/calisan.pid`; en çok son 10 epoch kaybolur). DURDUR varken başlamaz.
Kullanım:  python scripts/korner_egit.py --devam [--kat 0 1] [--model difuzyon] [--duman]
"""
import argparse
import os
import time

import torch

import korner_ortak as ko
from ghostdef.egitim import betik_calistir

DURDUR = ko.CIKTI / "DURDUR"
PID = ko.CIKTI / "calisan.pid"
KOD_DURDURULDU = 3
AYAR = {"transformer": dict(epoch=300, lr=3e-4, sabir=50), "difuzyon": dict(epoch=1500, lr=5e-4, sabir=300)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devam", action="store_true")
    ap.add_argument("--kat", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--model", nargs="*", default=["transformer", "difuzyon"])
    ap.add_argument("--duman", action="store_true", help="2 epoch, çıktılar outputs/korner/duman/ altına")
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ko.CIKTI.mkdir(parents=True, exist_ok=True)
    if DURDUR.exists():
        print(f"{DURDUR} var: başlatılmadı (silinmeden yeniden başlamaz).")
        raise SystemExit(KOD_DURDURULDU)
    PID.write_text(str(os.getpid()))
    ck_klasor = ko.CIKTI / ("duman" if a.duman else "")
    sonuc = ko.SONUC / "duman" if a.duman else ko.SONUC
    P, I, katlar = ko.veri_yukle()
    print(f"cihaz {a.cihaz}; PFF {len(P['tur'])} / IDSSE {len(I['tur'])} satır", flush=True)
    t0 = time.time()
    try:
        for k in a.kat:
            for ad in a.model:
                csv = sonuc / f"korner_kat{k}_{ad}.csv"
                if a.devam and csv.exists():
                    print(f"kat {k} {ad}: bitmiş, atlandı", flush=True)
                    continue
                if DURDUR.exists():
                    raise ko.Durduruldu(f"DURDUR görüldü (kat {k} {ad} başlamadan)")
                ckpt = ck_klasor / f"ckpt_{ad}_kat{k}.pt"
                if not a.devam and ckpt.exists():
                    ckpt.unlink()
                ayar = dict(AYAR[ad])
                if a.duman:
                    ayar.update(epoch=2)
                kt = katlar[k]
                print(f"== kat {k} {ad} (eğitim {len(kt['egt'])}, doğrulama {len(kt['dog'])}) [{time.time() - t0:.0f} s]", flush=True)
                model, durum = ko.egit_kat(ad, ko.altkume(P, kt["egt"]), ko.altkume(P, kt["dog"]), ckpt, DURDUR, tohum=k, cihaz=a.cihaz,
                                           secim_her=1 if a.duman else 5, **ayar)
                K = 20 if ad == "difuzyon" else 1
                tah = (lambda D: model.uret(D, a.cihaz, K=K, tohum=1234)) if ad == "difuzyon" else (lambda D: model.uret(D, a.cihaz))
                satirlar = ko.kat_degerlendir(k, ad, P, I, kt["dog"], tah, klasor=sonuc)
                ko.csv_yaz(sonuc / f"korner_gunluk_kat{k}_{ad}.csv", durum["gunluk"])
                torch.save(model.state_dict(), ck_klasor / f"agirlik_{ad}_kat{k}.pt")
                if ckpt.exists():
                    ckpt.unlink()
                for r in satirlar:
                    print(f"  {r['veri']:<8} {r['tur']:<8} n={r['n']:<4} ortADE {r['ortADE']:.2f} minK {r['minK']:.2f}", flush=True)
    except ko.Durduruldu as e:
        print(f"DURDURULDU: {e}", flush=True)
        PID.unlink(missing_ok=True)
        raise SystemExit(KOD_DURDURULDU)
    PID.unlink(missing_ok=True)
    print(f"bitti [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    betik_calistir(main)
