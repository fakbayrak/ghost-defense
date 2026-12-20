"""3 klipte (021–023) sn-gamestate tahmini ↔ GSR etiketi konum hatası (m). Çıktı: outputs/sonuclar/gsr_konum_hatasi_3klip.csv.

Kullanım: python scripts/gsr_konum_hatasi.py [tahmin_zip]   (varsayılan: data/raw/gsr/valid_3klip-*.zip)
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ghostdef.data import gsr

KLIPLER = ["021", "022", "023"]
CIKTI = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar" / "gsr_konum_hatasi_3klip.csv"


def main():
    zip_yol = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(gsr.KOK.glob("valid_3klip*.zip"))[0]
    sat = []
    with zipfile.ZipFile(gsr.KOK / "valid_etiket.zip") as ze, zipfile.ZipFile(zip_yol) as zt:
        for k in KLIPLER:
            et, _ = gsr.etiket_tablosu(ze.read(f"SNGS-{k}/Labels-GameState.json"))
            n, im = (pd.read_csv(zt.open(f"valid_3klip/{k}{s}.csv")) for s in ("", "_image"))
            tah, _ = gsr.tahmin_tablosu(n, im)
            h, n_es, n_et = gsr.konum_hatasi(et, tah)
            sat.append(dict(klip=k, etiket_nesne=n_et, tahmin_nesne=len(tah), eslesen=n_es,
                            eslesme_orani=n_es / n_et, medyan_m=np.median(h), p90_m=np.percentile(h, 90),
                            tahmin_iz=tah.track_id.nunique(), etiket_iz=et[et.rol != "top"].track_id.nunique()))
    df = pd.DataFrame(sat)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(CIKTI, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
