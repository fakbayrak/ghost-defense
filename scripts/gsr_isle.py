"""GSR klipleri → kurulum A girdisi (V3; plan docs/plans/2026-12-17-video-v3-on-isleme.md).

Çıktı: data/processed/gsr/{etiket,video}/<klip>.npz (git dışı) + outputs/sonuclar/gsr_on_isleme.csv (klip başına özet).
Kullanım: python scripts/gsr_isle.py [--tahmin-zip data/raw/gsr/valid_p1*.zip ...] [--klipler 021 022]
Varsayılan: data/raw/gsr/ altındaki tüm tahmin zip'leri (valid_etiket.zip hariç); etiket zip'i valid_etiket.zip.
021/022/023 geliştirme klipleri (eşik/yöntem kararları yalnız bunlarda), kalanı test: CSV'de `dev` sütunu.
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ghostdef.data import gsr, gsr_on
from ghostdef.data.ortak_format import kontrol

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "data" / "processed" / "gsr"
SONUC = KOK / "outputs" / "sonuclar" / "gsr_on_isleme.csv"
DEV = {"021", "022", "023"}
SUZGEC_VMAX = 12.0   # V3.6; dev klipleri tarama sonucuyla güncellenir


def klip_isle(klip, et, n_et, tah, n_tah, sb, suzgec=SUZGEC_VMAX, suzgec_hz=25.0):
    """→ (npz'ler {etiket, video}, özet satırı). suzgec = V3.6 sıçrama eşiği m/s (0 = kapalı); yalnız video kolunda."""
    et, dusen_e = gsr_on.tablo_temizle(et)
    tah, dusen_t = gsr_on.tablo_temizle(tah)
    ek = et[et.rol != "top"]
    tah_n = gsr_on.iz_normalle(tah)
    tah_b, n_birles = gsr_on.iz_birlestir(tah_n)
    n_gozlenen = int((tah_b.rol != "top").sum())
    n_atilan = 0
    if suzgec > 0:
        tah_b, n_atilan = gsr_on.sicrama_suz_hz(tah_b, suzgec, suzgec_hz)
    ozet = dict(klip=klip, dev=klip in DEV, etiket_iz=ek.track_id.nunique(), n_birlesen=n_birles,
                 saha_disi_etiket=dusen_e, saha_disi_tahmin=dusen_t, suzgec_vmax=suzgec, suzgec_hz=suzgec_hz,
                 suzgec_atilan=n_atilan, suzgec_atilan_oran=n_atilan / max(n_gozlenen, 1),
                 suzgec_medyan_m=float(np.median(gsr.konum_hatasi(et, tah_b)[0])))
    for ad, t in (("once", tah_n), ("sonra", tah_b)):
        o = gsr_on.kimlik_olcut(et, t)
        ozet.update({f"{ad}_{k}": v for k, v in o.items()})
    top_satir = et[et.rol == "top"]
    ham_e = gsr.ham_mac(et, n_et, f"gsr_{klip}_etiket")
    ham_v = gsr.ham_mac(pd.concat([tah_b, top_satir], ignore_index=True), n_et, f"gsr_{klip}_video")
    top = gsr_on.top_hazirla(ham_e)
    liste = gsr_on.pencere_listesi(ham_e, top)
    ozet.update(n_aday=liste["n_aday"], pencere=len(liste["baslar"]), elenen_topsuz=liste["elenen_topsuz"],
                elenen_sahipsiz=liste["elenen_sahipsiz"], yon_yontemi=liste["yon_yontemi"])
    sonuc = {}
    for kol, ham in (("etiket", ham_e), ("video", ham_v)):
        if not liste["baslar"]:
            return None, ozet
        of, ist = gsr_on.pencere_uret(ham, top, liste, sb, klip, kol)
        kt = kontrol(of)
        ozet.update({f"{kol}_{k}": v for k, v in ist.items() if k not in ("klip", "kol", "pencere")})
        ozet.update({f"{kol}_hiz_asim": kt["oyuncu_hiz_asim_orani"], f"{kol}_hiz_p999": kt["oyuncu_hiz_p999"],
                     f"{kol}_saha_disi": kt["saha_disi_orani"]})
        sonuc[kol] = of
    e, v = sonuc["etiket"], sonuc["video"]   # iki kol aynı pencere / sahip / yön
    assert all(np.array_equal(e[a], v[a]) for a in ("segment_id", "seg_hucum_takim", "t")), "kollar ayrıştı"
    assert np.array_equal(e["pos"][:, 22], v["pos"][:, 22]), "top farklı"
    return sonuc, ozet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tahmin-zip", type=Path, nargs="*")
    p.add_argument("--etiket-zip", type=Path, default=gsr.KOK / "valid_etiket.zip")
    p.add_argument("--klipler", nargs="*")
    p.add_argument("--suzgec", type=float, default=SUZGEC_VMAX, help="V3.6 sıçrama süzgeci eşiği m/s; 0 = kapalı (ham kol)")
    p.add_argument("--suzgec_hz", type=float, default=25.0, choices=[10.0, 25.0], help="süzgeç hız ölçüm hızı")
    p.add_argument("--cikti", type=Path, default=CIKTI, help="npz kökü (ham kol için ayrı klasör ver)")
    p.add_argument("--csv", type=Path, default=SONUC)
    a = p.parse_args()
    zipler = a.tahmin_zip or sorted(z for z in gsr.KOK.glob("valid_*.zip") if "etiket" not in z.name)
    sb = gsr_on.sablon_bilgi()
    satirlar = []
    with zipfile.ZipFile(a.etiket_zip) as ze:
        for zt in zipler:
            for klip in gsr.tahmin_klipleri(zt):
                if a.klipler and klip not in a.klipler:
                    continue
                et, n_et = gsr.etiket_tablosu(ze.read(f"SNGS-{klip}/Labels-GameState.json"))
                tah, n_tah = gsr.tahmin_tablosu_zip(klip, zt)
                assert n_et == n_tah, f"{klip}: kare sayısı {n_et} ≠ {n_tah}"
                sonuc, ozet = klip_isle(klip, et, n_et, tah, n_tah, sb, a.suzgec, a.suzgec_hz)
                satirlar.append(ozet)
                if sonuc is None:
                    print(f"{klip}: pencere yok (atlandı)", flush=True)
                    continue
                for kol, of in sonuc.items():
                    (a.cikti / kol).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(a.cikti / kol / f"{klip}.npz", **of)
                print(f"{klip} ({'dev' if klip in DEV else 'test'}): {ozet['pencere']}/{ozet['n_aday']} pencere, iz "
                      f"{ozet['once_iz']}->{ozet['sonra_iz']} (etiket {ozet['etiket_iz']})", flush=True)
    if satirlar:
        yeni = pd.DataFrame(satirlar)
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        if a.csv.exists():   # klip satırı varsa üzerine yaz
            eski = pd.read_csv(a.csv, dtype={"klip": str})
            yeni = pd.concat([eski[~eski.klip.isin(yeni.klip)], yeni])
        yeni.sort_values("klip").round(4).to_csv(a.csv, index=False)
        print(f"CSV: {a.csv}")


if __name__ == "__main__":
    main()
